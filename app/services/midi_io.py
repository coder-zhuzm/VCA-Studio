"""ACE Studio compatible UTF-8 Chinese lyrics `.mid` bidirectional bridge (Section 4.4.3).

Enforces Red Line #4:
  `mido` defaults to `latin-1` for `MetaMessage('lyrics', text=...)`, which raises
  `UnicodeEncodeError` on Chinese characters. We encode Chinese text to raw UTF-8 bytes
  and pass them via 1:1 `latin-1` byte-passthrough so the `.mid` file contains exact
  UTF-8 bytes in `0xFF 0x05` Meta Events, and decode back to UTF-8 on import.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import mido

from app.services.score_reflow import lyrics_to_pinyins

TICKS_PER_BEAT = 480


def encode_midi_utf8_text(text: str) -> str:
    """Convert UTF-8 string into latin-1 byte-preserving proxy string for mido MetaMessage."""
    return text.encode("utf-8").decode("latin-1")


def decode_midi_utf8_text(raw_text: str) -> str:
    """Recover original UTF-8 Chinese string from mido MetaMessage text."""
    raw_bytes = raw_text.encode("latin-1", errors="ignore")
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return raw_bytes.decode("gbk")
        except UnicodeDecodeError:
            return raw_text


def _sec_to_tick(sec: float, bpm: float, tpb: int = TICKS_PER_BEAT) -> int:
    beats = max(0.0, float(sec)) * (float(bpm) / 60.0)
    return int(round(beats * tpb))


def _tick_to_sec(tick: int, bpm: float, tpb: int = TICKS_PER_BEAT) -> float:
    return float(tick) / float(tpb) * (60.0 / float(bpm))


def export_score_to_midi(
    score: dict[str, Any],
    output_midi_path: Path | str,
    *,
    apply_transpose: bool = True,
) -> Path:
    """Export `VocalScore` JSON to an ACE Studio compatible `.mid` with UTF-8 Chinese lyrics."""
    bpm = float(score.get("bpm") or 120.0)
    if bpm <= 10.0:
        bpm = 120.0
    transpose = int(score.get("transpose_vocal_semitones") or 0) if apply_transpose else 0

    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)

    # Track 0: Tempo & metadata
    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    tempo_track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tempo_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(tempo_track)

    # Track 1: Vocal notes + UTF-8 Chinese lyrics
    vocal_track = mido.MidiTrack()
    vocal_track.append(mido.MetaMessage("track_name", name="Lead Vocal", time=0))

    # Collect absolute-tick events: (tick, priority, message)
    # priority: 0 = note_off, 1 = lyric meta, 2 = note_on
    events: list[tuple[int, int, Any]] = []
    for phrase in score.get("phrases") or []:
        for note in phrase.get("notes") or []:
            ntype = str(note.get("type") or "lyric")
            if ntype == "rest":
                continue
            start_tick = _sec_to_tick(float(note.get("start") or 0.0), bpm)
            end_tick = max(start_tick + 1, _sec_to_tick(float(note.get("end") or 0.0), bpm))
            pitch = max(0, min(127, int(round(float(note.get("midi") or 60))) + transpose))
            lyric_char = "-" if ntype == "slur" else str(note.get("char") or "")

            if lyric_char:
                events.append(
                    (
                        start_tick,
                        1,
                        mido.MetaMessage("lyrics", text=encode_midi_utf8_text(lyric_char), time=0),
                    )
                )
            events.append((start_tick, 2, mido.Message("note_on", note=pitch, velocity=100, time=0)))
            events.append((end_tick, 0, mido.Message("note_off", note=pitch, velocity=0, time=0)))

    events.sort(key=lambda item: (item[0], item[1]))
    last_tick = 0
    for abs_tick, _, msg in events:
        delta = max(0, abs_tick - last_tick)
        msg.time = delta
        vocal_track.append(msg)
        last_tick = abs_tick

    vocal_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(vocal_track)

    out_path = Path(output_midi_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))
    return out_path


def import_midi_to_score(
    midi_path: Path | str,
    *,
    base_score: dict[str, Any] | None = None,
    phrase_gap_sec: float = 0.65,
) -> dict[str, Any]:
    """Import an ACE Studio / standard `.mid` with UTF-8 Chinese lyrics back into `VocalScore`."""
    mid = mido.MidiFile(str(Path(midi_path).expanduser().resolve()))
    tpb = mid.ticks_per_beat or TICKS_PER_BEAT

    # Detect BPM from first set_tempo meta event
    bpm = 120.0
    for track in mid.tracks:
        for msg in track:
            if msg.is_meta and msg.type == "set_tempo":
                bpm = round(float(mido.tempo2bpm(msg.tempo)), 2)
                break

    # Extract notes and lyrics keyed by absolute tick
    lyrics_at_tick: dict[int, list[str]] = {}
    active_notes: dict[int, tuple[int, str]] = {}
    raw_notes: list[dict[str, Any]] = []

    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += int(msg.time)
            if msg.is_meta and msg.type == "lyrics":
                decoded = decode_midi_utf8_text(msg.text).strip()
                if decoded:
                    lyrics_at_tick.setdefault(abs_tick, []).append(decoded)
            elif msg.type == "note_on" and msg.velocity > 0:
                char = ""
                if abs_tick in lyrics_at_tick and lyrics_at_tick[abs_tick]:
                    char = lyrics_at_tick[abs_tick].pop(0)
                active_notes[int(msg.note)] = (abs_tick, char)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                pitch = int(msg.note)
                if pitch in active_notes:
                    st_tick, char = active_notes.pop(pitch)
                    if not char and st_tick in lyrics_at_tick and lyrics_at_tick[st_tick]:
                        char = lyrics_at_tick[st_tick].pop(0)
                    raw_notes.append(
                        {
                            "start": round(_tick_to_sec(st_tick, bpm, tpb), 4),
                            "end": round(_tick_to_sec(abs_tick, bpm, tpb), 4),
                            "midi": pitch,
                            "char": char or "-",
                            "type": "slur" if (char == "-" or not char) else "lyric",
                        }
                    )

    raw_notes.sort(key=lambda n: (n["start"], n["midi"]))

    # Group notes into phrases separated by gaps >= phrase_gap_sec
    phrases: list[dict[str, Any]] = []
    if raw_notes:
        groups: list[list[dict[str, Any]]] = [[raw_notes[0]]]
        for n in raw_notes[1:]:
            if n["start"] - groups[-1][-1]["end"] >= phrase_gap_sec:
                groups.append([n])
            else:
                groups[-1].append(n)

        for p_idx, grp in enumerate(groups):
            pid = f"phr_{p_idx + 1:03d}"
            lyric_chars = [n["char"] for n in grp if n["type"] == "lyric"]
            pinyins, _ = lyrics_to_pinyins(lyric_chars)
            py_iter = iter(pinyins)
            formatted_notes = []
            for n_idx, n in enumerate(grp):
                is_slur = n["type"] == "slur"
                formatted_notes.append(
                    {
                        "id": f"{pid}_n{n_idx + 1:03d}",
                        "start": n["start"],
                        "end": n["end"],
                        "midi": int(n["midi"]),
                        "char": "-" if is_slur else n["char"],
                        "pinyin": "-" if is_slur else next(py_iter, n["char"]),
                        "type": "slur" if is_slur else "lyric",
                    }
                )
            text = "".join(lyric_chars)
            phrases.append(
                {
                    "id": pid,
                    "index": p_idx,
                    "start": formatted_notes[0]["start"],
                    "end": formatted_notes[-1]["end"],
                    "orig_lyrics": text,
                    "new_lyrics": text,
                    "dirty": True,
                    "rendered_wav": "",
                    "notes": formatted_notes,
                }
            )

    score = copy.deepcopy(base_score) if base_score else {}
    score.setdefault("version", 1)
    score["bpm"] = bpm
    score.setdefault(
        "detected_key",
        {"root": "C", "mode": "major", "scale_pitch_classes": [0, 2, 4, 5, 7, 9, 11]},
    )
    score.setdefault("transpose_vocal_semitones", 0)
    score.setdefault("transpose_inst_semitones", 0)
    score.setdefault("f0_reference", {"hop_sec": 0.01, "hz": []})
    score["phrases"] = phrases
    return score
