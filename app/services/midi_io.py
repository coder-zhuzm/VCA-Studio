"""ACE Studio compatible UTF-8 Chinese lyrics `.mid` bidirectional bridge (Section 4.4.3).

Enforces Red Line #4:
  `mido` defaults to `latin-1` for `MetaMessage('lyrics', text=...)`, which raises
  `UnicodeEncodeError` on Chinese characters. We encode Chinese text to raw UTF-8 bytes
  and pass them via 1:1 `latin-1` byte-passthrough so the `.mid` file contains exact
  UTF-8 bytes in `0xFF 0x05` Meta Events, and decode back to UTF-8 on import.
"""

from __future__ import annotations

import copy
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import mido

from app.services.score_reflow import lyrics_to_pinyins

TICKS_PER_BEAT = 480
_BAKED_TRANSPOSE_RE = re.compile(r"VCA_BAKED_TRANSPOSE=([+-]?\d+)")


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
    vocal_track.append(mido.MetaMessage("text", text=f"VCA_BAKED_TRANSPOSE={transpose}", time=0))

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

    # Detect BPM and optional VCA_BAKED_TRANSPOSE marker from meta events
    bpm = 120.0
    baked_transpose: int | None = None
    for track in mid.tracks:
        for msg in track:
            if msg.is_meta and msg.type == "set_tempo":
                bpm = round(float(mido.tempo2bpm(msg.tempo)), 2)
            elif msg.is_meta and msg.type == "text":
                m = _BAKED_TRANSPOSE_RE.search(str(msg.text or ""))
                if m:
                    baked_transpose = int(m.group(1))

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

    # Prevent double transposition on roundtrip:
    # - When re-importing into an existing project (base_score provided) and MIDI carries
    #   VCA_BAKED_TRANSPOSE=k, subtract k so notes stay aligned with f0_reference and
    #   transpose_vocal_semitones remains k.
    # - Otherwise (external MIDI, standalone import, or ACE Studio stripped text meta),
    #   keep raw MIDI pitches and reset transpose_vocal_semitones to 0 (never double-shift).
    if base_score is not None and baked_transpose is not None and baked_transpose != 0:
        for n in raw_notes:
            n["midi"] = max(0, min(127, int(n["midi"]) - baked_transpose))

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
    if base_score is not None and baked_transpose is not None:
        score["transpose_vocal_semitones"] = baked_transpose
    else:
        score["transpose_vocal_semitones"] = 0
    score.setdefault("transpose_inst_semitones", 0)
    score.setdefault("f0_reference", {"hop_sec": 0.01, "hz": []})
    score["phrases"] = phrases
    return score


def export_transposed_instrumental(
    inst_path: Path | str,
    output_wav_path: Path | str,
    semitones: int = 0,
) -> Path:
    """Export an ACE-ready instrumental WAV shifted by `semitones` without importing worker."""
    src = Path(inst_path).expanduser().resolve()
    dst = Path(output_wav_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f"伴奏文件不存在: {src}")

    if int(semitones) == 0:
        if src.suffix.lower() == ".wav":
            shutil.copy2(str(src), str(dst))
            return dst
        import soundfile as sf

        data, sr = sf.read(str(src), dtype="float32")
        sf.write(str(dst), data, sr, subtype="PCM_16")
        return dst

    # Prefer pyrubberband if available, else ffmpeg librubberband / asetrate+atempo
    try:
        import pyrubberband as pyrb
        import soundfile as sf

        data, sr = sf.read(str(src), dtype="float32")
        shifted = pyrb.pitch_shift(data, sr, float(semitones))
        sf.write(str(dst), shifted, sr, subtype="PCM_16")
        return dst
    except Exception:
        pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        pitch_ratio = 2.0 ** (float(semitones) / 12.0)
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-af",
            f"rubberband=pitch={pitch_ratio:.6f}:formant=preserved",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dst.is_file():
            return dst

        # Fallback to standard ffmpeg asetrate+atempo if librubberband isn't compiled into ffmpeg
        import soundfile as sf

        info = sf.info(str(src))
        sr = int(info.samplerate or 48000)
        tempo = 1.0 / pitch_ratio
        cmd_fb = [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-af",
            f"asetrate={sr * pitch_ratio:.3f},aresample={sr},atempo={tempo:.6f}",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        res_fb = subprocess.run(cmd_fb, capture_output=True, text=True)
        if res_fb.returncode == 0 and dst.is_file():
            return dst

    raise RuntimeError("导出变调伴奏失败：请确认已安装 pyrubberband 或系统 PATH 中存在 ffmpeg。")


def export_ace_bridge_bundle(
    score: dict[str, Any],
    ace_dir: Path | str,
    project_id: str,
    instrumental_path: Path | str | None = None,
) -> dict[str, Any]:
    """Export `.mid`, transposed instrumental `.wav` (if present), and a combined `.zip` for ACE Studio."""
    out_dir = Path(ace_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    midi_path = out_dir / f"{project_id}_ace.mid"
    export_score_to_midi(score, midi_path)

    inst_semitones = int(score.get("transpose_inst_semitones") or 0)
    inst_out: Path | None = None
    if instrumental_path and Path(instrumental_path).is_file():
        tag = f"{inst_semitones:+d}st" if inst_semitones != 0 else "0st"
        inst_out = out_dir / f"{project_id}_inst_{tag}.wav"
        export_transposed_instrumental(instrumental_path, inst_out, semitones=inst_semitones)

    bundle_zip = out_dir / f"{project_id}_ace_bundle.zip"
    with zipfile.ZipFile(str(bundle_zip), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(str(midi_path), arcname=midi_path.name)
        if inst_out and inst_out.is_file():
            zf.write(str(inst_out), arcname=inst_out.name)

    return {
        "midi_path": str(midi_path),
        "inst_path": str(inst_out) if inst_out else "",
        "bundle_zip_path": str(bundle_zip),
        "ace_dir": str(out_dir),
        "transpose_inst_semitones": inst_semitones,
    }
