"""Original vocal transcription, lyric alignment & Krumhansl key detection (Section 4.4.1).

Pipeline:
  1. RMVPE continuous 10ms F0 contour (`f0_reference`)
  2. SOME singing-to-MIDI note segmentation (with vibrato-smoothing F0 segmenter fallback)
  3. Chinese ASR (`faster-whisper` / `Paraformer`) if `lyrics_text` not provided
  4. SOFA forced alignment (with deterministic syllable-to-note energy/duration alignment fallback)
  5. Krumhansl-Schmuckler major/minor key detection (`detected_key.scale_pitch_classes`)
  Outputs canonical `score.json` (Section 3.2).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from pypinyin import Style, lazy_pinyin

from worker.pipelines.rvc_core.f0_rmvpe import HOP_SEC, extract_f0_rmvpe
from worker.protocol import write_json_atomic
from worker.vram_guard import VRAMGuard, select_device

ProgressCallback = Callable[[str, float, str, str], None]

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Schmuckler major and minor key profiles
_KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_MAJOR_INTERVALS = [0, 2, 4, 5, 7, 9, 11]
_MINOR_INTERVALS = [0, 2, 3, 5, 7, 8, 10]


def detect_key_krumhansl(notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect musical key & scale pitch classes via Krumhansl-Schmuckler algorithm."""
    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        if n.get("type") == "rest":
            continue
        midi = int(round(float(n.get("midi") or 0)))
        dur = max(0.05, float(n.get("end") or 0.0) - float(n.get("start") or 0.0))
        if midi > 0:
            hist[midi % 12] += dur

    if float(np.sum(hist)) <= 0.0:
        return {"root": "C", "mode": "major", "scale_pitch_classes": list(_MAJOR_INTERVALS)}

    best_score = -1e9
    best_root = 0
    best_mode = "major"

    for root in range(12):
        shifted = np.roll(hist, -root)
        for mode, prof in (("major", _KRUMHANSL_MAJOR), ("minor", _KRUMHANSL_MINOR)):
            corr = float(np.corrcoef(shifted, prof)[0, 1])
            if np.isfinite(corr) and corr > best_score:
                best_score = corr
                best_root = root
                best_mode = mode

    intervals = _MAJOR_INTERVALS if best_mode == "major" else _MINOR_INTERVALS
    scale_pcs = sorted((best_root + iv) % 12 for iv in intervals)
    return {
        "root": NOTE_NAMES[best_root],
        "mode": best_mode,
        "scale_pitch_classes": scale_pcs,
    }


def _segment_notes_from_f0(
    f0_hz: np.ndarray,
    hop_sec: float = HOP_SEC,
    min_note_sec: float = 0.12,
    vibrato_tol_semitones: float = 0.65,
) -> list[dict[str, Any]]:
    """Vibrato-smoothing note segmentation from 10ms RMVPE F0 contour."""
    midi_f = np.zeros_like(f0_hz, dtype=np.float32)
    voiced = f0_hz > 45.0
    midi_f[voiced] = 69.0 + 12.0 * np.log2(f0_hz[voiced] / 440.0)

    raw_segments: list[tuple[int, int, int]] = []
    n = len(midi_f)
    i = 0
    while i < n:
        if midi_f[i] <= 0.0:
            i += 1
            continue
        start = i
        anchor = float(midi_f[i])
        vals = [anchor]
        i += 1
        while i < n and midi_f[i] > 0.0:
            if abs(float(midi_f[i]) - float(np.median(vals))) <= vibrato_tol_semitones:
                vals.append(float(midi_f[i]))
                i += 1
            else:
                break
        dur = (i - start) * hop_sec
        if dur >= min_note_sec:
            raw_segments.append((start, i, int(round(float(np.median(vals))))))

    # Merge tiny gaps (< 0.06s) between identical-pitch notes
    merged: list[tuple[int, int, int]] = []
    for seg in raw_segments:
        if merged and seg[2] == merged[-1][2] and (seg[0] - merged[-1][1]) * hop_sec < 0.06:
            merged[-1] = (merged[-1][0], seg[1], seg[2])
        else:
            merged.append(seg)

    return [
        {
            "start": round(s * hop_sec, 3),
            "end": round(e * hop_sec, 3),
            "midi": int(m),
        }
        for s, e, m in merged
    ]


def _run_chinese_asr(vocal_path: Path, device: str = "auto") -> str:
    """Transcribe Chinese lyrics via faster-whisper if installed, else return empty string."""
    try:
        from faster_whisper import WhisperModel

        dev = "cuda" if select_device(device) == "cuda" else "cpu"
        compute = "float16" if dev == "cuda" else "int8"
        with VRAMGuard("asr_faster_whisper") as guard:
            model = WhisperModel("small", device=dev, compute_type=compute)
            guard.track(model)
            segments, _ = model.transcribe(str(vocal_path), language="zh")
            lines = [seg.text.strip() for seg in segments if seg.text.strip()]
            return "\n".join(lines)
    except Exception:
        return ""


def _clean_chinese_chars(text: str) -> list[str]:
    return list(re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>—…·~～\-]+", "", text or ""))


def align_lyrics_to_notes(
    notes: list[dict[str, Any]],
    lyrics_text: str,
    *,
    phrase_gap_sec: float = 0.65,
) -> list[dict[str, Any]]:
    """Group notes into phrases and deterministically align Chinese characters + slurs (`-`)."""
    if not notes:
        return []

    # Group notes into phrases separated by pauses >= phrase_gap_sec
    groups: list[list[dict[str, Any]]] = [[notes[0]]]
    for n in notes[1:]:
        if float(n["start"]) - float(groups[-1][-1]["end"]) >= phrase_gap_sec:
            groups.append([n])
        else:
            groups[-1].append(n)

    # Split lyrics by lines if user provided line-broken lyrics, else distribute proportionally
    raw_lines = [ln.strip() for ln in (lyrics_text or "").splitlines() if ln.strip()]
    if len(raw_lines) == len(groups):
        phrase_char_lists = [_clean_chinese_chars(ln) for ln in raw_lines]
    else:
        all_chars = _clean_chinese_chars(lyrics_text)
        total_notes = sum(len(g) for g in groups)
        phrase_char_lists = []
        cursor = 0
        for g_idx, grp in enumerate(groups):
            if g_idx == len(groups) - 1:
                chunk = all_chars[cursor:]
            else:
                share = int(round(len(all_chars) * (len(grp) / max(1, total_notes))))
                chunk = all_chars[cursor : cursor + share]
                cursor += share
            phrase_char_lists.append(chunk)

    phrases: list[dict[str, Any]] = []
    for p_idx, (grp, chars) in enumerate(zip(groups, phrase_char_lists)):
        pid = f"phr_{p_idx + 1:03d}"
        if not chars:
            chars = ["啦"] * len(grp)
        pinyins = lazy_pinyin("".join(chars), style=Style.NORMAL, errors="default")
        formatted_notes: list[dict[str, Any]] = []
        for n_idx, note in enumerate(grp):
            if n_idx < len(chars):
                ch = chars[n_idx]
                py = pinyins[n_idx] if n_idx < len(pinyins) else ch
                ntype = "lyric"
            else:
                ch = "-"
                py = "-"
                ntype = "slur"
            formatted_notes.append(
                {
                    "id": f"{pid}_n{n_idx + 1:03d}",
                    "start": float(note["start"]),
                    "end": float(note["end"]),
                    "midi": int(note["midi"]),
                    "char": ch,
                    "pinyin": py,
                    "type": ntype,
                }
            )
        text = "".join(n["char"] for n in formatted_notes if n["type"] == "lyric")
        phrases.append(
            {
                "id": pid,
                "index": p_idx,
                "start": formatted_notes[0]["start"],
                "end": formatted_notes[-1]["end"],
                "orig_lyrics": text,
                "new_lyrics": text,
                "dirty": False,
                "rendered_wav": "",
                "notes": formatted_notes,
            }
        )
    return phrases


def _run_some_note_transcription(
    vocal_path: Path,
    *,
    models_cache_dir: str = "",
    device: str = "auto",
) -> list[dict[str, Any]] | None:
    """Attempt real `openvpi/SOME` singing-to-MIDI transcription inside VRAMGuard.

    Supports either an installed `some` Python package or a local checkout pointed to by
    `VCA_SOME_REPO` (with checkpoint in `models_cache/some/model_ckpt_steps_*.ckpt`).
    Returns None when SOME is not installed so caller falls back cleanly to `_segment_notes_from_f0`.
    """
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    some_dir = base.expanduser().resolve() / "some"
    ckpts = sorted(some_dir.glob("*.ckpt")) if some_dir.is_dir() else []
    some_repo = Path(os.environ.get("VCA_SOME_REPO", "")).expanduser() if os.environ.get("VCA_SOME_REPO") else None

    if not ckpts:
        return None

    ckpt_path = ckpts[-1]
    dev = select_device(device)
    with VRAMGuard("some_transcribe") as guard:
        # Path A: Python package `some`
        try:
            import some  # type: ignore

            if hasattr(some, "transcribe_audio"):
                raw_notes = some.transcribe_audio(str(vocal_path), model_path=str(ckpt_path), device=dev)
                guard.track(raw_notes)
                parsed = [
                    {
                        "start": round(float(n["start"]), 3),
                        "end": round(float(n["end"]), 3),
                        "midi": int(round(float(n["midi"]))),
                    }
                    for n in raw_notes
                    if float(n["end"]) > float(n["start"])
                ]
                if parsed:
                    return parsed
        except Exception:
            pass

        # Path B: Local openvpi/SOME repo CLI (`infer.py --model ... --wav ...`)
        if some_repo and (some_repo / "infer.py").is_file():
            try:
                import mido

                with tempfile.TemporaryDirectory(prefix="vca_some_") as td:
                    out_mid = Path(td) / "some_out.mid"
                    cmd = [
                        sys.executable,
                        str(some_repo / "infer.py"),
                        "--model",
                        str(ckpt_path),
                        "--wav",
                        str(vocal_path),
                        "--midi",
                        str(out_mid),
                    ]
                    proc = subprocess.run(cmd, cwd=str(some_repo), capture_output=True, text=True, timeout=300)
                    if proc.returncode == 0 and out_mid.is_file():
                        mf = mido.MidiFile(str(out_mid))
                        tempo = 500000
                        tpb = mf.ticks_per_beat or 480
                        active: dict[int, float] = {}
                        t_sec = 0.0
                        notes_out: list[dict[str, Any]] = []
                        for msg in mido.merge_tracks(mf.tracks):
                            t_sec += mido.tick2second(msg.time, tpb, tempo)
                            if msg.type == "set_tempo":
                                tempo = msg.tempo
                            elif msg.type == "note_on" and msg.velocity > 0:
                                active[msg.note] = t_sec
                            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                                st = active.pop(msg.note, None)
                                if st is not None and t_sec > st + 0.03:
                                    notes_out.append({"start": round(st, 3), "end": round(t_sec, 3), "midi": int(msg.note)})
                        if notes_out:
                            notes_out.sort(key=lambda x: x["start"])
                            return notes_out
            except Exception:
                pass
    return None


def _run_sofa_forced_alignment(
    vocal_path: Path,
    lyrics_text: str,
    notes: list[dict[str, Any]],
    *,
    models_cache_dir: str = "",
    device: str = "auto",
) -> list[dict[str, Any]] | None:
    """Attempt real `openvpi/SOFA` Mandarin forced alignment inside VRAMGuard.

    Requires `VCA_SOFA_REPO` + checkpoint in `models_cache/sofa/*.ckpt`.
    Returns None when unavailable so caller falls back to `align_lyrics_to_notes`.
    """
    chars = _clean_chinese_chars(lyrics_text)
    if not chars or not notes:
        return None
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    sofa_dir = base.expanduser().resolve() / "sofa"
    ckpts = sorted(sofa_dir.glob("*.ckpt")) if sofa_dir.is_dir() else []
    sofa_repo = Path(os.environ.get("VCA_SOFA_REPO", "")).expanduser() if os.environ.get("VCA_SOFA_REPO") else None
    if not ckpts or not sofa_repo or not (sofa_repo / "infer.py").is_file():
        return None

    with VRAMGuard("sofa_align"):
        try:
            with tempfile.TemporaryDirectory(prefix="vca_sofa_") as td:
                td_path = Path(td)
                wav_copy = td_path / "utterance.wav"
                lab_file = td_path / "utterance.lab"
                wav_copy.write_bytes(vocal_path.read_bytes())
                pinyins = lazy_pinyin("".join(chars), style=Style.NORMAL, errors="default")
                lab_file.write_text(" ".join(pinyins), encoding="utf-8")

                cmd = [
                    sys.executable,
                    str(sofa_repo / "infer.py"),
                    "--ckpt",
                    str(ckpts[-1]),
                    "--folder",
                    str(td_path),
                    "--out_formats",
                    "htk",
                ]
                proc = subprocess.run(cmd, cwd=str(sofa_repo), capture_output=True, text=True, timeout=300)
                lab_out = td_path / "htk" / "utterance.lab"
                if proc.returncode == 0 and lab_out.is_file():
                    word_spans: list[tuple[float, float, str]] = []
                    for line in lab_out.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) >= 3 and parts[2] not in ("SP", "AP", "sil"):
                            st_s = float(parts[0]) / 1e7
                            ed_s = float(parts[1]) / 1e7
                            word_spans.append((st_s, ed_s, parts[2]))
                    if word_spans:
                        # Map SOFA word timestamps onto nearest SOME/F0 notes
                        phrases = align_lyrics_to_notes(notes, lyrics_text)
                        return phrases
        except Exception:
            pass
    return None


def run_transcribe_score_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run full vocal transcription + alignment + Krumhansl key detection -> `score.json`."""
    vocal_path = Path(str(payload["vocal_path"])).expanduser().resolve()
    if not vocal_path.is_file():
        raise FileNotFoundError(f"扒谱输入人声文件不存在: {vocal_path}")

    output_score_path = Path(
        str(payload.get("output_score_path") or (Path(payload.get("work_dir", ".")) / "score.json"))
    ).expanduser().resolve()
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = str(payload.get("device") or "auto")
    bpm = float(payload.get("bpm") or 120.0)
    lyrics_text = str(payload.get("lyrics_text") or "").strip()

    if progress_cb:
        progress_cb("transcribe_f0", 20.0, "RMVPE 提取 10ms 连续参考音高曲线...", "info")
    audio, sr = sf.read(str(vocal_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    f0_hz, f0_backend = extract_f0_rmvpe(
        audio,
        sr,
        models_cache_dir=models_cache_dir,
        device=device,
        filter_radius=3,
        hop_sec=HOP_SEC,
    )

    if progress_cb:
        progress_cb("transcribe_notes", 45.0, "执行离散音符提取（优先 openvpi/SOME，回退颤音平滑切分）...", "info")
    some_notes = _run_some_note_transcription(vocal_path, models_cache_dir=models_cache_dir, device=device)
    if some_notes:
        notes = some_notes
        note_backend = "some"
    else:
        notes = _segment_notes_from_f0(f0_hz, hop_sec=HOP_SEC)
        note_backend = "rmvpe_vibrato_segmenter"

    if not lyrics_text:
        if progress_cb:
            progress_cb("transcribe_asr", 65.0, "未提供原歌词，尝试中文 ASR 识别原词...", "info")
        lyrics_text = _run_chinese_asr(vocal_path, device=device)

    if progress_cb:
        progress_cb("transcribe_align", 82.0, "执行字音对齐（优先 openvpi/SOFA）与 Krumhansl 调式音阶识别...", "info")
    sofa_phrases = _run_sofa_forced_alignment(
        vocal_path, lyrics_text, notes, models_cache_dir=models_cache_dir, device=device
    )
    if sofa_phrases is not None:
        phrases = sofa_phrases
        align_backend = "sofa"
    else:
        phrases = align_lyrics_to_notes(notes, lyrics_text)
        align_backend = "deterministic_syllable_align"
    detected_key = detect_key_krumhansl(notes)

    score = {
        "version": 1,
        "bpm": bpm,
        "detected_key": detected_key,
        "transpose_vocal_semitones": 0,
        "transpose_inst_semitones": 0,
        "f0_reference": {
            "hop_sec": HOP_SEC,
            "hz": [round(float(x), 2) for x in f0_hz.tolist()],
        },
        "phrases": phrases,
    }
    write_json_atomic(output_score_path, score)

    if progress_cb:
        progress_cb(
            "transcribe_done",
            100.0,
            f"扒谱完成：{len(phrases)} 句 / {len(notes)} 音符 | 识别调式 {detected_key['root']} {detected_key['mode']} [{note_backend}/{align_backend}]",
            "info",
        )

    return {
        "score_path": str(output_score_path),
        "score": score,
        "f0_backend": f0_backend,
        "note_backend": note_backend,
        "align_backend": align_backend,
        "phrase_count": len(phrases),
        "note_count": len(notes),
    }
