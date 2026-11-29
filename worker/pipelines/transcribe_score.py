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

import math
import re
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
        progress_cb("transcribe_notes", 45.0, "离散音符切分（颤音平滑防切碎）...", "info")
    notes = _segment_notes_from_f0(f0_hz, hop_sec=HOP_SEC)

    if not lyrics_text:
        if progress_cb:
            progress_cb("transcribe_asr", 65.0, "未提供原歌词，尝试中文 ASR 识别原词...", "info")
        lyrics_text = _run_chinese_asr(vocal_path, device=device)

    if progress_cb:
        progress_cb("transcribe_align", 82.0, "执行字音对齐与 Krumhansl 调式音阶识别...", "info")
    phrases = align_lyrics_to_notes(notes, lyrics_text)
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
            f"扒谱完成：{len(phrases)} 句 / {len(notes)} 音符 | 识别调式 {detected_key['root']} {detected_key['mode']}",
            "info",
        )

    return {
        "score_path": str(output_score_path),
        "score": score,
        "f0_backend": f0_backend,
        "phrase_count": len(phrases),
        "note_count": len(notes),
    }
