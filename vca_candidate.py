"""Shared V3 checks. No dependency on the app or the inference worker."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import soundfile as sf

RESING = {"resing_f0", "resing_midi"}


def retry_params(preset: dict) -> dict:
    # In RVC's unvoiced blend, smaller protect means more original features.
    # Do not turn retrieval back on when the preset explicitly disables it.
    return {
        "protect": max(0.0, round(float(preset.get("protect", 0.33)) - 0.12, 3)),
        "index_rate": max(0.0, round(float(preset.get("index_rate", 0.7)) - 0.15, 3)),
        "rms_mix_rate": float(preset.get("rms_mix_rate", 0.8)),
    }


def lyric_error(phrase: dict) -> str:
    """A legacy unmarked all-啦 phrase is ambiguous. Explicit input can confirm it."""
    text = "".join(str(n.get("char") or "").strip() for n in phrase.get("notes", [])
                   if n.get("type") not in ("rest", "slur") and n.get("char") != "-")
    source = phrase.get("lyrics_source")
    if not text or source == "missing" or (
        re.fullmatch("啦+", text) and source not in ("provided", "confirmed")
    ):
        return "本句缺少可信歌词，请先填写并确认本句歌词，或选「仅重跑 RVC」。"
    if phrase.get("new_lyrics") and phrase["new_lyrics"] != text:
        return "歌词与音符未完整对齐，继续重唱可能漏字。请核对本句歌词与时长。"
    return ""


def _levels(samples, sr):
    step = max(1, round(sr * 0.05))
    blocks = samples[:len(samples) // step * step].reshape(-1, step)
    return np.sqrt(np.mean(blocks ** 2, axis=1))


def check_candidate(path: Path, duration: float, direct_a="", start=0.0) -> tuple[bool, str]:
    """Reject broken files and obvious dropouts. Never infer textual accuracy from RMS."""
    if not path.is_file():
        return False, "候选文件未生成"
    try:
        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if not len(wav) or sr <= 0:
            return False, "候选音频为空"
        if not np.isfinite(wav).all() or np.max(np.abs(wav)) > 1.5:
            return False, "候选音频存在数值异常或严重削波"
        if duration <= 0 or abs(len(wav) / sr - duration) > min(0.12, duration * 0.10):
            return False, "候选时长与原句不符"
        if np.sqrt(np.mean(wav ** 2)) < 1e-4:
            return False, "候选音频近乎静音"
        if direct_a and Path(direct_a).is_file():
            with sf.SoundFile(str(direct_a)) as src:
                src.seek(min(len(src), max(0, round(start * src.samplerate))))
                a = src.read(round(duration * src.samplerate), dtype="float32", always_2d=True)
                a_levels = _levels(a.mean(axis=1), src.samplerate)
            b_levels = _levels(wav, sr)
            count = min(len(a_levels), len(b_levels))
            # Ignore breaths and shared rests. Require six consecutive 50 ms frames.
            missing = (a_levels[:count] > 0.003) & (b_levels[:count] < a_levels[:count] * 0.02)
            if count and (missing.mean() >= 0.6 or (
                count >= 6 and np.convolve(missing.astype(int), np.ones(6), "valid").max() >= 6
            )):
                return False, "候选在原人声有声处出现明显断音"
    except (OSError, RuntimeError, ValueError) as exc:
        return False, f"候选音频校验失败：{exc}"
    return True, ""
