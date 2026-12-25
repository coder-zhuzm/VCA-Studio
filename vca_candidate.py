"""Shared V3 checks. No dependency on the app or the inference worker."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

RESING = {"resing_f0", "resing_midi"}

# Frozen Q03 baseline thresholds (do not alter without holdout listening evidence)
CHECK_FRAME_SEC: float = 0.05
DROPOUT_CONSECUTIVE_FRAMES: int = 6
DROPOUT_RATIO_THRESHOLD: float = 0.60
A_ACTIVE_RMS_THRESHOLD: float = 0.003
B_DROPOUT_REL_RATIO: float = 0.02
SILENT_RMS_THRESHOLD: float = 1e-4
CLIP_PEAK_THRESHOLD: float = 1.5

ERROR_RECOVERY_ACTIONS: dict[str, str] = {
    "lyrics_unconfirmed": "请先填写并确认本句歌词，或改选「仅重跑 RVC」。",
    "lyric_reflow_incomplete": "改词未完成：请缩短或调整本句歌词字数/音符时长后重试，原直出 A 仍可听。",
    "phoneme_unsupported": "当前包含不支持的音素，请改用可发音汉字或改选「仅重跑 RVC」。",
    "pitch_unreliable": "该句音高参考不可靠，请先核对音高或改用 MIDI 重唱 / 保留 A。",
    "new_dropout": "候选在原人声有声处出现明显断音，请保留直出 A 或重新生成。",
    "silent_candidate": "候选音频近乎静音，请保留直出 A 或检查歌词与模型后重试。",
    "invalid_duration": "候选时长与原句不符，请保留直出 A 或重新生成。",
    "corrupt_audio": "候选音频损坏或存在数值异常，请保留直出 A 或重新生成。",
    "playback_error": "客户端播放候选 B 失败，已切回直出 A，请检查浏览器解码或重新生成。",
    "stale_take": "候选版本已过期、缺失或摘要不匹配，请刷新后重新试听或改选 A。",
    "resource_missing": "候选文件或所需模型资源缺失，请保留直出 A 或补齐本地资源。",
    "guide_failed": "导唱阶段已失败（空白或异常），已跳过下游 RVC 计算并保留直出 A。",
}


def retry_params(preset: dict) -> dict:
    # In RVC's unvoiced blend, smaller protect means more original features.
    # Do not turn retrieval back on when the preset explicitly disables it.
    return {
        "protect": max(0.0, round(float(preset.get("protect", 0.33)) - 0.12, 3)),
        "index_rate": max(0.0, round(float(preset.get("index_rate", 0.7)) - 0.15, 3)),
        "rms_mix_rate": float(preset.get("rms_mix_rate", 0.8)),
    }


def evaluate_lyrics(phrase: dict, *, is_lyric_edit: bool = False) -> dict[str, Any]:
    """Structured lyric & note-alignment check shared across auto and manual paths."""
    text = "".join(
        str(n.get("char") or "").strip()
        for n in phrase.get("notes", [])
        if n.get("type") not in ("rest", "slur") and n.get("char") != "-"
    )
    source = str(phrase.get("lyrics_source") or "")
    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or p_start)
    span = {"start": p_start, "end": p_end, "sr": None, "start_sample": None, "end_sample_exclusive": None}

    if not text or source == "missing" or (
        re.fullmatch("啦+", text) and source not in ("provided", "confirmed")
    ):
        msg = "本句缺少可信歌词，请先填写并确认本句歌词，或选「仅重跑 RVC」。"
        if is_lyric_edit:
            msg = f"改词未完成：{msg}"
        return {
            "ok": False,
            "status": "rejected",
            "code": "lyrics_unconfirmed",
            "reasons": ["lyrics_unconfirmed"],
            "message": msg,
            "recovery_action": ERROR_RECOVERY_ACTIONS["lyrics_unconfirmed"],
            "span": span,
            "metrics": {"aligned_char_count": len(text), "lyrics_source": source or "missing"},
            "a_needs_review": False,
            "a_review_reason": "",
            "first_fault": "lyrics",
        }
    if phrase.get("new_lyrics") and phrase["new_lyrics"] != text:
        msg = "歌词与音符未完整对齐，继续重唱可能漏字。请核对本句歌词与时长。"
        if is_lyric_edit:
            msg = f"改词未完成：{msg}"
        return {
            "ok": False,
            "status": "rejected",
            "code": "lyric_reflow_incomplete",
            "reasons": ["lyric_reflow_incomplete"],
            "message": msg,
            "recovery_action": ERROR_RECOVERY_ACTIONS["lyric_reflow_incomplete"],
            "span": span,
            "metrics": {
                "aligned_char_count": len(text),
                "target_char_count": len(str(phrase.get("new_lyrics") or "")),
            },
            "a_needs_review": False,
            "a_review_reason": "",
            "first_fault": "lyrics",
        }
    return {
        "ok": True,
        "status": "valid",
        "code": "ok",
        "reasons": [],
        "message": "",
        "recovery_action": "",
        "span": span,
        "metrics": {"aligned_char_count": len(text), "lyrics_source": source or "unknown"},
        "a_needs_review": False,
        "a_review_reason": "",
        "first_fault": "none",
    }


def lyric_error(phrase: dict) -> str:
    """A legacy unmarked all-啦 phrase is ambiguous. Explicit input can confirm it."""
    res = evaluate_lyrics(phrase, is_lyric_edit=False)
    return "" if res["ok"] else str(res["message"])


def _levels(samples: np.ndarray, sr: int) -> np.ndarray:
    if len(samples) == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float32)
    step = max(1, round(sr * CHECK_FRAME_SEC))
    n_blocks = len(samples) // step
    if n_blocks == 0:
        return np.array([float(np.sqrt(np.mean(samples ** 2)))], dtype=np.float32)
    blocks = samples[: n_blocks * step].reshape(n_blocks, step)
    return np.sqrt(np.mean(blocks ** 2, axis=1))


def _max_consecutive_true(mask: np.ndarray) -> int:
    if mask.size == 0 or not bool(np.any(mask)):
        return 0
    max_run = 0
    cur_run = 0
    for val in mask.tolist():
        if val:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return max_run


def evaluate_guide_audio(
    samples: np.ndarray | None,
    sample_rate: int,
    *,
    expected_duration: float,
    start: float = 0.0,
    is_lyric_edit: bool = False,
) -> dict[str, Any]:
    """Validate pre-RVC guide vocal so broken/silent guides abort BEFORE downstream RVC compute."""
    p_start = float(start)
    p_end = p_start + max(0.0, float(expected_duration))
    sr = int(sample_rate) if sample_rate else 0
    s0 = max(0, int(round(max(0.0, p_start) * sr))) if sr > 0 else None
    arr = np.asarray(samples, dtype=np.float32) if samples is not None else np.zeros(0, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    s1 = (s0 + int(len(arr))) if s0 is not None else None
    span = {"start": p_start, "end": p_end, "sr": sr or None, "start_sample": s0, "end_sample_exclusive": s1}

    def _fail(code: str, msg: str, metrics: dict[str, Any]) -> dict[str, Any]:
        full_msg = f"改词未完成：{msg}" if is_lyric_edit and "改词未完成" not in msg else msg
        return {
            "ok": False,
            "status": "rejected",
            "code": code,
            "reasons": [code],
            "message": full_msg,
            "recovery_action": ERROR_RECOVERY_ACTIONS.get(code, ERROR_RECOVERY_ACTIONS["guide_failed"]),
            "span": span,
            "metrics": metrics,
            "a_needs_review": False,
            "a_review_reason": "",
            "first_fault": "pre_rvc_guide",
        }

    if sr <= 0 or arr.size == 0:
        return _fail("silent_candidate", "导唱音频为空，已跳过下游 RVC 计算并保留直出 A", {"guide_rms": None, "guide_peak": None})
    if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) > CLIP_PEAK_THRESHOLD:
        return _fail("corrupt_audio", "导唱音频存在数值异常或严重削波，已跳过下游 RVC 计算", {"guide_rms": None, "guide_peak": None})
    actual_dur = float(len(arr)) / float(sr)
    rms = float(np.sqrt(np.mean(arr ** 2)))
    peak = float(np.max(np.abs(arr)))
    metrics = {
        "guide_rms": round(rms, 6),
        "guide_peak": round(peak, 6),
        "guide_duration_sec": round(actual_dur, 4),
        "expected_duration_sec": round(float(expected_duration), 4),
    }
    if expected_duration <= 0 or abs(actual_dur - expected_duration) > min(0.12, expected_duration * 0.10):
        return _fail("invalid_duration", "导唱时长与原句不符，已跳过下游 RVC 计算", metrics)
    if rms < SILENT_RMS_THRESHOLD:
        return _fail("silent_candidate", "导唱音频近乎静音，已跳过下游 RVC 计算并保留直出 A", metrics)

    return {
        "ok": True,
        "status": "valid",
        "code": "ok",
        "reasons": [],
        "message": "",
        "recovery_action": "",
        "span": span,
        "metrics": metrics,
        "a_needs_review": False,
        "a_review_reason": "",
        "first_fault": "none",
    }


def evaluate_candidate(
    path: Path | str,
    duration: float,
    direct_a: Path | str = "",
    start: float = 0.0,
    *,
    phrase: dict[str, Any] | None = None,
    action: str = "",
    is_lyric_edit: bool = False,
) -> dict[str, Any]:
    """Structured candidate safety check unified across auto, manual, preview, adopt, and export.

    Preserves the frozen 50 ms frame window, >= 6 consecutive dropout frames, and >= 60% dropout ratio rules.
    Never infers textual accuracy from RMS.
    """
    cand_path = Path(str(path)) if path else Path("")
    p_start = float(start)
    p_dur = float(duration)
    p_end = p_start + max(0.0, p_dur)
    span: dict[str, Any] = {
        "start": p_start,
        "end": p_end,
        "sr": None,
        "start_sample": None,
        "end_sample_exclusive": None,
    }
    metrics: dict[str, Any] = {
        "candidate_rms": None,
        "candidate_peak": None,
        "candidate_duration_sec": None,
        "expected_duration_sec": round(p_dur, 4),
        "frame_count": 0,
        "dropout_ratio": None,
        "max_consecutive_dropout_frames": None,
        "dropout_ms": None,
        "a_rms": None,
        "a_active_ratio": None,
        "a_abnormal": False,
        "unmeasurable_reasons": [],
    }

    def _reject(code: str, msg: str, *, first_fault: str = "post_rvc", a_needs_review: bool = False, a_reason: str = "") -> dict[str, Any]:
        full_msg = f"改词未完成：{msg}" if is_lyric_edit and "改词未完成" not in msg else msg
        return {
            "ok": False,
            "status": "rejected",
            "code": code,
            "reasons": [code],
            "message": full_msg,
            "recovery_action": ERROR_RECOVERY_ACTIONS.get(code, "请保留直出 A 或重新生成。"),
            "span": span,
            "metrics": metrics,
            "a_needs_review": a_needs_review,
            "a_review_reason": a_reason,
            "first_fault": first_fault,
        }

    # 1. Optional lyrics check first for SVS resing actions
    if phrase and phrase.get("notes") and action in RESING:
        l_res = evaluate_lyrics(phrase, is_lyric_edit=is_lyric_edit)
        if not l_res["ok"]:
            return l_res

    # 2. Verify candidate file exists on disk
    if not str(path) or not cand_path.is_file():
        metrics["unmeasurable_reasons"].append("candidate_file_missing")
        return _reject("resource_missing", "候选文件未生成", first_fault="file")

    # 3. Decode candidate audio and validate waveform/duration/energy
    try:
        wav, sr = sf.read(str(cand_path), dtype="float32")
    except (OSError, RuntimeError, ValueError) as exc:
        metrics["unmeasurable_reasons"].append(f"candidate_decode_error:{exc}")
        return _reject("corrupt_audio", f"候选音频校验失败：{exc}", first_fault="file")

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if not len(wav) or sr <= 0:
        metrics["unmeasurable_reasons"].append("candidate_empty")
        return _reject("corrupt_audio", "候选音频为空", first_fault="file")

    span["sr"] = int(sr)
    span["start_sample"] = max(0, int(round(max(0.0, p_start) * sr)))
    span["end_sample_exclusive"] = span["start_sample"] + int(len(wav))

    if not np.isfinite(wav).all() or float(np.max(np.abs(wav))) > CLIP_PEAK_THRESHOLD:
        metrics["unmeasurable_reasons"].append("non_finite_or_severe_clipping")
        return _reject("corrupt_audio", "候选音频存在数值异常或严重削波", first_fault="post_rvc")

    cand_dur = float(len(wav)) / float(sr)
    cand_rms = float(np.sqrt(np.mean(wav ** 2)))
    cand_peak = float(np.max(np.abs(wav)))
    metrics["candidate_duration_sec"] = round(cand_dur, 4)
    metrics["candidate_rms"] = round(cand_rms, 6)
    metrics["candidate_peak"] = round(cand_peak, 6)

    if p_dur <= 0 or abs(cand_dur - p_dur) > min(0.12, p_dur * 0.10):
        return _reject("invalid_duration", "候选时长与原句不符", first_fault="post_rvc")
    if cand_rms < SILENT_RMS_THRESHOLD:
        return _reject("silent_candidate", "候选音频近乎静音", first_fault="post_rvc")

    # 4. Compare same time interval against direct vocal A (frozen 50ms / 6-frame / 60% rule)
    a_needs_review = False
    a_review_reason = ""
    if direct_a and Path(str(direct_a)).is_file():
        try:
            with sf.SoundFile(str(direct_a)) as src:
                s0 = min(len(src), max(0, round(p_start * src.samplerate)))
                src.seek(s0)
                a_raw = src.read(max(1, round(p_dur * src.samplerate)), dtype="float32", always_2d=True)
                a_mono = a_raw.mean(axis=1)
                a_rms = float(np.sqrt(np.mean(a_mono ** 2))) if len(a_mono) else 0.0
                a_levels = _levels(a_mono, src.samplerate)
            b_levels = _levels(wav, sr)
            count = min(len(a_levels), len(b_levels))
            metrics["a_rms"] = round(a_rms, 6)
            metrics["a_active_ratio"] = round(float(np.mean(a_levels > A_ACTIVE_RMS_THRESHOLD)), 4) if len(a_levels) else 0.0
            metrics["frame_count"] = int(count)

            if a_rms < SILENT_RMS_THRESHOLD or not np.isfinite(a_mono).all():
                a_needs_review = True
                a_review_reason = "直出 A 在该区间近乎静音或异常，请人工复核该句。"
                metrics["a_abnormal"] = True

            if count > 0:
                # Ignore breaths and shared rests. Require 6 consecutive 50 ms frames or >= 60% missing ratio.
                missing = (a_levels[:count] > A_ACTIVE_RMS_THRESHOLD) & (
                    b_levels[:count] < a_levels[:count] * B_DROPOUT_REL_RATIO
                )
                dropout_ratio = float(missing.mean())
                max_consec = _max_consecutive_true(missing)
                dropout_ms = round(float(np.sum(missing)) * (CHECK_FRAME_SEC * 1000.0), 1)
                metrics["dropout_ratio"] = round(dropout_ratio, 4)
                metrics["max_consecutive_dropout_frames"] = int(max_consec)
                metrics["dropout_ms"] = dropout_ms
                if dropout_ratio >= DROPOUT_RATIO_THRESHOLD or max_consec >= DROPOUT_CONSECUTIVE_FRAMES:
                    return _reject(
                        "new_dropout",
                        "候选在原人声有声处出现明显断音",
                        first_fault="post_rvc",
                        a_needs_review=a_needs_review,
                        a_reason=a_review_reason,
                    )
        except (OSError, RuntimeError, ValueError) as exc:
            a_needs_review = True
            a_review_reason = f"直出 A 音频回读异常（{exc}），请人工复核该句。"
            metrics["a_abnormal"] = True
            metrics["unmeasurable_reasons"].append(f"direct_a_read_error:{exc}")
    elif direct_a:
        a_needs_review = True
        a_review_reason = "直出 A 音频文件缺失，请人工复核该句。"
        metrics["a_abnormal"] = True
        metrics["unmeasurable_reasons"].append("direct_a_missing")

    return {
        "ok": True,
        "status": "needs_review" if a_needs_review else "valid",
        "code": "ok",
        "reasons": [],
        "message": "",
        "recovery_action": "",
        "span": span,
        "metrics": metrics,
        "a_needs_review": a_needs_review,
        "a_review_reason": a_review_reason,
        "first_fault": "none",
    }


def check_candidate(path: Path, duration: float, direct_a="", start=0.0) -> tuple[bool, str]:
    """Reject broken files and obvious dropouts. Never infer textual accuracy from RMS."""
    res = evaluate_candidate(path, duration, direct_a=direct_a, start=start)
    return bool(res["ok"]), "" if res["ok"] else str(res["message"])
