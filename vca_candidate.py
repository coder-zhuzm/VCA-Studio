"""Shared V3 checks. No dependency on the app or the inference worker."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

RESING = {"resing_f0", "resing_midi"}
FORBIDDEN_RVC_BACKENDS: frozenset[str] = frozenset({
    "bypass_no_rvc",
    "test_fallback_bypass",
    "pitch_shift_fallback",
})

# Frozen Q03 baseline thresholds (do not alter without holdout listening evidence)
CHECK_FRAME_SEC: float = 0.05
DROPOUT_CONSECUTIVE_FRAMES: int = 6
DROPOUT_RATIO_THRESHOLD: float = 0.60
A_ACTIVE_RMS_THRESHOLD: float = 0.003
B_DROPOUT_REL_RATIO: float = 0.02
SILENT_RMS_THRESHOLD: float = 1e-4
CLIP_PEAK_THRESHOLD: float = 1.5
MIN_SINGABLE_NOTE_SEC: float = 0.06

_LYRIC_STRIP_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>—…·~～\-]+")
_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_KANA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
_NON_MANDARIN_DIALECTS = {"yue", "nan"}

ERROR_RECOVERY_ACTIONS: dict[str, str] = {
    "lyrics_unconfirmed": "请先填写并确认本句歌词，或改选「仅重跑 RVC」/保留直出 A。",
    "lyric_reflow_incomplete": "改词未完成：请缩短或调整本句歌词字数/音符时长后重试，原直出 A 仍可听。",
    "cross_phrase_overflow": "本句音符时间越过下一句边界，请先调整句尾时长或精简字数。",
    "note_too_short": "存在过短无法清晰发音的音符（<60ms），请精简字数或延长本句时长，或改选「仅重跑 RVC」。",
    "phoneme_unsupported": "当前包含不支持的音素或非普通话语种，请改用可发音汉字或改选「仅重跑 RVC」。",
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
    raw_idx = float(preset.get("index_rate", 0.7))
    return {
        "protect": max(0.0, round(float(preset.get("protect", 0.33)) - 0.12, 3)),
        "index_rate": 0.0 if raw_idx <= 0.0 else max(0.0, round(raw_idx - 0.15, 3)),
        "rms_mix_rate": float(preset.get("rms_mix_rate", 0.8)),
    }


def strip_lyric_punctuation(text: str) -> str:
    return _LYRIC_STRIP_RE.sub("", str(text or ""))


def detect_lyrics_language(text: str, *, requested_language: str = "") -> str:
    """Classify lyric text language: zh, yue, nan, en, ja, ko, mixed, or unknown."""
    req = str(requested_language or "").strip().lower()
    if req in ("yue", "cantonese", "zh-hk", "zh-yue"):
        return "yue"
    if req in ("nan", "hokkien", "minnan", "zh-tw-nan"):
        return "nan"
    cleaned = strip_lyric_punctuation(text)
    if not cleaned:
        return req if req in ("zh", "en", "ja", "ko", "mixed") else "unknown"

    has_hanzi = bool(_HANZI_RE.search(cleaned))
    has_latin = bool(_LATIN_RE.search(cleaned))
    has_kana = bool(_KANA_RE.search(cleaned))
    has_hangul = bool(_HANGUL_RE.search(cleaned))
    has_other = any(
        not (
            _HANZI_RE.fullmatch(ch)
            or _LATIN_RE.fullmatch(ch)
            or _KANA_RE.fullmatch(ch)
            or _HANGUL_RE.fullmatch(ch)
        )
        for ch in cleaned
    )

    script_count = sum(1 for flag in (has_hanzi, has_latin, has_kana, has_hangul) if flag)
    if script_count >= 2 or (has_hanzi and has_other):
        return "mixed"
    if has_hanzi:
        return "zh"
    if has_latin:
        return "en"
    if has_kana:
        return "ja"
    if has_hangul:
        return "ko"
    return "unknown"


def normalize_lyric_provenance(phrase: dict[str, Any], *, requested_language: str = "") -> dict[str, Any]:
    """Normalize lyrics_source / lyrics_language / lyrics_confirmed / pronunciation_verified safely.

    Hard invariant (Q04): Chinese ASR (`lyrics_source == "asr"`) can NEVER be auto-marked
    as Cantonese (`yue`) or Min-Nan (`nan`) pronunciation-verified.
    """
    notes = phrase.get("notes") or []
    aligned_text = "".join(
        str(n.get("char") or "").strip()
        for n in notes
        if n.get("type") not in ("rest", "slur") and str(n.get("char") or "").strip() != "-"
    )
    raw_text = str(phrase.get("new_lyrics") or phrase.get("orig_lyrics") or aligned_text or "")
    source = str(phrase.get("lyrics_source") or "").strip().lower()
    req_lang = str(requested_language or phrase.get("lyrics_language") or "").strip().lower()
    lang = detect_lyrics_language(raw_text or aligned_text, requested_language=req_lang)

    if "lyrics_confirmed" in phrase and phrase["lyrics_confirmed"] is not None:
        confirmed = bool(phrase["lyrics_confirmed"])
    elif source in ("confirmed", "provided"):
        confirmed = True
    elif source in ("asr", "missing"):
        confirmed = False
    else:
        # Legacy phrase without provenance: confirmed is None (backward-compatible unless placeholder)
        confirmed = None

    raw_pron = phrase.get("pronunciation_verified")
    if source == "asr" and lang in _NON_MANDARIN_DIALECTS:
        # Hard guard: Chinese ASR output MUST NEVER be auto-marked as Cantonese/Min-Nan verified
        pron_verified = False
    elif raw_pron is not None:
        pron_verified = bool(raw_pron)
    elif lang == "zh" and source in ("confirmed", "provided"):
        pron_verified = True
    elif lang in _NON_MANDARIN_DIALECTS:
        pron_verified = False
    else:
        pron_verified = bool(lang == "zh" and confirmed is not False)

    return {
        "lyrics_source": source or ("missing" if not (aligned_text or raw_text) else "legacy"),
        "lyrics_language": lang,
        "lyrics_confirmed": confirmed,
        "pronunciation_verified": pron_verified,
        "lyrics_revision": int(phrase.get("lyrics_revision") or 0),
    }


def evaluate_lyrics(
    phrase: dict,
    *,
    is_lyric_edit: bool = False,
    next_phrase_start: float | None = None,
    allow_unconfirmed_asr: bool = False,
) -> dict[str, Any]:
    """Structured lyric & note-alignment check shared across auto and manual paths."""
    notes = phrase.get("notes") or []
    lyric_notes = [
        n
        for n in notes
        if n.get("type") not in ("rest", "slur") and str(n.get("char") or "").strip() != "-"
    ]
    text = "".join(str(n.get("char") or "").strip() for n in lyric_notes)
    source = str(phrase.get("lyrics_source") or "").strip().lower()
    prov = normalize_lyric_provenance(phrase)
    lang = str(prov["lyrics_language"])
    confirmed = prov["lyrics_confirmed"]
    pron_verified = bool(prov["pronunciation_verified"])

    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or p_start)
    span = {"start": p_start, "end": p_end, "sr": None, "start_sample": None, "end_sample_exclusive": None}
    issues: list[dict[str, Any]] = []

    def _reject(
        code: str,
        msg: str,
        *,
        reasons: list[str] | None = None,
        recommended_fallback: str = "keep_direct",
        extra_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        full_msg = f"改词未完成：{msg}" if is_lyric_edit and "改词未完成" not in msg else msg
        m: dict[str, Any] = {
            "aligned_char_count": len(text),
            "lyrics_source": prov["lyrics_source"],
            "lyrics_language": lang,
            "lyrics_confirmed": confirmed,
            "pronunciation_verified": pron_verified,
            "lyrics_revision": prov["lyrics_revision"],
        }
        if extra_metrics:
            m.update(extra_metrics)
        return {
            "ok": False,
            "status": "rejected",
            "code": code,
            "reasons": reasons or [code],
            "message": full_msg,
            "recovery_action": ERROR_RECOVERY_ACTIONS.get(code, ERROR_RECOVERY_ACTIONS["lyrics_unconfirmed"]),
            "recommended_fallback": recommended_fallback,
            "provenance": prov,
            "issues": issues,
            "span": span,
            "metrics": m,
            "a_needs_review": False,
            "a_review_reason": "",
            "first_fault": "lyrics",
        }

    # 1. Missing text / legacy unmarked all-啦 placeholder
    if not text or source == "missing" or (
        re.fullmatch("啦+", text) and source not in ("provided", "confirmed")
    ):
        issues.append({"index": 0, "char": text, "code": "lyrics_unconfirmed", "detail": "缺少可信歌词或存在未确认旧占位"})
        return _reject(
            "lyrics_unconfirmed",
            "本句缺少可信歌词，请先填写并确认本句歌词，或选「仅重跑 RVC」。",
            recommended_fallback="keep_direct",
        )

    # 2. Dialect pronunciation verification guard (Chinese ASR MUST NEVER pass as verified yue/nan)
    if lang in _NON_MANDARIN_DIALECTS and (source == "asr" or not pron_verified):
        issues.append(
            {
                "index": 0,
                "char": text,
                "code": "lyrics_unconfirmed",
                "detail": f"语种 {lang} 发音未经核验（中文 ASR 结果不可自动标为粤语/闽南语已验证）",
            }
        )
        return _reject(
            "lyrics_unconfirmed",
            f"当前乐句标记为 {lang} 方言但发音未验证，已主动降级优先直换或仅重跑 RVC。",
            reasons=["lyrics_unconfirmed", "dialect_unverified"],
            recommended_fallback="keep_direct",
        )

    # 3. Unconfirmed ASR or explicitly unconfirmed phrase -> degrade to keep_direct / rvc_retry
    if (source == "asr" and not allow_unconfirmed_asr and confirmed is not True) or (confirmed is False):
        issues.append(
            {
                "index": 0,
                "char": text,
                "code": "lyrics_unconfirmed",
                "detail": "自动识词尚未人工确认，不直接触发普通话重唱",
            }
        )
        return _reject(
            "lyrics_unconfirmed",
            "本句歌词来自自动识词且尚未人工确认，建议先核对歌词，或优先保留直出 A / 仅重跑 RVC。",
            recommended_fallback="rvc_retry",
        )

    # 4. Per-character missing/extra check against new_lyrics
    target_text = strip_lyric_punctuation(str(phrase.get("new_lyrics") or ""))
    if target_text and target_text != text:
        missing_cnt = max(0, len(target_text) - len(text))
        extra_cnt = max(0, len(text) - len(target_text))
        issues.append(
            {
                "index": 0,
                "char": target_text,
                "code": "lyric_reflow_incomplete",
                "detail": f"目标 {len(target_text)} 字 vs 对齐 {len(text)} 字（漏字 {missing_cnt} / 多字 {extra_cnt}）",
            }
        )
        return _reject(
            "lyric_reflow_incomplete",
            "歌词与音符未完整对齐，继续重唱可能漏字或多字。请核对本句歌词与时长。",
            recommended_fallback="keep_direct",
            extra_metrics={
                "target_char_count": len(target_text),
                "missing_char_count": missing_cnt,
                "extra_char_count": extra_cnt,
            },
        )

    # 5. Per-character language / unsupported phoneme check (Mandarin SoulX requires Hanzi)
    unsupported_chars: list[str] = []
    for idx, n in enumerate(lyric_notes):
        ch = str(n.get("char") or "").strip()
        if not ch:
            continue
        if not _HANZI_RE.fullmatch(ch):
            unsupported_chars.append(ch)
            issues.append(
                {
                    "index": idx,
                    "char": ch,
                    "code": "phoneme_unsupported",
                    "detail": f"字符「{ch}」不属于普通话可读汉字音素",
                }
            )
    if unsupported_chars or lang in ("en", "ja", "ko", "mixed", "unknown"):
        return _reject(
            "phoneme_unsupported",
            f"检测到混合语种或不支持的音素字符（{''.join(unsupported_chars[:8]) or lang}），建议保留直出 A 或仅重跑 RVC。",
            recommended_fallback="rvc_retry",
            extra_metrics={"unsupported_chars": unsupported_chars},
        )

    # 6. Cross-phrase boundary overflow check
    if next_phrase_start is not None:
        limit = float(next_phrase_start)
        overflowed = False
        if p_end > limit + 1e-4:
            overflowed = True
        for idx, n in enumerate(notes):
            ne = float(n.get("end") or 0.0)
            if ne > limit + 1e-4:
                overflowed = True
                issues.append(
                    {
                        "index": idx,
                        "char": str(n.get("char") or ""),
                        "code": "cross_phrase_overflow",
                        "detail": f"音符结束 {ne:.3f}s 越过下一句起点 {limit:.3f}s",
                    }
                )
        if overflowed:
            return _reject(
                "cross_phrase_overflow",
                f"本句时间轴越过下一句起点（{limit:.2f}s），请调整字数或时长后再重唱。",
                recommended_fallback="keep_direct",
                extra_metrics={"next_phrase_start": round(limit, 4)},
            )

    # 7. Overly short lyric note duration check (< 60 ms)
    short_indices: list[int] = []
    for idx, n in enumerate(lyric_notes):
        if "start" in n and "end" in n:
            ndur = float(n.get("end") or 0.0) - float(n.get("start") or 0.0)
            if ndur < MIN_SINGABLE_NOTE_SEC - 1e-6:
                short_indices.append(idx)
                issues.append(
                    {
                        "index": idx,
                        "char": str(n.get("char") or ""),
                        "code": "note_too_short",
                        "detail": f"「{n.get('char', '')}」时长 {ndur * 1000:.0f}ms 低于 {int(MIN_SINGABLE_NOTE_SEC * 1000)}ms",
                    }
                )
    if short_indices:
        return _reject(
            "note_too_short",
            f"存在 {len(short_indices)} 个过短音符（<{int(MIN_SINGABLE_NOTE_SEC * 1000)}ms），强行重唱易吞字，建议精简字数或仅重跑 RVC。",
            recommended_fallback="rvc_retry",
            extra_metrics={"short_note_count": len(short_indices)},
        )

    return {
        "ok": True,
        "status": "valid",
        "code": "ok",
        "reasons": [],
        "message": "",
        "recovery_action": "",
        "recommended_fallback": "none",
        "provenance": prov,
        "issues": [],
        "span": span,
        "metrics": {
            "aligned_char_count": len(text),
            "lyrics_source": prov["lyrics_source"],
            "lyrics_language": lang,
            "lyrics_confirmed": confirmed,
            "pronunciation_verified": pron_verified,
            "lyrics_revision": prov["lyrics_revision"],
        },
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


# Diagnostic priors, not a universal definition of a swallowed syllable.
# Timings are on the reference clock. No waveform is resynthesized or mixed here.
def _voice_envelope(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int]:
    width = max(1, round(sr * .03))
    # Round absolute positions (do not accumulate rounded hops at nonstandard rates).
    starts = np.rint(np.arange(int(len(x) * 100 / sr) + 1) * (sr / 100)).astype(np.int64)
    starts = starts[starts + width <= len(x)]
    energy = np.concatenate(([0.], np.cumsum(np.square(x, dtype=np.float64))))
    db = 10 * np.log10(np.maximum((energy[starts + width] - energy[starts]) / width, 1e-14))
    return db, starts, width


def _align_phrase_envelopes(ref: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Track a bounded delay per second, on a common 10-ms grid, not on waveform phase."""
    n = min(len(ref), len(out))
    grid = np.arange(n)
    picked = grid.copy()
    anchored = np.zeros(n, dtype=bool)
    lags = []
    ref = np.maximum(ref, max(-85., float(np.max(ref)) - 45.))
    out = np.maximum(out, max(-85., float(np.max(out)) - 45.))
    for pos in range(0, n, 100):
        last = min(n, pos + 100)
        # Compare lags on identical support so a displaced gap can't be "fixed"
        # by dropping the unmatched end. A weak/flat match is not a timing anchor.
        bound = min(20, n // 6)
        lo, hi = max(bound, pos - 75), min(n - bound, last + 75)
        a = ref[lo:hi]
        lag, strong = 0, False
        if len(a) >= 12 and np.std(a) >= 2:
            a = a - a.mean()
            norm = np.linalg.norm(a)
            best, zero = -1., -1.
            for k in sorted(range(-bound, bound + 1), key=abs):
                b = out[lo + k:hi + k]
                b = b - b.mean()
                corr = float(np.dot(a, b) / max(1e-8, norm * np.linalg.norm(b)))
                if k == 0:
                    zero = corr
                if corr > best + 1e-5:
                    best, lag = corr, k
            strong = best >= .72
            if not strong or best - zero < .05:
                lag = 0
        picked[pos:last] += lag
        anchored[pos:last] = strong
        lags.append(lag * 10)
    return picked, anchored, lags


def vocal_dropout_evidence(
    ref: np.ndarray, ref_sr: int, out: np.ndarray, out_sr: int, *, start_sec: float = 0.,
    attenuation_db: float = 16., min_support_ms: float = 90.,
    recovery_intervals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Conservative loss of sustained voiced energy, not an ASR/word error rate.

    Estimate level shift on jointly audible samples. For unanchored/flat sections,
    report only holes that cannot be explained by a shift up to ±200 ms (the
    reference is active throughout that neighbourhood). Broad-band breath/noise
    alone is insufficient. Tunable priors require real listening calibration.
    """
    result = {"status": "insufficient_evidence", "intervals": [], "gain_db": None, "offsets_ms": [],
              "recovered": []}
    if min(ref_sr, out_sr) <= 0 or not len(ref) or not len(out):
        return result
    if not np.isfinite(ref).all() or not np.isfinite(out).all():
        return result
    a, starts, width = _voice_envelope(ref, ref_sr)
    b, b_starts, b_width = _voice_envelope(out, out_sr)
    n = min(len(a), len(b))
    if n < 8:
        return result
    a, b = a[:n], b[:n]
    active = a > max(-64., float(np.percentile(a, 95)) - 30.)
    if not np.any(active):
        return result
    ids, anchored, lags = _align_phrase_envelopes(a, b)
    valid = (ids >= 0) & (ids < n)
    paired = b[np.clip(ids, 0, n-1)]
    # Digital silence throughout has no measurable gain; don't normalize it away.
    silent = np.max(np.abs(out)) < 1e-8
    shared = active & valid & (paired > -110)
    if not silent and np.count_nonzero(shared) < 5:
        return result
    gain = 0. if silent else float(np.median((paired - a)[shared]))
    loss = a + gain - paired
    mask = active & valid & (loss >= attenuation_db)
    result.update(status="measured", gain_db=None if silent else round(gain, 2), offsets_ms=lags)
    def voiced_checker(x, sr, starts_, width_):
        window = np.hanning(width_)
        hz = np.fft.rfftfreq(width_, 1. / sr)
        band = (hz >= 65.) & (hz <= 2400.)
        def check(i):
            frame = x[starts_[i]:starts_[i]+width_]
            spec = np.abs(np.fft.rfft(window * (frame - np.mean(frame)))) ** 2
            total = np.sum(spec)
            voiced = spec[band]
            return (total > 1e-14 and len(voiced) >= 4 and np.sum(voiced) >= .5 * total
                    and np.sum(np.partition(voiced, -4)[-4:]) >= .40 * total)
        return check

    ref_voiced = voiced_checker(ref, ref_sr, starts, width)
    for i in np.flatnonzero(mask):
        if not (silent or anchored[i]):
            # Guard ambiguous onsets, tails, pauses, and quiet->loud transitions.
            pad = 20
            if (i < pad or i + pad >= n or np.min(a[i-pad:i+pad+1]) + gain - paired[i] < attenuation_db):
                mask[i] = False
                continue
        # Broad-band breath/frication alone is insufficient.
        mask[i] = ref_voiced(i)
    if recovery_intervals:
        out_voiced = voiced_checker(out, out_sr, b_starts, b_width)
        for span in recovery_intervals:
            lo = max(0, int(np.ceil((span["start_sec"] - start_sec)*100 - 1e-6)))
            hi = min(n, int(np.floor((span["end_sec"] - start_sec - .03)*100 + 1e-6))+1)
            idx = np.arange(lo, hi)
            idx = idx[active[idx] & valid[idx]]
            # Absence of newly flagged losses is NOT proof of recovery: require
            # voiced, level-matched output within the originally damaged span.
            hits = sum(abs(loss[i]) <= 8. and out_voiced(ids[i]) for i in idx)
            result["recovered"].append(bool(len(idx) >= 5 and hits >= .75 * max(hi-lo, 1)))
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for lo, stop in edges.reshape(-1, 2):
        dur = (stop - lo - 1) * 10 + 30
        if dur >= min_support_ms:
            attenuation = float(np.median(loss[lo:stop]))
            result["intervals"].append({
                "start_sec": round(start_sec + lo * .01, 4),
                "end_sec": round(start_sec + lo * .01 + dur * .001, 4),
                "duration_ms": int(dur), "relative_loss_db": round(attenuation, 1),
                # Qualitative strength of the acoustic evidence, not probability.
                "confidence": "high" if attenuation >= 24 and (silent or anchored[lo:stop].all()) else "moderate",
            })
    return result


def evaluate_candidate(
    path: Path | str,
    duration: float,
    direct_a: Path | str = "",
    start: float = 0.0,
    *,
    phrase: dict[str, Any] | None = None,
    action: str = "",
    is_lyric_edit: bool = False,
    automatic: bool = False,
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
                a_sr = src.samplerate
                a_levels = _levels(a_mono, a_sr)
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
            if automatic:
                local = vocal_dropout_evidence(a_mono, a_sr, wav, sr, start_sec=p_start)
                metrics["a_to_candidate_integrity"] = local
                if local["intervals"]:
                    return _reject("new_dropout", "自动候选在直出 A 的有声区出现新增局部失声。",
                                   a_needs_review=a_needs_review, a_reason=a_review_reason)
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


def compute_pitch_metrics(
    est_f0_hz: np.ndarray | list[float],
    ref_f0_hz: np.ndarray | list[float],
    *,
    hop_sec: float = 0.01,
    fmin_hz: float = 40.0,
) -> dict[str, Any]:
    """Compute voiced-only cent deviation, octave jumps, and voiced miss/false-alarm rates.

    Unvoiced frames (`<= fmin_hz` or non-finite) are strictly excluded from cent calculations.
    """
    est = np.asarray(est_f0_hz, dtype=np.float64).ravel()
    ref = np.asarray(ref_f0_hz, dtype=np.float64).ravel()
    n = min(len(est), len(ref))
    if n == 0:
        return {
            "total_frames": 0,
            "ref_voiced_frames": 0,
            "est_voiced_frames": 0,
            "voiced_compared_frames": 0,
            "cent_error_median": None,
            "cent_error_p90": None,
            "cent_error_mean": None,
            "voiced_miss_rate": None,
            "voiced_false_alarm_rate": None,
            "octave_jump_count": 0,
            "octave_jump_rate": 0.0,
            "hop_sec": float(hop_sec),
        }

    est = est[:n]
    ref = ref[:n]
    est_v = np.isfinite(est) & (est > fmin_hz)
    ref_v = np.isfinite(ref) & (ref > fmin_hz)
    both_v = est_v & ref_v

    n_ref_v = int(np.sum(ref_v))
    n_est_v = int(np.sum(est_v))
    n_both = int(np.sum(both_v))
    n_ref_unv = int(n - n_ref_v)

    if n_both > 0:
        cents = 1200.0 * np.log2(est[both_v] / ref[both_v])
        abs_cents = np.abs(cents)
        cent_med: float | None = round(float(np.median(abs_cents)), 2)
        cent_p90: float | None = round(float(np.percentile(abs_cents, 90)), 2)
        cent_mean: float | None = round(float(np.mean(abs_cents)), 2)
        ref_octave_jumps = int(np.sum(abs_cents >= 1050.0))
    else:
        cent_med = None
        cent_p90 = None
        cent_mean = None
        ref_octave_jumps = 0

    # Adjacent voiced frame jumps in est that are NOT mirrored by ref
    adj_jumps = 0
    if n_est_v >= 2:
        est_idx = np.where(est_v)[0]
        est_midi = 69.0 + 12.0 * np.log2(est[est_idx] / 440.0)
        for k in range(len(est_idx) - 1):
            i0, i1 = int(est_idx[k]), int(est_idx[k + 1])
            if (i1 - i0) > 5:
                continue
            step_est = abs(float(est_midi[k + 1] - est_midi[k]))
            if step_est >= 10.5:
                # Exclude intentional leaps present in ref at the same indices
                if ref_v[i0] and ref_v[i1]:
                    step_ref = abs(12.0 * float(np.log2(ref[i1] / ref[i0])))
                    if step_ref >= 9.5:
                        continue
                adj_jumps += 1

    oct_count = max(adj_jumps, ref_octave_jumps)
    oct_rate = round(float(oct_count) / float(max(1, n_both or n_est_v)), 4) if (n_both or n_est_v) else 0.0
    miss_rate = round(float(np.sum(ref_v & (~est_v))) / float(n_ref_v), 4) if n_ref_v > 0 else None
    fa_rate = round(float(np.sum((~ref_v) & est_v)) / float(n_ref_unv), 4) if n_ref_unv > 0 else None

    return {
        "total_frames": int(n),
        "ref_voiced_frames": n_ref_v,
        "est_voiced_frames": n_est_v,
        "voiced_compared_frames": n_both,
        "cent_error_median": cent_med,
        "cent_error_p90": cent_p90,
        "cent_error_mean": cent_mean,
        "voiced_miss_rate": miss_rate,
        "voiced_false_alarm_rate": fa_rate,
        "octave_jump_count": int(oct_count),
        "octave_jump_rate": oct_rate,
        "hop_sec": float(hop_sec),
    }


def _contour_expressive_std_cents(f0_hz: np.ndarray, fmin_hz: float = 40.0) -> float:
    """Measure local pitch expressiveness (vibrato/glide variation in cents) on voiced frames."""
    arr = np.asarray(f0_hz, dtype=np.float64).ravel()
    voiced = arr[np.isfinite(arr) & (arr > fmin_hz)]
    if voiced.size < 8:
        return 0.0
    cents = 1200.0 * np.log2(voiced / float(np.median(voiced)))
    return float(np.std(cents))


def evaluate_candidate_improvement(
    *,
    issue_type: str = "",
    ref_f0_hz: np.ndarray | list[float] | None = None,
    a_f0_hz: np.ndarray | list[float] | None = None,
    b_f0_hz: np.ndarray | list[float] | None = None,
    src_hf_ratio: float | None = None,
    a_hf_ratio: float | None = None,
    b_hf_ratio: float | None = None,
    src_va_ratio: float | None = None,
    a_va_ratio: float | None = None,
    b_va_ratio: float | None = None,
    a_rms: float | None = None,
    b_rms: float | None = None,
    src_rms: float | None = None,
) -> dict[str, Any]:
    """Verify whether candidate B has genuine improvement evidence over direct A.

    Rules (Q05):
      - Never switch without genuine improvement evidence.
      - Never treat melody flattening (stripping natural vibrato/glide) as an improvement.
    """
    melody_flattened = False
    reasons: list[str] = []
    evidence: dict[str, Any] = {"issue_type": issue_type}

    if ref_f0_hz is not None and a_f0_hz is not None and b_f0_hz is not None:
        ref_arr = np.asarray(ref_f0_hz, dtype=np.float64).ravel()
        a_arr = np.asarray(a_f0_hz, dtype=np.float64).ravel()
        b_arr = np.asarray(b_f0_hz, dtype=np.float64).ravel()

        m_a = compute_pitch_metrics(a_arr, ref_arr)
        m_b = compute_pitch_metrics(b_arr, ref_arr)
        ref_std = _contour_expressive_std_cents(ref_arr)
        a_std = _contour_expressive_std_cents(a_arr)
        b_std = _contour_expressive_std_cents(b_arr)

        evidence["pitch_a"] = m_a
        evidence["pitch_b"] = m_b
        evidence["ref_expressive_std_cents"] = round(ref_std, 2)
        evidence["a_expressive_std_cents"] = round(a_std, 2)
        evidence["b_expressive_std_cents"] = round(b_std, 2)

        a_med = m_a["cent_error_median"]
        b_med = m_b["cent_error_median"]
        a_oct = int(m_a["octave_jump_count"])
        b_oct = int(m_b["octave_jump_count"])

        # Flattening guard: ref & A had natural pitch modulation (>=15c std) and B flattened it (<35% of ref)
        # without fixing a major pitch failure (octave jump or >100c error in A).
        major_a_pitch_fault = (a_oct >= 2) or (a_med is not None and a_med >= 100.0)
        if ref_std >= 15.0 and a_std >= ref_std * 0.50 and b_std < ref_std * 0.35 and not major_a_pitch_fault:
            melody_flattened = True
            return {
                "improved": False,
                "should_switch": False,
                "melody_flattened": True,
                "reason": "候选将原旋律自然起伏拉直（未修复真实音高错误），不视为改善，保留直出 A。",
                "evidence": evidence,
            }

        pitch_improved = False
        if a_oct >= 2 and b_oct < a_oct:
            pitch_improved = True
            reasons.append(f"八度跳变减少 ({a_oct}→{b_oct})")
        if a_med is not None and b_med is not None and (a_med - b_med) >= 30.0:
            pitch_improved = True
            reasons.append(f"有声帧音分偏差改善 ({a_med:.1f}c→{b_med:.1f}c)")
        if issue_type in ("pitch_error", "octave_jump"):
            return {
                "improved": pitch_improved,
                "should_switch": pitch_improved,
                "melody_flattened": melody_flattened,
                "reason": "；".join(reasons) if pitch_improved else "候选未显示真实音高改善证据，保留直出 A。",
                "evidence": evidence,
            }

    if issue_type == "rvc_mumble":
        artic_improved = False
        if src_hf_ratio is not None and a_hf_ratio is not None and b_hf_ratio is not None:
            hf_gain = float(b_hf_ratio) - float(a_hf_ratio)
            evidence["hf_gain"] = round(hf_gain, 4)
            if hf_gain >= max(0.03, float(src_hf_ratio) * 0.15):
                artic_improved = True
                reasons.append(f"高频辅音能量回升 ({a_hf_ratio:.2f}→{b_hf_ratio:.2f})")
        if src_va_ratio is not None and a_va_ratio is not None and b_va_ratio is not None:
            va_gain = float(b_va_ratio) - float(a_va_ratio)
            evidence["va_gain"] = round(va_gain, 4)
            if va_gain >= 0.10:
                artic_improved = True
                reasons.append(f"有效发声占比提升 ({a_va_ratio:.0%}→{b_va_ratio:.0%})")
        if src_rms is not None and a_rms is not None and b_rms is not None and src_rms > 1e-4:
            if a_rms < src_rms * 0.45 and b_rms >= a_rms * 1.35:
                artic_improved = True
                reasons.append("能量衰减明显改善")
        return {
            "improved": artic_improved,
            "should_switch": artic_improved,
            "melody_flattened": melody_flattened,
            "reason": "；".join(reasons) if artic_improved else "换声重试未见清晰度或有效发声改善，保留直出 A。",
            "evidence": evidence,
        }

    return {
        "improved": bool(reasons),
        "should_switch": bool(reasons),
        "melody_flattened": melody_flattened,
        "reason": "；".join(reasons) if reasons else "缺少明确改善证据，保留直出 A。",
        "evidence": evidence,
    }


def _has_hard_clipping(wav: np.ndarray, *, ceil: float = 0.992, min_consec: int = 3) -> bool:
    if wav.size < min_consec:
        return False
    clipped = np.abs(wav) >= ceil
    if not bool(np.any(clipped)):
        return False
    return _max_consecutive_true(clipped) >= min_consec


def _find_impulse_spikes(wav: np.ndarray, sr: int) -> list[int]:
    """Find sharp transient impulse spikes (distinct from broadband sibilance and smooth tones)."""
    if wav.size < max(64, int(sr * 0.04)) or sr <= 0:
        return []
    arr = wav.astype(np.float64)
    diffs = np.abs(np.diff(arr))
    hop = max(1, int(round(sr * 0.01)))  # 10ms frames
    n_frames = len(arr) // hop
    if n_frames < 3:
        return []
    f_rms = np.array(
        [float(np.sqrt(np.mean(arr[i * hop : (i + 1) * hop] ** 2) + 1e-12)) for i in range(n_frames)],
        dtype=np.float64,
    )
    spikes: list[int] = []
    for i in range(n_frames):
        s0 = i * hop
        s1 = min(len(arr), s0 + hop)
        seg = arr[s0:s1]
        seg_diff = diffs[s0 : max(s0 + 1, s1 - 1)]
        local_peak = float(np.max(np.abs(seg)))
        max_step = float(np.max(seg_diff)) if seg_diff.size else 0.0
        # Neighboring baseline RMS (excluding current frame)
        nb_lo = max(0, i - 3)
        nb_hi = min(n_frames, i + 4)
        nb_vals = [f_rms[j] for j in range(nb_lo, nb_hi) if j != i]
        nb_med = float(np.median(nb_vals)) if nb_vals else float(f_rms[i])
        crest = local_peak / max(nb_med, 1e-4)
        # Single-sample/impulse pop: high amplitude, huge instantaneous sample jump, and high local crest
        if local_peak >= 0.35 and max_step >= 0.45 and crest >= 5.0:
            spikes.append(s0 + int(np.argmax(np.abs(seg))))
    return spikes


def detect_audio_artifacts(
    wav: np.ndarray,
    sr: int,
    *,
    ref_wav: np.ndarray | None = None,
    ref_sr: int | None = None,
    f0_hz: np.ndarray | list[float] | None = None,
    hop_sec: float = 0.01,
    seam_samples: list[int] | None = None,
) -> dict[str, Any]:
    """Separately detect source clipping, model-introduced spikes, seam pops, sustained narrowband tones, and monitor feedback.

    Excludes normal sustained high notes (k * F0 harmonics), natural vibrato, and broadband sibilance.
    Sustained narrowband tones are strictly flag-only (`auto_notch_applied=False`).
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1).astype(np.float32)

    ref_arr: np.ndarray | None = None
    if ref_wav is not None:
        r = np.asarray(ref_wav, dtype=np.float32)
        if r.ndim > 1:
            r = np.mean(r, axis=-1).astype(np.float32)
        if ref_sr and int(ref_sr) != int(sr) and r.size > 0 and arr.size > 0:
            x_old = np.linspace(0.0, 1.0, len(r), endpoint=False)
            x_new = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            r = np.interp(x_new, x_old, r).astype(np.float32)
        ref_arr = r

    # 1. Source already clipped?
    source_clipped = bool(ref_arr is not None and _has_hard_clipping(ref_arr))
    source_clipping_notice = (
        "原录音已存在削波失真，处理结果不宣称已完全还原。" if source_clipped else ""
    )

    # 2. Model-introduced transient impulse spikes (exclude spikes already present in ref_wav)
    cand_spikes = _find_impulse_spikes(arr, sr)
    ref_spikes = _find_impulse_spikes(ref_arr, sr) if ref_arr is not None else []
    tol_samples = max(1, int(round(sr * 0.02)))
    new_spikes = [
        sp for sp in cand_spikes if not any(abs(sp - rsp) <= tol_samples for rsp in ref_spikes)
    ]
    model_new_spike = bool(new_spikes)

    # 3. Seam pop detection at explicit splice boundaries
    seam_pop = False
    seam_jump_max = 0.0
    if seam_samples and arr.size > 16:
        half_win = max(4, int(round(sr * 0.004)))
        nb_win = max(64, int(round(sr * 0.02)))
        diffs = np.abs(np.diff(arr.astype(np.float64)))
        for sp in seam_samples:
            idx = int(sp)
            if idx <= 2 or idx >= len(diffs) - 2:
                continue
            b_lo = max(0, idx - half_win)
            b_hi = min(len(diffs), idx + half_win + 1)
            b_jump = float(np.max(diffs[b_lo:b_hi]))
            n_lo = max(0, idx - nb_win)
            n_hi = min(len(diffs), idx + nb_win)
            nb_left = diffs[n_lo : max(n_lo, idx - half_win)]
            nb_right = diffs[min(n_hi, idx + half_win + 1) : n_hi]
            nb_cat = np.concatenate([nb_left, nb_right]) if (nb_left.size or nb_right.size) else diffs[n_lo:n_hi]
            nb_p95 = float(np.percentile(nb_cat, 95)) if nb_cat.size else 0.0
            seam_jump_max = max(seam_jump_max, b_jump)
            if b_jump >= max(0.18, nb_p95 * 4.5):
                seam_pop = True

    # 4. Sustained narrowband non-harmonic tone & monitor feedback (flag-only, NEVER auto-notch!)
    sustained_narrowband = False
    monitor_feedback = False
    narrowband_freq_hz: float | None = None
    narrowband_duration_sec = 0.0

    win = max(512, int(round(sr * 0.04)))  # 40ms window (~25 Hz bin spacing)
    hop = max(256, win // 2)
    if arr.size >= win * 4 and sr > 0:
        n_fft = 1 << int(np.ceil(np.log2(max(win, 2048))))
        hann = np.hanning(win).astype(np.float64)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        hi_limit = min(12000.0, sr * 0.45)
        band_mask = (freqs >= 1200.0) & (freqs <= hi_limit)
        band_indices = np.where(band_mask)[0]

        f0_arr = np.asarray(f0_hz, dtype=np.float64).ravel() if f0_hz is not None else np.zeros(0, dtype=np.float64)
        n_stft = 1 + (len(arr) - win) // hop
        frame_peaks: list[tuple[float, float, bool]] = []  # (freq_hz, power_db, is_non_harmonic_sharp)

        for fi in range(n_stft):
            s0 = fi * hop
            seg = arr[s0 : s0 + win].astype(np.float64)
            if float(np.sqrt(np.mean(seg * seg) + 1e-12)) < 0.005:
                frame_peaks.append((0.0, -120.0, False))
                continue
            pwr = np.abs(np.fft.rfft(seg * hann, n=n_fft)) ** 2
            sub = pwr[band_indices]
            if sub.size < 8:
                frame_peaks.append((0.0, -120.0, False))
                continue
            rel_i = int(np.argmax(sub))
            pk_bin = int(band_indices[rel_i])
            pk_pwr = float(sub[rel_i])
            pk_freq = float(freqs[pk_bin])

            # Local neighborhood median (±300 Hz excluding ±3 bins around peak)
            local_lo = max(0, rel_i - 16)
            local_hi = min(len(sub), rel_i + 17)
            excl_lo = max(local_lo, rel_i - 3)
            excl_hi = min(local_hi, rel_i + 4)
            nb_bins = np.concatenate([sub[local_lo:excl_lo], sub[excl_hi:local_hi]])
            nb_med = float(np.median(nb_bins)) + 1e-12
            prominence = pk_pwr / nb_med

            # Check whether this peak is a natural harmonic of F0 (excludes high sustained notes & vibrato!)
            is_harmonic = False
            t_mid = (s0 + 0.5 * win) / float(sr)
            cur_f0 = 0.0
            if f0_arr.size > 0 and hop_sec > 0:
                f_idx = min(f0_arr.size - 1, max(0, int(round(t_mid / hop_sec))))
                cand_f0 = float(f0_arr[f_idx])
                if np.isfinite(cand_f0) and cand_f0 > 40.0:
                    cur_f0 = cand_f0
            if cur_f0 > 40.0:
                k_near = max(1, int(round(pk_freq / cur_f0)))
                if k_near <= 8:
                    harm_freq = k_near * cur_f0
                    tol_hz = min(cur_f0 * 0.25, max(35.0, harm_freq * 0.025))
                    if abs(pk_freq - harm_freq) <= tol_hz:
                        is_harmonic = True

            # Razor-sharp narrowband threshold (prominence >= 80x over local median; broadband sibilance is ~2-10x)
            is_sharp_non_harm = (prominence >= 80.0) and (not is_harmonic) and (pk_pwr >= float(np.sum(pwr)) * 0.015)
            frame_peaks.append((pk_freq, 10.0 * float(np.log10(pk_pwr + 1e-12)), is_sharp_non_harm))

        # Look for stationary non-harmonic narrowband run >= 0.35s (constant freq within ±25 Hz)
        min_run_frames = max(10, int(round(0.35 / (hop / float(sr)))))
        cur_run: list[tuple[float, float]] = []
        best_run: list[tuple[float, float]] = []
        for freq_v, pwr_db, ok_sharp in frame_peaks:
            if ok_sharp:
                if not cur_run or abs(freq_v - cur_run[-1][0]) <= 25.0:
                    cur_run.append((freq_v, pwr_db))
                    if len(cur_run) > len(best_run):
                        best_run = list(cur_run)
                else:
                    cur_run = [(freq_v, pwr_db)]
            else:
                cur_run = []

        if len(best_run) >= min_run_frames:
            cand_freq = float(np.median([x[0] for x in best_run]))
            head_db = float(np.median([x[1] for x in best_run[: max(3, len(best_run) // 4)]]))
            tail_db = float(np.median([x[1] for x in best_run[-max(3, len(best_run) // 4) :]]))
            is_feedback = (tail_db - head_db) >= 4.0

            is_new_or_unreferenced = True
            if ref_arr is not None and ref_arr.size >= win * 4 and not is_feedback:
                cand_med_db = float(np.median([x[1] for x in best_run]))
                pk_idx = int(np.argmin(np.abs(freqs - cand_freq)))
                lo_b = max(0, pk_idx - 2)
                hi_b = min(len(freqs), pk_idx + 3)
                ref_n_stft = 1 + (len(ref_arr) - win) // hop
                ref_dbs: list[float] = []
                for fi in range(min(n_stft, ref_n_stft)):
                    s0 = fi * hop
                    r_seg = ref_arr[s0 : s0 + win].astype(np.float64)
                    r_pwr = np.abs(np.fft.rfft(r_seg * hann, n=n_fft)) ** 2
                    ref_dbs.append(10.0 * float(np.log10(float(np.max(r_pwr[lo_b:hi_b])) + 1e-12)))
                if ref_dbs:
                    ref_med_db = float(np.median(ref_dbs))
                    if (cand_med_db - ref_med_db) < 4.5:
                        is_new_or_unreferenced = False

            if is_new_or_unreferenced:
                sustained_narrowband = True
                narrowband_freq_hz = round(cand_freq, 1)
                narrowband_duration_sec = round(len(best_run) * (hop / float(sr)), 3)
                if is_feedback:
                    monitor_feedback = True

    return {
        "source_clipped": source_clipped,
        "source_clipping_notice": source_clipping_notice,
        "model_new_spike": model_new_spike,
        "new_spike_count": len(new_spikes),
        "seam_pop": seam_pop,
        "seam_jump_max": round(seam_jump_max, 4),
        "sustained_narrowband": sustained_narrowband,
        "narrowband_freq_hz": narrowband_freq_hz,
        "narrowband_duration_sec": narrowband_duration_sec,
        "monitor_feedback": monitor_feedback,
        "auto_notch_applied": False,
    }


def measure_true_peak_dbtp(
    wav_path: Path | str,
    *,
    target_dbtp: float = -1.0,
    allow_ffmpeg: bool = True,
    allow_scipy: bool = True,
) -> dict[str, Any]:
    """Read back a written WAV and measure ITU-R BS.1770 true peak (dBTP).

    Rules (Q08):
      - Sample peak (dBFS) is reported separately and NEVER substituted as true peak (dBTP).
      - When no verified true-peak meter is available, marks status='未验证' with true_peak_dbtp=None.
    """
    import shutil
    import subprocess

    p = Path(str(wav_path))
    if not p.is_file():
        return {
            "verified": False,
            "status": "未验证",
            "tool": "none",
            "true_peak_dbtp": None,
            "sample_peak_dbfs": None,
            "target_dbtp": float(target_dbtp),
            "passed": None,
            "reason": "音频文件不存在",
        }

    wav, sr = sf.read(str(p), dtype="float32", always_2d=True)
    sample_peak_lin = float(np.max(np.abs(wav))) if wav.size else 0.0
    sample_peak_dbfs = round(20.0 * float(np.log10(sample_peak_lin + 1e-12)), 2)

    # 1. Preferred external meter: ffmpeg ebur128=peak=true
    if allow_ffmpeg:
        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            try:
                proc = subprocess.run(
                    [ffmpeg_exe, "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                m = re.search(r"True peak:.*?Peak:\s*([+-]?\d+(?:\.\d+)?)\s*dBFS", proc.stderr, re.S)
                if m:
                    tp_val = round(float(m.group(1)), 2)
                    return {
                        "verified": True,
                        "status": "已验证",
                        "tool": "ffmpeg_ebur128_true_peak",
                        "true_peak_dbtp": tp_val,
                        "sample_peak_dbfs": sample_peak_dbfs,
                        "target_dbtp": float(target_dbtp),
                        "passed": bool(tp_val <= float(target_dbtp) + 0.05),
                    }
            except Exception:
                pass

    # 2. Verified 4x ITU-R BS.1770-4 polyphase oversampling meter via SciPy
    if allow_scipy and wav.size > 0:
        try:
            from scipy import signal as sp_signal

            oversampled = sp_signal.resample_poly(wav.astype(np.float64), 4, 1, axis=0)
            tp_lin = float(np.max(np.abs(oversampled)))
            tp_val = round(20.0 * float(np.log10(tp_lin + 1e-12)), 2)
            return {
                "verified": True,
                "status": "已验证",
                "tool": "scipy_4x_itu1770_true_peak",
                "true_peak_dbtp": tp_val,
                "sample_peak_dbfs": sample_peak_dbfs,
                "target_dbtp": float(target_dbtp),
                "passed": bool(tp_val <= float(target_dbtp) + 0.05),
            }
        except Exception:
            pass

    # 3. No verified true-peak meter available -> explicitly mark '未验证', NEVER substitute dBFS!
    return {
        "verified": False,
        "status": "未验证",
        "tool": "none",
        "true_peak_dbtp": None,
        "sample_peak_dbfs": sample_peak_dbfs,
        "target_dbtp": float(target_dbtp),
        "passed": None,
        "reason": "未检测到可用真峰值测量器（已保留样本峰值仅供参考，不可替代真峰值）",
    }


