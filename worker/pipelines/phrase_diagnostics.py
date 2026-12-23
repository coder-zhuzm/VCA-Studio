"""M3-01 Explainable Phrase-Level Diagnostics for VCA-Studio V3.

Compares original/separated lead vocal against direct RVC output (A) per phrase to locate:
  - Harmony bleed / backing overlap (`harmony_bleed`)
  - Octave jumps / unstable F0 (`octave_jump`)
  - Post-RVC articulation/consonant degradation (`rvc_mumble`)
  - Source muffling with reliable melody (`source_mumble`)
  - Inter-phrase margin noise / reverb tail (`inter_phrase_noise`)

Safety invariants (per Notion 03 & M3-01):
  - Clean, stable phrases are NEVER flagged for unnecessary resinging.
  - Single ASR text mismatch NEVER deletes lyrics.
  - Vibrato, soft onsets (弱起), and fast rap (快 RAP) are tracked as false-positive risk factors.
  - Similarity scores are NEVER emitted unless an explicit reference singer sample is supplied.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _load_mono(path_str: str) -> tuple[np.ndarray | None, int]:
    if not path_str:
        return None, 48000
    p = Path(path_str)
    if not p.is_file():
        return None, 48000
    wav, sr = sf.read(str(p), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    return wav.astype(np.float32), int(sr)


def _slice_wav(wav: np.ndarray | None, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    if wav is None or len(wav) == 0:
        return np.zeros(0, dtype=np.float32)
    s0 = max(0, int(round(start_sec * sr)))
    s1 = min(len(wav), max(s0, int(round(end_sec * sr))))
    return wav[s0:s1]


def _band_energy_ratio(seg: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    if len(seg) < 256:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    total = float(np.sum(spec) + 1e-12)
    band = float(np.sum(spec[(freqs >= lo_hz) & (freqs <= hi_hz)]))
    return band / total


def _rms(seg: np.ndarray) -> float:
    if len(seg) == 0:
        return 0.0
    return float(np.sqrt(np.mean(seg * seg) + 1e-12))


def _voiced_activity_ratio(seg: np.ndarray, sr: int) -> float:
    if len(seg) < max(64, int(sr * 0.04)):
        return 0.0
    win = max(1, int(sr * 0.02))
    env = np.sqrt(np.convolve(seg * seg, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-12)
    peak = float(np.max(env))
    if peak < 1e-4:
        return 0.0
    return float(np.mean(env > max(0.008, peak * 0.12)))


def _analyze_f0_phrase(
    f0_hz: np.ndarray,
    hop_sec: float,
    start_sec: float,
    end_sec: float,
    start_offset_sec: float = 0.0,
) -> dict[str, Any]:
    if f0_hz.size == 0 or hop_sec <= 0:
        return {"voiced_frames": 0, "octave_jumps": 0, "has_vibrato": False, "f0_reliable": False}
    i0 = max(0, int(round((start_sec - start_offset_sec) / hop_sec)))
    i1 = min(len(f0_hz), max(i0 + 1, int(round((end_sec - start_offset_sec) / hop_sec))))
    sl = f0_hz[i0:i1]
    voiced = sl[np.isfinite(sl) & (sl > 40.0)]
    if voiced.size < 4:
        return {"voiced_frames": int(voiced.size), "octave_jumps": 0, "has_vibrato": False, "f0_reliable": False}

    midi = 69.0 + 12.0 * np.log2(voiced / 440.0)
    diffs = np.abs(np.diff(midi))

    # Count sharp octave-scale discontinuities (>= 10.5 semitones between adjacent voiced frames)
    octave_jumps = int(np.sum(diffs >= 10.5))

    # Detect natural vibrato: periodic sign changes in first difference with moderate amplitude (0.25..2.5 st)
    signed_diff = np.diff(midi)
    sign_changes = int(np.sum(np.diff(np.sign(signed_diff)) != 0))
    dur_voiced = max(0.05, voiced.size * hop_sec)
    osc_hz = (sign_changes / 2.0) / dur_voiced
    p90_step = float(np.percentile(diffs, 90)) if diffs.size else 0.0
    has_vibrato = (3.5 <= osc_hz <= 9.5) and (0.15 <= p90_step <= 2.5) and (octave_jumps == 0)

    return {
        "voiced_frames": int(voiced.size),
        "octave_jumps": octave_jumps,
        "has_vibrato": bool(has_vibrato),
        "f0_reliable": bool(voiced.size >= 8 and octave_jumps < 2),
    }


def diagnose_cover_phrases(
    *,
    score: dict[str, Any],
    source_vocal_path: str,
    direct_vocal_path: str = "",
    raw_lead_path: str = "",
    backing_harmonies_path: str = "",
    reference_singer_sample_path: str = "",
) -> list[dict[str, Any]]:
    """Evaluate every phrase in `score` and return prioritized, explainable diagnostics."""
    phrases = score.get("phrases") or []
    if not phrases:
        return []

    src_wav, src_sr = _load_mono(source_vocal_path)
    dir_wav, dir_sr = _load_mono(direct_vocal_path)
    harm_wav, harm_sr = _load_mono(backing_harmonies_path)
    raw_wav, raw_sr = _load_mono(raw_lead_path)

    f0_ref = score.get("f0_reference") or {}
    f0_hz = np.asarray(f0_ref.get("hz") or [], dtype=np.float64)
    f0_hop = float(f0_ref.get("hop_sec") or 0.01)
    f0_offset = float(f0_ref.get("start_offset_sec") or 0.0)

    has_singer_ref = bool(reference_singer_sample_path and Path(reference_singer_sample_path).is_file())
    results: list[dict[str, Any]] = []

    for idx, phrase in enumerate(phrases):
        pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
        p_start = float(phrase.get("start") or 0.0)
        p_end = float(phrase.get("end") or (p_start + 1.0))
        dur = max(0.05, p_end - p_start)
        lyrics = str(phrase.get("new_lyrics") or phrase.get("orig_lyrics") or "").strip()
        notes = [n for n in (phrase.get("notes") or []) if n.get("type") != "rest"]
        n_chars = sum(1 for n in notes if n.get("type") != "slur" and str(n.get("char") or "").strip() not in ("", "-"))

        src_seg = _slice_wav(src_wav, src_sr, p_start, p_end)
        dir_seg = _slice_wav(dir_wav, dir_sr, p_start, p_end)
        harm_seg = _slice_wav(harm_wav, harm_sr, p_start, p_end)
        raw_seg = _slice_wav(raw_wav, raw_sr, p_start, p_end)

        src_rms = _rms(src_seg)
        dir_rms = _rms(dir_seg)
        harm_rms = _rms(harm_seg)
        src_hf = _band_energy_ratio(src_seg, src_sr, 2500.0, 8000.0)
        dir_hf = _band_energy_ratio(dir_seg, dir_sr, 2500.0, 8000.0)
        src_va = _voiced_activity_ratio(src_seg, src_sr)
        dir_va = _voiced_activity_ratio(dir_seg, dir_sr)
        f0_stats = _analyze_f0_phrase(f0_hz, f0_hop, p_start, p_end, f0_offset)

        # False-positive protection risk tracking (M3-01 requirement)
        fp_risks: list[str] = []
        if f0_stats["has_vibrato"]:
            fp_risks.append("vibrato")
        chars_per_sec = n_chars / dur
        if chars_per_sec >= 6.5:
            fp_risks.append("fast_rap")
        if len(src_seg) > int(src_sr * 0.25):
            head_rms = _rms(src_seg[: int(src_sr * 0.12)])
            if 0.005 < head_rms < src_rms * 0.35:
                fp_risks.append("soft_onset")

        issue_type = "clean"
        reason = "发音与音高稳定，无需修复"
        severity = "low"
        suggested_action = "keep_direct"
        flagged = False
        priority = 0

        harmony_ratio = (harm_rms / (src_rms + 1e-6)) if (harm_wav is not None and src_rms > 0.01) else 0.0

        # 1. Harmony bleed / overlapping backing vocals
        if harm_wav is not None and harmony_ratio >= 0.42 and harm_rms >= 0.025:
            issue_type = "harmony_bleed"
            severity = "high"
            priority = 90
            flagged = True
            if f0_stats["f0_reliable"] and n_chars > 0:
                suggested_action = "resing_f0"
                reason = f"检测到和声残留（和声能量比 {harmony_ratio:.0%}），建议按原旋律 F0 局部重唱"
            elif notes:
                suggested_action = "resing_midi"
                reason = f"检测到和声叠加污染音高轨（能量比 {harmony_ratio:.0%}），建议试听 MIDI 重唱"
            else:
                suggested_action = "keep_direct"
                reason = f"检测到叠唱/和声残留（能量比 {harmony_ratio:.0%}），建议人工试听确认，不自动删除"

        # 2. Octave jump / unstable F0 (strictly guarded against natural vibrato & fast rap)
        elif f0_stats["octave_jumps"] >= 2 and "vibrato" not in fp_risks:
            issue_type = "octave_jump"
            severity = "high"
            priority = 85
            flagged = True
            if "fast_rap" in fp_risks:
                suggested_action = "keep_direct"
                reason = f"检测到 {f0_stats['octave_jumps']} 处跳八度（快语速/说唱易误判），保留直出 A 供人工复核"
            elif notes:
                suggested_action = "resing_midi"
                reason = f"检测到 {f0_stats['octave_jumps']} 处跳八度/音高断裂，建议用乐谱 MIDI 局部重唱"
            else:
                suggested_action = "keep_direct"
                reason = f"检测到 {f0_stats['octave_jumps']} 处跳八度，缺少可靠乐谱，暂保留直接版"

        # 3. Post-RVC consonant/articulation drop (source clear, direct A degraded -> retry RVC first!)
        elif (
            dir_wav is not None
            and src_rms >= 0.025
            and (
                (src_hf >= 0.08 and dir_hf < src_hf * 0.40)
                or (src_va >= 0.35 and dir_va < src_va * 0.55)
                or (dir_rms < src_rms * 0.35)
            )
        ):
            issue_type = "rvc_mumble"
            severity = "medium"
            priority = 75
            flagged = True
            suggested_action = "rvc_retry"
            reason = (
                f"原声清晰但换声后出现吞字/能量衰减（高频比 {src_hf:.2f}→{dir_hf:.2f}，有效发声 {src_va:.0%}→{dir_va:.0%}），"
                "建议优先调整清辅音保护与索引比例仅重跑该句 RVC"
            )

        # 4. Source muffling with reliable melody & valid lyrics
        elif (
            src_wav is not None
            and src_rms >= 0.02
            and src_hf < 0.012
            and src_va >= 0.30
            and n_chars >= 2
            and f0_stats["f0_reliable"]
            and "fast_rap" not in fp_risks
        ):
            # Only flag true muffled vocals (not clean pure sine tones with zero broadband energy check)
            mid_ratio = _band_energy_ratio(src_seg, src_sr, 180.0, 1200.0)
            mud_ratio = _band_energy_ratio(src_seg, src_sr, 80.0, 260.0)
            if mud_ratio > 0.35 and mid_ratio < 0.55:
                issue_type = "source_mumble"
                severity = "medium"
                priority = 65
                flagged = True
                suggested_action = "resing_f0"
                reason = "原干声低频偏闷且辅音清晰度偏低，旋律可信，建议按原 F0 局部重唱"

        # 5. Inter-phrase residual noise / reverb tail (guarded against soft_onset)
        if not flagged and raw_wav is not None and src_wav is not None and "soft_onset" not in fp_risks:
            raw_rms = _rms(raw_seg)
            if raw_rms > src_rms * 1.45 and (raw_rms - src_rms) > 0.03:
                issue_type = "inter_phrase_noise"
                severity = "low"
                priority = 40
                flagged = True
                suggested_action = "clean_local"
                reason = "句缘存在较明显残响/底噪，建议尝试温和局部衰减（保留气口与淡入淡出）"

        metrics: dict[str, Any] = {
            "src_rms": round(src_rms, 4),
            "direct_rms": round(dir_rms, 4),
            "src_hf_ratio": round(src_hf, 4),
            "direct_hf_ratio": round(dir_hf, 4),
            "harmony_ratio": round(harmony_ratio, 4),
            "octave_jumps": f0_stats["octave_jumps"],
            "chars_per_sec": round(chars_per_sec, 2),
        }
        # Only emit similarity metric when an explicit reference singer recording is provided
        if has_singer_ref:
            metrics["reference_sample_provided"] = True

        results.append(
            {
                "phrase_id": pid,
                "index": idx,
                "start": round(p_start, 3),
                "end": round(p_end, 3),
                "lyrics": lyrics,
                "issue_type": issue_type,
                "reason": reason,
                "severity": severity,
                "priority": priority,
                "suggested_action": suggested_action,
                "flagged": flagged,
                "false_positive_risks": fp_risks,
                "candidate_ready": False,
                "metrics": metrics,
            }
        )

    # Sort flagged highest priority first while preserving original order for clean items
    results.sort(key=lambda d: (-int(d["priority"]), float(d["start"])))
    return results


def run_v3_diagnose_pipeline(
    payload: dict[str, Any],
    progress_cb: Any = None,
) -> dict[str, Any]:
    if progress_cb:
        progress_cb("phrase_check", 20.0, "正在对比原声与直出 A，逐句定位问题乐句...", "info")
    diagnostics = diagnose_cover_phrases(
        score=payload.get("score") or {},
        source_vocal_path=str(payload.get("source_vocal_path") or ""),
        direct_vocal_path=str(payload.get("direct_vocal_path") or ""),
        raw_lead_path=str(payload.get("raw_lead_path") or ""),
        backing_harmonies_path=str(payload.get("backing_harmonies_path") or ""),
        reference_singer_sample_path=str(payload.get("reference_singer_sample_path") or ""),
    )
    flagged_cnt = sum(1 for d in diagnostics if d.get("flagged"))
    if progress_cb:
        progress_cb(
            "phrase_check",
            100.0,
            f"逐句检查完成：共 {len(diagnostics)} 句，其中 {flagged_cnt} 句建议精修试听",
            "info",
        )
    return {
        "diagnostics": diagnostics,
        "total_phrases": len(diagnostics),
        "flagged_count": flagged_cnt,
    }
