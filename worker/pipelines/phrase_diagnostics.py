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


from vca_candidate import compute_pitch_metrics
from worker.pipelines.rvc_core.f0_rmvpe import estimate_f0_secondary_offline


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def _notes_to_f0_contour(
    notes: list[dict[str, Any]],
    *,
    start_sec: float,
    end_sec: float,
    hop_sec: float = 0.01,
    transpose_semitones: float = 0.0,
) -> np.ndarray:
    dur = max(hop_sec, float(end_sec) - float(start_sec))
    n_frames = max(1, int(round(dur / hop_sec)))
    out = np.zeros(n_frames, dtype=np.float64)
    for n in notes:
        if n.get("type") == "rest":
            continue
        midi = float(n.get("midi") or 0.0)
        if midi <= 0.0:
            continue
        ns = float(n.get("start") or start_sec)
        ne = float(n.get("end") or ns)
        i0 = max(0, int(round((ns - start_sec) / hop_sec)))
        i1 = min(n_frames, max(i0 + 1, int(round((ne - start_sec) / hop_sec))))
        out[i0:i1] = _midi_to_hz(midi + float(transpose_semitones))
    return out


def select_pitch_reference(
    phrase: dict[str, Any],
    *,
    score_f0_ref: dict[str, Any] | None = None,
    dry_vocal_f0: np.ndarray | None = None,
    transpose_semitones: float = 0.0,
    hop_sec: float = 0.01,
) -> dict[str, Any]:
    """Select pitch reference by strict priority:
      1. Confirmed manual F0 (`phrase["confirmed_f0"]`)
      2. Confirmed score notes (`phrase["notes"]` when `pitch_confirmed` / confirmed score)
      3. Trusted dry-vocal F0 (`dry_vocal_f0` or `score_f0_ref`)
    """
    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or (p_start + 1.0))
    shift_scale = 2.0 ** (float(transpose_semitones) / 12.0) if abs(float(transpose_semitones)) > 1e-6 else 1.0

    # Priority 1: confirmed manual F0
    cf0 = phrase.get("confirmed_f0")
    if isinstance(cf0, dict) and cf0.get("hz"):
        c_hop = float(cf0.get("hop_sec") or hop_sec)
        c_off = float(cf0.get("start_offset_sec") or 0.0)
        arr = np.asarray(cf0["hz"], dtype=np.float64).ravel()
        if arr.size > 0:
            # Slice only if contour covers whole song; keep as-is if already phrase-length
            exp_len = max(1, int(round(max(c_hop, p_end - p_start) / c_hop)))
            if len(arr) > exp_len + 5 and p_start >= c_off:
                i0 = max(0, int(round((p_start - c_off) / c_hop)))
                i1 = min(len(arr), i0 + exp_len)
                arr = arr[i0:i1]
            arr = np.where(arr > 40.0, arr * shift_scale, 0.0)
            return {"source": "confirmed_f0", "hop_sec": c_hop, "hz": arr, "transpose_semitones": float(transpose_semitones)}

    # Priority 2: confirmed score notes
    notes = [n for n in (phrase.get("notes") or []) if n.get("type") != "rest" and float(n.get("midi") or 0) > 0]
    if notes and bool(phrase.get("pitch_confirmed") or phrase.get("score_confirmed")):
        arr = _notes_to_f0_contour(
            notes,
            start_sec=p_start,
            end_sec=p_end,
            hop_sec=hop_sec,
            transpose_semitones=transpose_semitones,
        )
        return {"source": "score_notes", "hop_sec": hop_sec, "hz": arr, "transpose_semitones": float(transpose_semitones)}

    # Priority 3: trusted dry-vocal F0 estimate
    if dry_vocal_f0 is not None and len(dry_vocal_f0) > 0:
        arr = np.asarray(dry_vocal_f0, dtype=np.float64).ravel()
        arr = np.where(arr > 40.0, arr * shift_scale, 0.0)
        return {"source": "dry_vocal_f0", "hop_sec": hop_sec, "hz": arr, "transpose_semitones": float(transpose_semitones)}

    if isinstance(score_f0_ref, dict) and score_f0_ref.get("hz"):
        s_hop = float(score_f0_ref.get("hop_sec") or hop_sec)
        s_off = float(score_f0_ref.get("start_offset_sec") or 0.0)
        full = np.asarray(score_f0_ref["hz"], dtype=np.float64).ravel()
        i0 = max(0, int(round((p_start - s_off) / s_hop)))
        i1 = min(len(full), max(i0 + 1, int(round((p_end - s_off) / s_hop))))
        arr = np.where(full[i0:i1] > 40.0, full[i0:i1] * shift_scale, 0.0)
        return {"source": "dry_vocal_f0", "hop_sec": s_hop, "hz": arr, "transpose_semitones": float(transpose_semitones)}

    # Final fallback: unconfirmed score notes if no F0 at all
    if notes:
        arr = _notes_to_f0_contour(
            notes,
            start_sec=p_start,
            end_sec=p_end,
            hop_sec=hop_sec,
            transpose_semitones=transpose_semitones,
        )
        return {"source": "score_notes", "hop_sec": hop_sec, "hz": arr, "transpose_semitones": float(transpose_semitones)}

    return {"source": "none", "hop_sec": hop_sec, "hz": np.zeros(0, dtype=np.float64), "transpose_semitones": float(transpose_semitones)}


def _intentional_octave_leap_times(phrase: dict[str, Any]) -> list[float]:
    """Return timestamps where score notes intentionally jump >= 10 semitones."""
    notes = [
        n
        for n in (phrase.get("notes") or [])
        if n.get("type") != "rest" and float(n.get("midi") or 0) > 0
    ]
    leaps: list[float] = []
    for i in range(len(notes) - 1):
        m1 = float(notes[i].get("midi") or 0)
        m2 = float(notes[i + 1].get("midi") or 0)
        if abs(m2 - m1) >= 10.0:
            leaps.append(float(notes[i + 1].get("start") or notes[i].get("end") or 0.0))
    return leaps


def _analyze_f0_phrase(
    f0_hz: np.ndarray,
    hop_sec: float,
    start_sec: float,
    end_sec: float,
    start_offset_sec: float = 0.0,
    phrase: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if f0_hz.size == 0 or hop_sec <= 0:
        return {
            "voiced_frames": 0,
            "octave_jumps": 0,
            "raw_octave_jumps": 0,
            "has_vibrato": False,
            "has_portamento": False,
            "has_breath": False,
            "has_intentional_octave_leap": False,
            "f0_reliable": False,
            "slice_hz": np.zeros(0, dtype=np.float64),
        }
    i0 = max(0, int(round((start_sec - start_offset_sec) / hop_sec)))
    i1 = min(len(f0_hz), max(i0 + 1, int(round((end_sec - start_offset_sec) / hop_sec))))
    sl = np.asarray(f0_hz[i0:i1], dtype=np.float64)
    v_mask = np.isfinite(sl) & (sl > 40.0)
    v_indices = np.where(v_mask)[0]
    voiced = sl[v_mask]
    if voiced.size < 4:
        return {
            "voiced_frames": int(voiced.size),
            "octave_jumps": 0,
            "raw_octave_jumps": 0,
            "has_vibrato": False,
            "has_portamento": False,
            "has_breath": False,
            "has_intentional_octave_leap": False,
            "f0_reliable": False,
            "slice_hz": sl,
        }

    midi = 69.0 + 12.0 * np.log2(voiced / 440.0)
    signed_diff = np.diff(midi)
    diffs = np.abs(signed_diff)

    # Detect natural internal breath pause (short unvoiced gap 40ms..350ms flanked by voiced singing)
    has_breath = False
    for k in range(len(v_indices) - 1):
        gap_frames = int(v_indices[k + 1] - v_indices[k] - 1)
        gap_sec = gap_frames * hop_sec
        if 0.04 <= gap_sec <= 0.35:
            has_breath = True
            break

    # Detect intentional octave leaps in score notes
    leap_times = _intentional_octave_leap_times(phrase or {})
    raw_octave_jumps = 0
    octave_jumps = 0
    has_intentional_leap = False
    for k, d in enumerate(diffs):
        if d >= 10.5:
            raw_octave_jumps += 1
            jump_t = start_sec + float(v_indices[k + 1]) * hop_sec
            if any(abs(jump_t - lt) <= 0.20 for lt in leap_times):
                has_intentional_leap = True
            else:
                octave_jumps += 1

    # Detect smooth portamento / glide: monotonic drift across >= 5 consecutive frames with
    # smooth per-frame step (<= 2.5 st) and total excursion >= 2.5 semitones
    has_portamento = False
    run_len = 0
    run_dir = 0
    run_span = 0.0
    for step in signed_diff:
        if 0.03 <= abs(float(step)) <= 2.5:
            s_dir = 1 if step > 0 else -1
            if s_dir == run_dir:
                run_len += 1
                run_span += abs(float(step))
            else:
                run_dir = s_dir
                run_len = 1
                run_span = abs(float(step))
            if run_len >= 5 and run_span >= 2.5:
                has_portamento = True
                break
        else:
            run_len = 0
            run_dir = 0
            run_span = 0.0

    # Detect natural vibrato: periodic sign changes in first difference with moderate amplitude (0.15..2.5 st)
    sign_changes = int(np.sum(np.diff(np.sign(signed_diff)) != 0))
    dur_voiced = max(0.05, voiced.size * hop_sec)
    osc_hz = (sign_changes / 2.0) / dur_voiced
    p90_step = float(np.percentile(diffs, 90)) if diffs.size else 0.0
    has_vibrato = (3.5 <= osc_hz <= 9.5) and (0.15 <= p90_step <= 2.5) and (octave_jumps == 0)

    return {
        "voiced_frames": int(voiced.size),
        "octave_jumps": int(octave_jumps),
        "raw_octave_jumps": int(raw_octave_jumps),
        "has_vibrato": bool(has_vibrato),
        "has_portamento": bool(has_portamento),
        "has_breath": bool(has_breath),
        "has_intentional_octave_leap": bool(has_intentional_leap),
        "f0_reliable": bool(voiced.size >= 8 and octave_jumps < 2),
        "slice_hz": sl,
    }


def _measure_harmony_bleed(
    src_seg: np.ndarray,
    harm_seg: np.ndarray,
    sr: int,
    f0_hz: np.ndarray,
    hop_sec: float,
    start_sec: float,
    end_sec: float,
    start_offset_sec: float = 0.0,
) -> dict[str, float | bool]:
    """Measure ACTUAL harmony bleed leaked inside `lead_dry` (`src_seg`) against `backing_harmonies` (`harm_seg`).

    Never flags a cleanly separated lead vocal solely because the independent backing track is loud.
    Combines two physical signals on frames where both lead and backing are active:
      1. `bleed_corr`: lag-tolerant (±8ms) normalized cross-correlation (catches coherent linear bleed).
      2. `spec_bleed_ratio`: fraction of `src_seg` vocal-band energy residing at backing-dominant spectral
         peaks outside `lead_dry`'s own F0 harmonic series (catches phase-distorted separator bleed).
    """
    n = min(len(src_seg), len(harm_seg))
    if n < max(512, int(sr * 0.05)):
        return {"bleed_detected": False, "bleed_corr": 0.0, "spec_bleed_ratio": 0.0}

    s = src_seg[:n].astype(np.float64)
    h = harm_seg[:n].astype(np.float64)
    win = max(256, int(round(sr * 0.04)))  # 40ms analysis window
    hop = max(128, win // 2)
    max_lag = max(1, int(round(sr * 0.008)))  # ±8ms lag tolerance
    if n < win:
        return {"bleed_detected": False, "bleed_corr": 0.0, "spec_bleed_ratio": 0.0}

    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    vocal_band = (freqs >= 120.0) & (freqs <= 3600.0)

    # Extract phrase F0 slice for harmonic masking of lead vocal
    phrase_f0 = np.zeros(0, dtype=np.float64)
    if f0_hz.size > 0 and hop_sec > 0:
        i0 = max(0, int(round((start_sec - start_offset_sec) / hop_sec)))
        i1 = min(len(f0_hz), max(i0 + 1, int(round((end_sec - start_offset_sec) / hop_sec))))
        phrase_f0 = f0_hz[i0:i1]

    corr_vals: list[float] = []
    spec_vals: list[float] = []
    n_fft_xcorr = 1 << int(np.ceil(np.log2(2 * win)))

    for pos in range(0, n - win + 1, hop):
        sf_win = s[pos : pos + win]
        hf_win = h[pos : pos + win]
        s_rms = float(np.sqrt(np.mean(sf_win * sf_win) + 1e-12))
        h_rms = float(np.sqrt(np.mean(hf_win * hf_win) + 1e-12))
        if s_rms < 0.015 or h_rms < 0.02:
            continue

        # 1. Lag-tolerant normalized cross-correlation via FFT
        sf_z = sf_win - np.mean(sf_win)
        hf_z = hf_win - np.mean(hf_win)
        denom = float(np.sqrt(np.sum(sf_z * sf_z) * np.sum(hf_z * hf_z)) + 1e-12)
        if denom > 1e-9:
            xc = np.fft.irfft(np.fft.rfft(sf_z, n=n_fft_xcorr) * np.conj(np.fft.rfft(hf_z, n=n_fft_xcorr)), n=n_fft_xcorr)
            pos_lags = xc[: max_lag + 1]
            neg_lags = xc[n_fft_xcorr - max_lag :]
            max_corr = float(max(np.max(np.abs(pos_lags)), np.max(np.abs(neg_lags))) / denom)
            corr_vals.append(min(1.0, max_corr))

        # 2. Non-lead backing-frequency spectral leakage
        p_l = np.abs(np.fft.rfft(sf_win * hann)) ** 2
        p_h = np.abs(np.fft.rfft(hf_win * hann)) ** 2
        total_l = float(np.sum(p_l[vocal_band]) + 1e-12)
        max_h = float(np.max(p_h[vocal_band])) if np.any(vocal_band) else 0.0
        if max_h <= 1e-9:
            continue

        # Estimate lead F0 at this frame (from F0 contour or strongest lead spectral peak)
        frame_t = (pos + 0.5 * win) / float(sr)
        lead_f0 = 0.0
        if phrase_f0.size > 0 and hop_sec > 0:
            fi = min(phrase_f0.size - 1, max(0, int(round(frame_t / hop_sec))))
            cand = float(phrase_f0[fi])
            if np.isfinite(cand) and 50.0 <= cand <= 1200.0:
                lead_f0 = cand
        if lead_f0 <= 0.0:
            f0_band = (freqs >= 80.0) & (freqs <= 1000.0)
            if np.any(f0_band):
                lead_f0 = float(freqs[f0_band][int(np.argmax(p_l[f0_band]))])

        # Mask out lead's own harmonic series (k * lead_f0, k=1..14)
        lead_harm_mask = np.zeros_like(vocal_band, dtype=bool)
        if lead_f0 >= 50.0:
            for k in range(1, 15):
                hk = k * lead_f0
                if hk > 3800.0:
                    break
                tol = max(28.0, hk * 0.065)
                lead_harm_mask |= np.abs(freqs - hk) <= tol

        backing_peaks = vocal_band & (~lead_harm_mask) & (p_h >= max_h * 0.10)
        if np.any(backing_peaks):
            # Only count bins where lead energy is genuinely substantial (not numerical floor)
            spec_ratio = float(np.sum(p_l[backing_peaks]) / total_l)
            spec_vals.append(spec_ratio)

    if not corr_vals and not spec_vals:
        return {"bleed_detected": False, "bleed_corr": 0.0, "spec_bleed_ratio": 0.0}

    bleed_corr = float(np.percentile(corr_vals, 75)) if corr_vals else 0.0
    spec_bleed = float(np.percentile(spec_vals, 75)) if spec_vals else 0.0
    bleed_detected = bool((bleed_corr >= 0.22) or (spec_bleed >= 0.14))
    return {
        "bleed_detected": bleed_detected,
        "bleed_corr": round(bleed_corr, 4),
        "spec_bleed_ratio": round(spec_bleed, 4),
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
        f0_stats = _analyze_f0_phrase(f0_hz, f0_hop, p_start, p_end, f0_offset, phrase=phrase)
        pitch_ref = select_pitch_reference(
            phrase,
            score_f0_ref=f0_ref if isinstance(f0_ref, dict) else None,
            transpose_semitones=float(score.get("transpose_vocal_semitones") or 0.0),
            hop_sec=f0_hop,
        )
        pitch_second_evidence = "not_needed"
        pitch_metrics: dict[str, Any] = {}

        # False-positive protection risk tracking (M3-01 + Q05 singing-style guards)
        fp_risks: list[str] = []
        if f0_stats["has_vibrato"]:
            fp_risks.append("vibrato")
        if f0_stats["has_portamento"]:
            fp_risks.append("portamento")
        if f0_stats["has_breath"]:
            fp_risks.append("breath")
        if f0_stats["has_intentional_octave_leap"]:
            fp_risks.append("intentional_octave_leap")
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
        bleed_info: dict[str, float | bool] = {"bleed_detected": False, "bleed_corr": 0.0, "spec_bleed_ratio": 0.0}
        if harm_wav is not None and harm_rms >= 0.025 and src_rms >= 0.01:
            aligned_harm = harm_seg
            if harm_sr != src_sr and len(harm_seg) > 0 and len(src_seg) > 0:
                x_old = np.linspace(0.0, 1.0, len(harm_seg), endpoint=False)
                x_new = np.linspace(0.0, 1.0, len(src_seg), endpoint=False)
                aligned_harm = np.interp(x_new, x_old, harm_seg).astype(np.float32)
            bleed_info = _measure_harmony_bleed(
                src_seg,
                aligned_harm,
                src_sr,
                f0_hz,
                f0_hop,
                p_start,
                p_end,
                f0_offset,
            )

        # 1. Harmony bleed / overlapping backing vocals (strictly verified inside lead_dry!)
        if harm_wav is not None and bool(bleed_info["bleed_detected"]):
            issue_type = "harmony_bleed"
            severity = "high"
            priority = 90
            flagged = True
            bleed_desc = f"相关性 {float(bleed_info['bleed_corr']):.2f} / 异频泄漏 {float(bleed_info['spec_bleed_ratio']):.0%}"
            if f0_stats["f0_reliable"] and n_chars > 0:
                suggested_action = "resing_f0"
                reason = f"检测到主唱轨内存在和声串音残留（{bleed_desc}），建议按原旋律 F0 局部重唱"
            elif notes:
                suggested_action = "resing_midi"
                reason = f"检测到主唱轨存在和声串音污染音高（{bleed_desc}），建议试听 MIDI 重唱"
            else:
                suggested_action = "keep_direct"
                reason = f"检测到主唱轨存在叠唱/和声串音（{bleed_desc}），建议人工试听确认，不自动删除"

        # 2. Octave jump / unstable F0 (guarded against vibrato, portamento, intentional leaps & fast rap;
        #    verified by independent offline secondary estimator ONLY on suspected error!)
        elif (
            f0_stats["octave_jumps"] >= 2
            and "vibrato" not in fp_risks
            and "portamento" not in fp_risks
        ):
            issue_type = "octave_jump"
            severity = "high"
            priority = 85
            flagged = True

            # Q05: invoke offline secondary pitch estimator ONLY when suspected error exists
            probe_wav = src_seg if len(src_seg) > 0 else dir_seg
            probe_sr = src_sr if len(src_seg) > 0 else dir_sr
            sec_f0 = (
                estimate_f0_secondary_offline(probe_wav, probe_sr, hop_sec=f0_hop)
                if len(probe_wav) > 0
                else np.zeros(0, dtype=np.float32)
            )
            sec_voiced = int(np.sum(np.isfinite(sec_f0) & (sec_f0 > 40.0)))
            if sec_voiced < 5:
                pitch_second_evidence = "missing"
            else:
                pitch_metrics = compute_pitch_metrics(f0_stats["slice_hz"], sec_f0, hop_sec=f0_hop)
                # Confirm if primary F0 has octave discrepancy vs secondary estimator OR secondary itself jumps
                sec_stats = _analyze_f0_phrase(sec_f0, f0_hop, 0.0, dur, 0.0, phrase=phrase)
                if int(pitch_metrics["octave_jump_count"]) >= 1 or int(sec_stats["octave_jumps"]) >= 2:
                    pitch_second_evidence = "confirmed"
                else:
                    pitch_second_evidence = "disagreed"

            if pitch_second_evidence != "confirmed":
                severity = "low"
                suggested_action = "keep_direct"
                reason = (
                    f"初筛疑似 {f0_stats['octave_jumps']} 处跳八度，但独立离线音高复核证据"
                    f"（{pitch_second_evidence}），仅作提示，保留直出 A 供人工复核"
                )
            elif "fast_rap" in fp_risks:
                suggested_action = "keep_direct"
                reason = f"检测到 {f0_stats['octave_jumps']} 处跳八度（快语速/说唱易误判），保留直出 A 供人工复核"
            elif notes:
                suggested_action = "resing_midi"
                reason = f"检测到 {f0_stats['octave_jumps']} 处跳八度/音高断裂（离线双证据确认），建议用乐谱 MIDI 局部重唱"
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

        # Q04: if suggested_action requires Mandarin SVS but lyrics are unconfirmed / missing / unsupported,
        # proactively degrade to keep_direct or rvc_retry (never claim "确定漏词" from spectral anomalies).
        from vca_candidate import RESING, evaluate_lyrics

        lyric_eval: dict[str, Any] | None = None
        if suggested_action in RESING:
            next_start = float(phrases[idx + 1]["start"]) if (idx + 1 < len(phrases) and phrases[idx + 1].get("start") is not None) else None
            lyric_eval = evaluate_lyrics(phrase, next_phrase_start=next_start)
            if not lyric_eval["ok"]:
                fallback_act = str(lyric_eval.get("recommended_fallback") or "keep_direct")
                if fallback_act == "rvc_retry" and dir_wav is None:
                    fallback_act = "keep_direct"
                suggested_action = fallback_act
                reason = f"{reason}；{lyric_eval['message']}"

        if not pitch_metrics and len(f0_stats["slice_hz"]) > 0 and len(pitch_ref["hz"]) > 0:
            pitch_metrics = compute_pitch_metrics(f0_stats["slice_hz"], pitch_ref["hz"], hop_sec=f0_hop)

        metrics: dict[str, Any] = {
            "src_rms": round(src_rms, 4),
            "direct_rms": round(dir_rms, 4),
            "src_hf_ratio": round(src_hf, 4),
            "direct_hf_ratio": round(dir_hf, 4),
            "harmony_ratio": round(harmony_ratio, 4),
            "bleed_corr": float(bleed_info["bleed_corr"]),
            "spec_bleed_ratio": float(bleed_info["spec_bleed_ratio"]),
            "octave_jumps": f0_stats["octave_jumps"],
            "chars_per_sec": round(chars_per_sec, 2),
            "pitch_reference_source": pitch_ref["source"],
            "pitch_second_evidence": pitch_second_evidence,
            "cent_error_median": pitch_metrics.get("cent_error_median"),
            "cent_error_p90": pitch_metrics.get("cent_error_p90"),
            "voiced_miss_rate": pitch_metrics.get("voiced_miss_rate"),
            "octave_jump_rate": pitch_metrics.get("octave_jump_rate", 0.0),
        }
        if lyric_eval is not None and not lyric_eval["ok"]:
            metrics["lyric_gate_code"] = str(lyric_eval.get("code") or "")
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
                "lyrics_source": str(phrase.get("lyrics_source") or ""),
                "lyrics_language": str(phrase.get("lyrics_language") or ""),
                "lyrics_confirmed": phrase.get("lyrics_confirmed"),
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
