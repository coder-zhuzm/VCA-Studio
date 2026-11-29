"""Dry-vocal dataset QC, wet-vocal rescue, 80/20 singing/speech ratio & range profiling (Section 4.2).

Enforces Red Line #7: speech slices are capped at <= 20% of total training duration
(T_speech <= 0.25 * T_song) ranked by SNR descending unless `unlock_speech_cap=True`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

from worker.protocol import write_json_atomic
from worker.pipelines.rvc_core.f0_rmvpe import compute_vocal_range_profile, extract_f0_rmvpe_batch
from worker.pipelines.separate import run_karaoke_and_dereverb

ProgressCallback = Callable[[str, float, str, str], None]

VALID_TAGS = {"song_low", "song_mid", "song_high", "speech"}
TARGET_SR = 48000
TARGET_LUFS = -18.0
MIN_SLICE_SEC = 3.5
MAX_SLICE_SEC = 10.0
BREATH_PAD_SEC = 0.080  # 80ms breathing buffer on both ends


@dataclass
class SliceCandidate:
    tag: str
    source_name: str
    audio: np.ndarray
    duration_sec: float
    snr_db: float


def _load_mono_48k(path: Path) -> tuple[np.ndarray, float]:
    """Load audio, return (mono_48k_float32, stereo_side_ratio)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    side_ratio = 0.0
    if data.shape[1] >= 2:
        mid = 0.5 * (data[:, 0] + data[:, 1])
        side = 0.5 * (data[:, 0] - data[:, 1])
        mid_e = float(np.mean(mid ** 2) + 1e-12)
        side_e = float(np.mean(side ** 2))
        side_ratio = float(np.sqrt(side_e / mid_e))
        mono = mid.astype(np.float32)
    else:
        mono = data[:, 0].astype(np.float32)

    if sr != TARGET_SR:
        gcd = int(np.gcd(sr, TARGET_SR))
        mono = signal.resample_poly(mono, TARGET_SR // gcd, sr // gcd).astype(np.float32)
    return mono, side_ratio


def detect_wet_or_bleed(mono: np.ndarray, sr: int, stereo_side_ratio: float) -> dict[str, Any]:
    """Estimate reverb tail energy and stereo accompaniment bleed.

    Returns dict with `needs_rescue: bool` and diagnostic metrics.
    """
    # 1. Stereo side energy > 0.35 strongly indicates stereo reverb or accompaniment bleed
    # 2. Envelope decay ratio in silence troughs indicates room reverb
    hop = int(sr * 0.02)
    n_frames = max(1, len(mono) // hop)
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    p90 = float(np.percentile(rms, 90))
    p15 = float(np.percentile(rms, 15))
    floor_ratio = float(p15 / max(p90, 1e-6))

    # High floor_ratio (> 0.14) or wide stereo side (> 0.35) suggests wet vocal / bleed
    needs_rescue = (stereo_side_ratio > 0.35) or (floor_ratio > 0.14)
    return {
        "stereo_side_ratio": round(stereo_side_ratio, 4),
        "noise_reverb_floor_ratio": round(floor_ratio, 4),
        "needs_rescue": bool(needs_rescue),
    }


def normalize_lufs(audio: np.ndarray, sr: int = TARGET_SR, target_lufs: float = TARGET_LUFS) -> np.ndarray:
    """Normalize mono float32 audio to target LUFS (-18 LUFS default) with peak guard."""
    meter = pyln.Meter(sr)
    if len(audio) > int(sr * 0.45):
        loudness = float(meter.integrated_loudness(audio.astype(np.float64)))
    else:
        rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
        loudness = 20.0 * float(np.log10(rms + 1e-12))

    if np.isfinite(loudness) and loudness > -70.0:
        gain_db = float(np.clip(target_lufs - loudness, -24.0, 24.0))
        out = audio * float(10.0 ** (gain_db / 20.0))
    else:
        out = audio.copy()

    peak = float(np.max(np.abs(out)) + 1e-12)
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out.astype(np.float32)


def estimate_snr_db(audio: np.ndarray, sr: int = TARGET_SR) -> float:
    """Estimate segment SNR (dB) from 20ms frame RMS percentiles (p90 vs p10)."""
    hop = max(1, int(sr * 0.02))
    n_frames = max(1, len(audio) // hop)
    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    sig_rms = float(np.percentile(rms, 90))
    noise_rms = max(float(np.percentile(rms, 10)), 1e-6)
    return round(20.0 * float(np.log10(sig_rms / noise_rms)), 2)


def _detect_speech_regions(audio: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """Detect active vocal regions using Silero-VAD when installed, else energy-valley VAD."""
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        model = load_silero_vad()
        gcd = int(np.gcd(sr, 16000))
        wav_16k = signal.resample_poly(audio, 16000 // gcd, sr // gcd).astype(np.float32)
        stamps = get_speech_timestamps(torch.from_numpy(wav_16k), model, sampling_rate=16000)
        scale = sr / 16000.0
        regions = [(int(s["start"] * scale), int(s["end"] * scale)) for s in stamps]
        if regions:
            return regions
    except Exception:
        pass

    # Deterministic short-time energy VAD fallback
    hop = int(sr * 0.02)
    n_frames = max(1, len(audio) // hop)
    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    thresh = max(0.008, float(np.percentile(rms, 85)) * 0.08)
    active = rms >= thresh

    regions: list[tuple[int, int]] = []
    in_seg = False
    start_f = 0
    min_gap_frames = int(0.25 / 0.02)
    gap = 0
    for idx, flag in enumerate(active):
        if flag:
            if not in_seg:
                in_seg = True
                start_f = idx
            gap = 0
        elif in_seg:
            gap += 1
            if gap >= min_gap_frames:
                end_f = idx - gap + 1
                regions.append((start_f * hop, min(len(audio), end_f * hop)))
                in_seg = False
                gap = 0
    if in_seg:
        regions.append((start_f * hop, len(audio)))
    return regions


def slice_audio_with_breath_guard(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    *,
    min_sec: float = MIN_SLICE_SEC,
    max_sec: float = MAX_SLICE_SEC,
    breath_pad_sec: float = BREATH_PAD_SEC,
) -> list[np.ndarray]:
    """Slice audio into [min_sec, max_sec] chunks preserving 80ms breath buffers at boundaries."""
    total_len = len(audio)
    if total_len < int(min_sec * sr):
        return []

    pad = int(round(breath_pad_sec * sr))
    min_len = int(round(min_sec * sr))
    max_len = int(round(max_sec * sr))

    regions = _detect_speech_regions(audio, sr)
    if not regions:
        regions = [(0, total_len)]

    # Merge adjacent regions until each chunk is within [min_sec, max_sec]
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = regions[0]
    for s, e in regions[1:]:
        if (e - cur_s) <= max_len:
            cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    # Split any region > max_len at lowest short-time energy valley near target window
    hop = int(sr * 0.02)
    slices: list[np.ndarray] = []
    for seg_s, seg_e in merged:
        pos = seg_s
        while seg_e - pos > max_len:
            search_lo = pos + min_len
            search_hi = min(seg_e, pos + max_len)
            sub = audio[search_lo:search_hi]
            if len(sub) >= hop * 2:
                nf = len(sub) // hop
                e_vals = np.mean(sub[: nf * hop].reshape(nf, hop) ** 2, axis=1)
                valley_idx = int(np.argmin(e_vals))
                cut = search_lo + valley_idx * hop + hop // 2
            else:
                cut = search_hi
            s_idx = max(0, pos - pad)
            e_idx = min(total_len, cut + pad)
            if e_idx - s_idx >= min_len:
                slices.append(audio[s_idx:e_idx].copy())
            pos = cut

        rem_s = max(0, pos - pad)
        rem_e = min(total_len, seg_e + pad)
        if rem_e - rem_s >= min_len:
            slices.append(audio[rem_s:rem_e].copy())

    return slices


def apply_80_20_golden_ratio(
    singing_slices: list[SliceCandidate],
    speech_slices: list[SliceCandidate],
    *,
    unlock_speech_cap: bool = False,
) -> tuple[list[SliceCandidate], list[SliceCandidate], dict[str, float]]:
    """Cap speech duration to <= 20% of total (T_speech <= 0.25 * T_song) ranked by SNR desc."""
    t_song = sum(s.duration_sec for s in singing_slices)
    t_speech_raw = sum(s.duration_sec for s in speech_slices)

    if unlock_speech_cap or t_song <= 0.0 or t_speech_raw <= 0.25 * t_song:
        kept_speech = list(speech_slices)
    else:
        max_speech_sec = 0.25 * t_song
        ranked = sorted(speech_slices, key=lambda x: x.snr_db, reverse=True)
        kept_speech = []
        acc = 0.0
        for item in ranked:
            if acc + item.duration_sec <= max_speech_sec + 1e-6:
                kept_speech.append(item)
                acc += item.duration_sec

    t_speech_kept = sum(s.duration_sec for s in kept_speech)
    total = t_song + t_speech_kept
    ratio = (t_speech_kept / total) if total > 0 else 0.0
    stats = {
        "total_song_sec": round(t_song, 2),
        "raw_speech_sec": round(t_speech_raw, 2),
        "total_speech_sec": round(t_speech_kept, 2),
        "speech_ratio": round(ratio, 4),
        "speech_capped": (len(kept_speech) < len(speech_slices)),
    }
    return singing_slices, kept_speech, stats


def run_dataset_qc_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
    separator_factory: Any = None,
) -> dict[str, Any]:
    """Run complete dataset QC, wet-vocal rescue, 80/20 balancing, and vocal range profiling."""
    files = list(payload.get("files") or [])
    if not files:
        raise ValueError("干声文件列表为空。")

    output_dir = Path(
        str(payload.get("output_dir") or (Path(payload.get("work_dir", ".")) / "cleaned"))
    ).expanduser().resolve()
    slices_dir = output_dir / "slices"
    rescue_dir = output_dir / "rescued"
    slices_dir.mkdir(parents=True, exist_ok=True)

    unlock_speech_cap = bool(payload.get("unlock_speech_cap", False))
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = str(payload.get("device") or "auto")

    singing_candidates: list[SliceCandidate] = []
    speech_candidates: list[SliceCandidate] = []
    file_reports: list[dict[str, Any]] = []

    for idx, entry in enumerate(files):
        tag = str(entry.get("tag") or "song_mid")
        if tag not in VALID_TAGS:
            raise ValueError(f"不支持的干声分类标签: {tag}（合法值: {sorted(VALID_TAGS)}）")
        src_path = Path(str(entry["path"])).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"干声文件不存在: {src_path}")

        if progress_cb:
            pct = 10.0 + 50.0 * (idx / max(1, len(files)))
            progress_cb("qc_analyze", pct, f"体检与切片 [{tag}] {src_path.name}...", "info")

        mono, side_ratio = _load_mono_48k(src_path)
        wet_info = detect_wet_or_bleed(mono, TARGET_SR, side_ratio)
        rescued = False
        rescue_warning = ""

        if wet_info["needs_rescue"] and not bool(payload.get("skip_auto_rescue", False)):
            try:
                res = run_karaoke_and_dereverb(
                    src_path,
                    rescue_dir / f"{idx:03d}_{src_path.stem}",
                    models_cache_dir=models_cache_dir,
                    separator_factory=separator_factory,
                )
                mono, _ = _load_mono_48k(Path(res["lead_dry"]))
                rescued = True
            except Exception as exc:
                rescue_warning = f"检测到混响/串音但自动洗干未执行（{exc}），已保留原始干声继续切片"

        mono_norm = normalize_lufs(mono, TARGET_SR, TARGET_LUFS)
        chunks = slice_audio_with_breath_guard(mono_norm, TARGET_SR)

        for chunk in chunks:
            cand = SliceCandidate(
                tag=tag,
                source_name=src_path.stem,
                audio=chunk,
                duration_sec=len(chunk) / TARGET_SR,
                snr_db=estimate_snr_db(chunk, TARGET_SR),
            )
            if tag == "speech":
                speech_candidates.append(cand)
            else:
                singing_candidates.append(cand)

        file_reports.append(
            {
                "filename": src_path.name,
                "tag": tag,
                "wet_check": wet_info,
                "rescued": rescued,
                "rescue_warning": rescue_warning,
                "slices_generated": len(chunks),
            }
        )

    if progress_cb:
        progress_cb("qc_balance", 70.0, "执行 80/20 歌唱/朗读黄金配比筛选...", "info")

    kept_singing, kept_speech, ratio_stats = apply_80_20_golden_ratio(
        singing_candidates,
        speech_candidates,
        unlock_speech_cap=unlock_speech_cap,
    )

    # Write final cleaned slices to disk & extract RMVPE range profile from singing slices
    saved_slices: list[dict[str, Any]] = []
    f0_arrays: list[np.ndarray] = []

    if progress_cb:
        progress_cb("qc_profile", 82.0, "提取歌唱切片 RMVPE 音域分位数档案 (model_profile.json)...", "info")

    singing_audios: list[np.ndarray] = []
    for i, cand in enumerate(kept_singing + kept_speech):
        out_wav = slices_dir / f"{i:04d}_{cand.tag}_{cand.source_name}.wav"
        sf.write(str(out_wav), cand.audio, TARGET_SR, subtype="FLOAT")
        saved_slices.append(
            {
                "path": str(out_wav),
                "tag": cand.tag,
                "duration_sec": round(cand.duration_sec, 3),
                "snr_db": cand.snr_db,
            }
        )
        if cand.tag != "speech":
            singing_audios.append(cand.audio)

    # Load RMVPE ONCE for all singing slices (20-30x faster than per-slice reload)
    f0_arrays, _ = extract_f0_rmvpe_batch(
        singing_audios,
        TARGET_SR,
        models_cache_dir=models_cache_dir,
        device=device,
    )

    model_profile = compute_vocal_range_profile(f0_arrays)
    model_profile["sample_rate"] = TARGET_SR
    model_profile["target_lufs"] = TARGET_LUFS
    model_profile["ratio_stats"] = ratio_stats
    profile_path = output_dir / "model_profile.json"
    write_json_atomic(profile_path, model_profile)

    if progress_cb:
        progress_cb(
            "qc_done",
            100.0,
            f"干声体检完成：歌唱 {ratio_stats['total_song_sec']:.1f}s + 朗读 {ratio_stats['total_speech_sec']:.1f}s "
            f"(朗读占比 {ratio_stats['speech_ratio'] * 100:.1f}%)",
            "info",
        )

    return {
        "output_dir": str(output_dir),
        "slices_dir": str(slices_dir),
        "model_profile_path": str(profile_path),
        "model_profile": model_profile,
        "num_slices": len(saved_slices),
        "slices": saved_slices,
        "file_reports": file_reports,
        **ratio_stats,
    }
