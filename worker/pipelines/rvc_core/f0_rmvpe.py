"""RMVPE F0 extractor and singer vocal range profiling (10ms hop).

Loads real `rmvpe.pt` on GPU/CPU inside VRAMGuard when weights exist in
`models_cache/rmvpe/rmvpe.pt`, and provides a vectorized YIN pitch estimator
fallback for lightweight macOS dev / offline unit tests.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from worker.vram_guard import VRAMGuard, select_device

HOP_SEC = 0.01  # 10ms standard hop


def _allow_test_fallback() -> bool:
    return os.environ.get("VCA_ALLOW_TEST_FALLBACK", "").strip().lower() in {"1", "true", "yes"}


def hz_to_midi(hz: float) -> float:
    if hz <= 0.0:
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def resolve_rmvpe_weight(models_cache_dir: str = "") -> Path:
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    return base.expanduser().resolve() / "rmvpe" / "rmvpe.pt"


def _yin_f0(
    audio: np.ndarray,
    sr: int,
    *,
    hop_sec: float = HOP_SEC,
    fmin: float = 55.0,
    fmax: float = 1100.0,
    threshold: float = 0.18,
) -> np.ndarray:
    """Vectorized YIN fundamental frequency estimator (CPU-friendly, deterministic)."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = audio.astype(np.float32)
    # Resample to 16kHz for fast, accurate vocal pitch tracking
    target_sr = 16000
    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        audio = signal.resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)
        sr = target_sr

    hop = max(1, int(round(sr * hop_sec)))
    win = 1024
    min_lag = max(2, int(sr / fmax))
    max_lag = min(win // 2, int(sr / fmin))

    # Match RMVPE centered timestamps for this test-only estimator.
    n_frames = 1 + len(audio) // hop
    audio = np.pad(audio, (win // 2, win // 2))
    f0 = np.zeros(n_frames, dtype=np.float32)
    rms_floor = 0.008

    for i in range(n_frames):
        start = i * hop
        frame = audio[start : start + win]
        if len(frame) < win:
            frame = np.pad(frame, (0, win - len(frame)))
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if rms < rms_floor:
            continue

        # Difference function via FFT autocorrelation
        n_fft = 2048
        spec = np.fft.rfft(frame, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
        energy = float(acf[0])
        if energy <= 1e-10:
            continue
        # Cumulative mean normalized difference (CMND)
        # Approximate sliding energy for speed
        diff = np.maximum(0.0, 2.0 * energy - 2.0 * acf)
        cmnd = np.ones(max_lag + 1, dtype=np.float32)
        running = 0.0
        for tau in range(1, max_lag + 1):
            running += float(diff[tau])
            cmnd[tau] = (diff[tau] * tau / running) if running > 1e-12 else 1.0

        # Find first dip below threshold
        sub = cmnd[min_lag : max_lag + 1]
        below = np.where(sub < threshold)[0]
        if len(below) > 0:
            tau = int(below[0]) + min_lag
            while tau + 1 <= max_lag and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
        else:
            best_idx = int(np.argmin(sub))
            if float(sub[best_idx]) > 0.35:
                continue
            tau = best_idx + min_lag

        # Parabolic interpolation around tau
        if 1 <= tau < max_lag:
            s0, s1, s2 = float(cmnd[tau - 1]), float(cmnd[tau]), float(cmnd[tau + 1])
            denom = 2.0 * (2.0 * s1 - s2 - s0)
            if abs(denom) > 1e-9:
                tau_f = tau + (s2 - s0) / denom
            else:
                tau_f = float(tau)
        else:
            tau_f = float(tau)
        if tau_f > 0:
            freq = sr / tau_f
            if fmin <= freq <= fmax:
                f0[i] = float(freq)
    return f0


def extract_f0_rmvpe(
    audio: np.ndarray,
    sr: int,
    *,
    models_cache_dir: str = "",
    device: str = "auto",
    f0_up_key: float = 0.0,
    filter_radius: int = 3,
    hop_sec: float = HOP_SEC,
) -> tuple[np.ndarray, str]:
    """Extract F0 contour (Hz) at 10ms hop.

    Uses RMVPE PyTorch model when `rmvpe.pt` and torch are available; otherwise
    uses the built-in vectorized YIN estimator.
    """
    weight_path = resolve_rmvpe_weight(models_cache_dir)
    backend = "yin_fallback"
    f0: np.ndarray | None = None

    if weight_path.is_file():
        try:
            import torch

            dev = select_device(device)
            use_half = str(dev).startswith("cuda")
            mono = np.mean(audio, axis=-1) if audio.ndim > 1 else audio
            mono = mono.astype(np.float32)
            if sr != 16000:
                gcd = int(np.gcd(sr, 16000))
                mono = signal.resample_poly(mono, 16000 // gcd, sr // gcd).astype(np.float32)

            with VRAMGuard("rmvpe_f0") as guard:
                from .rmvpe_model import RMVPEInference

                try:
                    rmvpe_runner = RMVPEInference(str(weight_path), device=dev, is_half=use_half)
                    guard.track(rmvpe_runner.model)
                    guard.track(rmvpe_runner.mel_extractor)
                    f0 = rmvpe_runner.infer_from_audio(mono, thred=0.03)
                    backend = "rmvpe_cuda" if use_half else "rmvpe_cpu"
                except Exception as inner_exc:
                    # Fallback to TorchScript module if a custom scripted rmvpe.pt was supplied
                    ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
                    guard.track(ckpt)
                    if isinstance(ckpt, torch.jit.ScriptModule):
                        model = ckpt.to(dev).eval()
                        guard.track(model)
                        with torch.no_grad():
                            wav_t = torch.from_numpy(mono).unsqueeze(0).to(dev)
                            f0_t = model(wav_t)
                            f0 = f0_t.squeeze().detach().cpu().numpy().astype(np.float32)
                        backend = "rmvpe_torchscript"
                    else:
                        raise inner_exc
        except Exception as exc:
            if not _allow_test_fallback():
                raise RuntimeError(f"RMVPE 音高提取失败 ({weight_path}): {exc}") from exc
            f0 = None
    elif not _allow_test_fallback():
        raise FileNotFoundError(f"缺少 RMVPE 预训练权重，请先下载至: {weight_path}")

    if f0 is None:
        if not _allow_test_fallback():
            raise RuntimeError(f"RMVPE 音高提取未返回有效结果 ({weight_path})")
        f0 = _yin_f0(audio, sr, hop_sec=hop_sec)

    if filter_radius >= 3:
        k = int(filter_radius) if int(filter_radius) % 2 == 1 else int(filter_radius) + 1
        voiced = f0 > 0
        if np.any(voiced):
            med = signal.medfilt(f0, kernel_size=min(k, len(f0) if len(f0) % 2 == 1 else max(1, len(f0) - 1)))
            f0 = np.where(voiced, med, 0.0).astype(np.float32)

    if abs(f0_up_key) > 1e-4:
        factor = 2.0 ** (float(f0_up_key) / 12.0)
        f0 = np.where(f0 > 0, f0 * factor, 0.0).astype(np.float32)

    return f0, backend


def _postprocess_f0(f0: np.ndarray, *, f0_up_key: float = 0.0, filter_radius: int = 3) -> np.ndarray:
    if filter_radius >= 3:
        k = int(filter_radius) if int(filter_radius) % 2 == 1 else int(filter_radius) + 1
        voiced = f0 > 0
        if np.any(voiced):
            med = signal.medfilt(f0, kernel_size=min(k, len(f0) if len(f0) % 2 == 1 else max(1, len(f0) - 1)))
            f0 = np.where(voiced, med, 0.0).astype(np.float32)

    if abs(f0_up_key) > 1e-4:
        factor = 2.0 ** (float(f0_up_key) / 12.0)
        f0 = np.where(f0 > 0, f0 * factor, 0.0).astype(np.float32)
    return f0


def extract_f0_rmvpe_batch(
    audios: list[np.ndarray],
    sr: int,
    *,
    models_cache_dir: str = "",
    device: str = "auto",
    f0_up_key: float = 0.0,
    filter_radius: int = 3,
    hop_sec: float = HOP_SEC,
    on_item: Any = None,
) -> tuple[list[np.ndarray], str]:
    """Load RMVPE ONCE inside VRAMGuard and extract F0 for a whole batch of slices."""
    if not audios:
        return [], "none"

    weight_path = resolve_rmvpe_weight(models_cache_dir)
    results: list[np.ndarray] = []
    total = len(audios)

    if weight_path.is_file():
        try:
            dev = select_device(device)
            use_half = str(dev).startswith("cuda")
            backend = "rmvpe_cuda" if use_half else "rmvpe_cpu"
            with VRAMGuard("rmvpe_f0_batch") as guard:
                from .rmvpe_model import RMVPEInference

                runner = RMVPEInference(str(weight_path), device=dev, is_half=use_half)
                guard.track(runner.model)
                guard.track(runner.mel_extractor)
                gcd = int(np.gcd(sr, 16000)) if sr != 16000 else 1
                for idx, audio in enumerate(audios):
                    mono = np.mean(audio, axis=-1) if audio.ndim > 1 else audio
                    mono = mono.astype(np.float32)
                    if sr != 16000:
                        mono = signal.resample_poly(mono, 16000 // gcd, sr // gcd).astype(np.float32)
                    f0 = runner.infer_from_audio(mono, thred=0.03)
                    results.append(_postprocess_f0(f0, f0_up_key=f0_up_key, filter_radius=filter_radius))
                    if on_item:
                        on_item(idx, total, backend)
            return results, backend
        except Exception as exc:
            if not _allow_test_fallback():
                raise RuntimeError(f"批量 RMVPE 音高提取失败 ({weight_path}): {exc}") from exc
            results = []
    elif not _allow_test_fallback():
        raise FileNotFoundError(f"缺少 RMVPE 预训练权重，请先下载至: {weight_path}")

    for idx, audio in enumerate(audios):
        f0 = _yin_f0(audio, sr, hop_sec=hop_sec)
        results.append(_postprocess_f0(f0, f0_up_key=f0_up_key, filter_radius=filter_radius))
        if on_item:
            on_item(idx, total, "yin_fallback")
    return results, "yin_fallback"


def estimate_f0_secondary_offline(
    audio: np.ndarray,
    sr: int,
    *,
    hop_sec: float = HOP_SEC,
    fmin: float = 55.0,
    fmax: float = 1100.0,
) -> np.ndarray:
    """Offline, zero-weight independent secondary pitch estimator (Harmonic Product Spectrum).

    Used ONLY when primary F0 shows a suspected pitch error, providing independent frequency-domain
    evidence separate from time-domain YIN and neural RMVPE.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1).astype(np.float32)
    if arr.size == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float32)

    target_sr = 16000
    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        arr = signal.resample_poly(arr, target_sr // gcd, sr // gcd).astype(np.float32)
        sr = target_sr

    hop = max(1, int(round(sr * hop_sec)))
    win = 1024
    n_fft = 4096
    n_frames = max(1, 1 + max(0, len(arr) - win) // hop)
    f0 = np.zeros(n_frames, dtype=np.float32)
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    min_bin = max(1, int(np.searchsorted(freqs, fmin)))
    max_bin = min(len(freqs) - 2, int(np.searchsorted(freqs, fmax)))
    if max_bin <= min_bin:
        return f0

    rms_floor = 0.008
    for i in range(n_frames):
        s0 = i * hop
        frame = arr[s0 : s0 + win]
        if len(frame) < win:
            frame = np.pad(frame, (0, win - len(frame)))
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if rms < rms_floor:
            continue

        mag = np.abs(np.fft.rfft(frame * hann, n=n_fft)).astype(np.float64)
        # Harmonic Product Spectrum (harmonics 1..3; add harmonic 4 when energy supports it)
        hps = mag[: max_bin + 1].copy()
        for h in (2, 3):
            dec = mag[::h]
            n_h = min(len(hps), len(dec))
            # Soft floor prevents pure sine waves (zero harmonics) from zeroing out HPS
            hps[:n_h] *= (dec[:n_h] + 0.05 * float(np.max(mag) + 1e-12))

        sub = hps[min_bin : max_bin + 1]
        if sub.size == 0:
            continue
        rel_idx = int(np.argmax(sub))
        pk_bin = min_bin + rel_idx
        pk_val = float(sub[rel_idx])
        med_val = float(np.median(sub) + 1e-12)
        if pk_val < med_val * 3.0:
            continue

        # Parabolic refinement around peak bin in log-magnitude spectrum
        if 1 <= pk_bin < len(hps) - 1:
            y0 = float(np.log(hps[pk_bin - 1] + 1e-12))
            y1 = float(np.log(hps[pk_bin] + 1e-12))
            y2 = float(np.log(hps[pk_bin + 1] + 1e-12))
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            freq = (pk_bin + delta) * (float(sr) / float(n_fft))
        else:
            freq = float(freqs[pk_bin])

        if fmin <= freq <= fmax:
            f0[i] = float(freq)

    return f0



def compute_vocal_range_profile(f0_arrays: list[np.ndarray]) -> dict[str, Any]:
    """Aggregate voiced F0 frames across singing slices into p05..p95 Hz and MIDI percentiles."""
    voiced_chunks = [arr[arr > 45.0] for arr in f0_arrays if len(arr) > 0]
    if not voiced_chunks:
        return {
            "voiced_frames": 0,
            "hz_percentiles": {},
            "midi_percentiles": {},
        }
    all_hz = np.concatenate(voiced_chunks).astype(np.float64)
    if len(all_hz) == 0:
        return {
            "voiced_frames": 0,
            "hz_percentiles": {},
            "midi_percentiles": {},
        }

    pcts = [5, 15, 50, 85, 95]
    hz_vals = np.percentile(all_hz, pcts)
    hz_map = {f"p{p:02d}": round(float(v), 2) for p, v in zip(pcts, hz_vals)}
    midi_map = {f"p{p:02d}": round(hz_to_midi(float(v)), 2) for p, v in zip(pcts, hz_vals)}
    return {
        "voiced_frames": int(len(all_hz)),
        "hz_percentiles": hz_map,
        "midi_percentiles": midi_map,
    }
