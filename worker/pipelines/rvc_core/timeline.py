"""Map independent feature extractors to the generator's source-anchored 10 ms grid.

A ContentVec valid-convolution frame j observes samples [320*j, 320*j+R)
at 16 kHz. Its receptive-field centre is not its generator frame origin:
the existing trainer assigns frame j to ticks 2*j and 2*j+1. RMVPE's centred
STFT instead measures at 160*k. Preserve that learned fixed convention; never
stretch either stream to fit mismatched counts.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

ALGORITHM_VERSION = "rvc-source-grid-v1"


class TimelineError(ValueError):
    """Input streams cannot describe the same source timeline."""


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def protect_blend(original, retrieved, pitch, protect):
    if original.shape != retrieved.shape or pitch.ndim != 1 or len(original) != len(pitch):
        raise TimelineError(f"RVC protect: inconsistent shapes {original.shape}, {retrieved.shape}, {pitch.shape}")
    p = float(np.clip(protect, 0., .5))
    if p >= .499 or original is retrieved:
        return retrieved
    out = retrieved.copy()
    uv = pitch < 1.
    out[uv] = p * retrieved[uv] + (1. - p) * original[uv]
    return out


def align_conditioning(original, retrieved, pitch, *, source_samples: int, source_sr: int,
                       protect: float, feature_backend: str, f0_backend: str,
                       feature_info: dict | None = None):
    """Return tick-aligned conditioning and evidence. Padding is physical-tail only."""
    if source_samples <= 0 or source_sr <= 0:
        raise TimelineError("RVC needs a nonempty source and positive sampling rate")
    original = np.asarray(original)
    retrieved = np.asarray(retrieved)
    pitch = np.asarray(pitch)
    if (original.ndim != 2 or original.shape[1] != 768 or len(original) == 0
            or original.shape != retrieved.shape or pitch.ndim != 1 or not len(pitch)):
        raise TimelineError(f"RVC invalid conditioning shapes {original.shape}, {retrieved.shape}, {pitch.shape}")
    n16 = _ceil_div(source_samples * 16000, source_sr)  # scipy resample_poly length
    ticks = _ceil_div(source_samples * 100, source_sr)
    frames = len(original)
    feature_info = feature_info or {}
    if feature_info.get("input_samples_16k", n16) != n16 or feature_info.get("actual_frames", frames) != frames:
        raise TimelineError(f"{feature_backend} extraction metadata does not match conditioning source")
    rf = feature_info.get("receptive_field_samples")
    if rf is not None:
        stride = int(feature_info["stride_samples"])
        if stride != 320 or int(rf) < 1:
            raise TimelineError(f"unsupported RVC 50 Hz extractor geometry: {stride=}, {rf=}")
        lo = hi = max(1, 1 + (n16 - int(rf)) // stride)
    elif feature_backend == "contentvec_torchscript":
        # A scripted frontend can emit a centred endpoint even on an exact
        # 20 ms boundary. Long clips must match its measured global frame count;
        # a short one-shot exporter cannot accumulate any chunk seam losses.
        if feature_info.get("script_grid") == "measured_50hz":
            lo = hi = int(feature_info["expected_frames"])
        else:
            if n16 > 480000:
                raise TimelineError("long scripted features require verified global grid metadata")
            lo, hi = max(1, n16 // 320 - 2), n16 // 320 + 2
    elif feature_backend == "acoustic_768_fallback":
        # scipy STFT is centered, padded and processes at least nfft=512.
        lo = hi = 1 + _ceil_div(max(512, n16), 320)
    else:
        # Opaque scripted frontends can return valid-convolution or stride-padded
        # whole-clip frames. Do not accept missing interior chunks as rounding.
        lo = max(1, 1 + (n16 - 400) // 320)
        hi = max(1, _ceil_div(n16, 320))
    if not lo <= frames <= hi:
        raise TimelineError(f"{feature_backend} feature timeline: got {frames}, expected [{lo},{hi}] ({n16} samples @16k)")
    # center=True gives 1+floor(n16/160), with a terminal measurement even
    # at an exact clip end. Scripted exporters can omit that final measurement.
    centered = 1 + n16 // 160
    if not max(1, centered - 1) <= len(pitch) <= centered:
        raise TimelineError(f"{f0_backend} F0 timeline: got {len(pitch)}, expected [{max(1, centered-1)},{centered}]")
    n = max(4, ticks)  # decoder requires 4 ticks; extra decoded samples are cropped
    k = np.arange(n)
    idx = np.minimum(k // 2, frames - 1)
    pitch100 = np.asarray(pitch[np.minimum(k, len(pitch)-1)], dtype=np.float32)
    raw100 = original[idx]
    out = protect_blend(raw100, raw100 if original is retrieved else retrieved[idx], pitch100, protect)
    info = dict(algorithm_version=ALGORITHM_VERSION, source_samples=source_samples, source_sr=source_sr,
                target_samples=source_samples, raw_feature_frames_50=frames,
                raw_f0_frames_100=len(pitch), synthesis_frames_100=n, valid_frames_100=ticks,
                boundary_feature_frames_extended_100=max(0, ticks - 2 * frames),
                boundary_f0_frames_extended_100=max(0, ticks-len(pitch)),
                decoder_guard_frames=n-ticks, feature_extraction=feature_info)
    return out, pitch100, info


def finish_synthesis(wav, model_sr: int, info: dict):
    """Validate native decode size, then resample and crop only the final partial tick."""
    wav = np.asarray(wav)
    if model_sr not in (32000, 40000, 48000):
        raise TimelineError(f"unsupported RVC generator rate: {model_sr}")
    expected = info["synthesis_frames_100"] * (model_sr // 100)
    if wav.ndim != 1 or len(wav) != expected:
        raise TimelineError(f"RVC generator timeline: expected {expected} samples @{model_sr}, got {wav.shape}")
    sr = info["source_sr"]
    if model_sr != sr:
        g = int(np.gcd(sr, model_sr))
        wav = signal.resample_poly(wav, sr // g, model_sr // g)
    target = info["target_samples"]
    if len(wav) < target:
        raise TimelineError(f"RVC output shorter than source: {len(wav)} < {target}")
    info.update(model_sample_rate=model_sr, model_hop=model_sr // 100,
                synthesized_native_samples=expected, tail_crop_samples=len(wav)-target)
    return wav[:target].astype(np.float32, copy=False)
