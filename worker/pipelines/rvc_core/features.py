"""768-dimensional RVC v2 speech/singing feature extraction (ContentVec / HuBERT).

Always outputs `float32` array of shape `(T, 768)` at 50Hz frame rate (20ms hop),
matching RVC v2's 768-dim FAISS index and generator input specification.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from worker.vram_guard import VRAMGuard, select_device

FEATURE_DIM = 768


def _allow_test_fallback() -> bool:
    return os.environ.get("VCA_ALLOW_TEST_FALLBACK", "").strip().lower() in {"1", "true", "yes"}


def resolve_hubert_weight(models_cache_dir: str = "") -> Path:
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    return base.expanduser().resolve() / "hubert" / "hubert_base.pt"


def resolve_contentvec_dir(models_cache_dir: str = "") -> Path:
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    return base.expanduser().resolve() / "hubert" / "contentvec"


def _acoustic_768_fallback(audio: np.ndarray, sr: int) -> np.ndarray:
    """Deterministic 768-dim spectral/temporal feature bank at 50Hz (20ms hop) when HuBERT weights aren't loaded."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)
    audio = audio.astype(np.float32)
    target_sr = 16000
    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        audio = signal.resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)
        sr = target_sr

    n_fft = 512  # 257 freq bins
    hop = 320    # 20ms @ 16kHz -> 50 fps (exact ContentVec/HuBERT frame rate)
    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)))
    _, _, Zxx = signal.stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    mag = np.log1p(np.abs(Zxx).T.astype(np.float32))  # (T, 257)
    base_256 = mag[:, :256]
    delta1 = np.diff(base_256, axis=0, prepend=base_256[:1])
    delta2 = np.diff(delta1, axis=0, prepend=delta1[:1])
    feats = np.concatenate([base_256, delta1, delta2], axis=1).astype(np.float32)  # (T, 768)
    # L2 normalize rows softly to match ContentVec scale
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6
    return (feats / norms).astype(np.float32)


_SAMPLE_RATE = 16_000
_MAX_WINDOW = 30 * _SAMPLE_RATE
_CONTEXT = _SAMPLE_RATE // 2
# Standard geometry used for TorchScript planning only. Opaque exports are
# measured rather than assumed to have the same endpoint padding as HF.
_BASE_KERNELS = (10, 3, 3, 3, 3, 2, 2)
_BASE_STRIDES = (5, 2, 2, 2, 2, 2, 2)
_LOG = logging.getLogger(__name__)


def contentvec_geometry(conv_kernel, conv_stride) -> tuple[int, int]:
    """Return (effective stride, receptive field) for unpadded, undilated convs."""
    if not conv_kernel or len(conv_kernel) != len(conv_stride):
        raise ValueError("ContentVec: missing or inconsistent convolution config")
    stride, field = 1, 1
    for k, s in zip(conv_kernel, conv_stride):
        if not isinstance(k, int) or not isinstance(s, int) or k < 1 or s < 1:
            raise ValueError("ContentVec: invalid convolution config")
        field += (k - 1) * stride
        stride *= s
    if stride != 320:
        raise ValueError(f"ContentVec: RVC v2 requires a 320-sample feature stride, got {stride}")
    return stride, field


def _mono16(audio, sr):
    if sr <= 0:
        raise ValueError("ContentVec: source sample rate must be positive")
    mono = np.mean(audio, axis=-1) if audio.ndim > 1 else audio
    mono = np.asarray(mono, dtype=np.float32)
    if len(mono) and sr != _SAMPLE_RATE:
        gcd = int(np.gcd(sr, _SAMPLE_RATE))
        mono = signal.resample_poly(mono, _SAMPLE_RATE // gcd, sr // gcd).astype(np.float32)
    return np.ascontiguousarray(mono)


def _extract_windows(mono, forward, stride, field, backend, *, opaque_script=False):
    # Frame j uses input [j*stride, j*stride+field). Non-local Transformer outputs
    # need not equal an unbounded forward, but every index must occur exactly once.
    src_n = len(mono)
    if opaque_script and src_n > _MAX_WINDOW:
        # Different scripted exports can pad the ends differently. Sample the
        # actual model with the same stride remainder as the full signal. Two
        # bounded probes (1 s and 2 s) must show the required 50 Hz increment.
        # All subsequent windows have this remainder and validate their forward.
        probe = _SAMPLE_RATE + src_n % stride
        sizes = []
        for length in (probe, probe + _SAMPLE_RATE):
            calibration = forward(mono[:length])
            if calibration.ndim != 3 or calibration.shape[0] != 1 or calibration.shape[2] != FEATURE_DIM:
                raise ValueError(f"{backend}: invalid scripted feature layout")
            sizes.append(int(calibration.shape[1]))
            del calibration
        if sizes[1] - sizes[0] != _SAMPLE_RATE // stride or abs(sizes[0] - probe//stride) > 2:
            raise ValueError(f"{backend}: cannot verify bounded 50 Hz scripted grid: {sizes}")
        # An effective endpoint term, NOT physical receptive field or frame center.
        field = probe - (sizes[0] - 1) * stride
    if src_n < field:
        if not opaque_script:
            mono = np.pad(mono, (0, field - src_n))  # physical EOF only
        # Short opaque exports are given the exact legacy one-shot waveform.
    n = len(mono)
    frames = max(1, (n - field) // stride + 1)
    context = _CONTEXT // stride
    # Leave room for both context windows AND the last sub-stride remainder.
    capacity = (_MAX_WINDOW - field - (stride - 1)) // stride + 1
    step = frames if n <= _MAX_WINDOW else capacity - 2 * context
    if step <= 0:
        raise ValueError(f"ContentVec receptive field {field} exceeds bounded window")
    meta = dict(backend=backend, input_samples_16k=src_n, stride_samples=stride,
                receptive_field_samples=field, frame_center_offset_samples=(field - 1) / 2,
                expected_frames=frames, chunks=[])
    if opaque_script:
        meta.pop("receptive_field_samples")
        meta.pop("frame_center_offset_samples")
        meta["script_grid"] = "measured_50hz" if n > _MAX_WINDOW else "single_forward"
    features = None
    for begin in range(0, frames, step):
        end = min(frames, begin + step)
        left = max(0, begin - context)
        right = min(frames, end + context)
        sample0 = left * stride
        sample1 = n if right == frames else (right - 1) * stride + field
        out = forward(mono[sample0:sample1])
        expected = right - left
        if out.ndim != 3 or out.shape[0] != 1 or out.shape[2] != FEATURE_DIM:
            raise ValueError(f"{backend}: invalid feature tensor {tuple(out.shape)}, expected [1,T,768]")
        count = int(out.shape[1])
        if count != expected:
            # Opaque scripted short paths historically used a single forward. An
            # alternative exporter may pad endpoints; do not silently stitch it
            # using a guessed receptive field. Keep the exact original output.
            if opaque_script and n <= _MAX_WINDOW and count > 0:
                meta.update(expected_frames=None, actual_frames=count, timeline_error_ms=None,
                            chunks=[dict(sample_start=0, sample_stop=n, frame_start=0, frame_stop=count)])
                return out[0].float().cpu().numpy().copy(), meta
            raise ValueError(f"{backend}: forward returned {count} frames for samples "
                             f"[{sample0},{sample1}), expected {expected} (stride={stride}, field={field})")
        if features is None:
            features = np.empty((frames, FEATURE_DIM), dtype=np.float32)
        features[begin:end] = out[0, begin-left:end-left].float().cpu().numpy()
        del out
        meta["chunks"].append(dict(sample_start=sample0, sample_stop=sample1,
                                   frame_start=begin, frame_stop=end, forward_frames=count))
    meta.update(actual_frames=len(features), timeline_error_ms=(len(features)-frames)*1000*stride/_SAMPLE_RATE)
    _LOG.debug("ContentVec timeline: %s", meta)
    return features, meta


def extract_768_features(
    audio: np.ndarray, sr: int, *, models_cache_dir: str = "", device: str = "auto",
    timeline_meta: dict[str, Any] | None = None,
) -> tuple[np.ndarray, str]:
    """Single input uses exactly the same loader and global frame grid as a batch."""
    records = [] if timeline_meta is not None else None
    arrays, backend = extract_768_features_batch(
        [audio], sr, models_cache_dir=models_cache_dir, device=device, timeline_meta=records)
    if timeline_meta is not None:
        timeline_meta.update(records[0])
    return arrays[0], backend


def extract_768_features_batch(
    audios: list[np.ndarray], sr: int, *, models_cache_dir: str = "", device: str = "auto",
    on_item: Any = None, timeline_meta: list[dict[str, Any]] | None = None,
) -> tuple[list[np.ndarray], str]:
    """Load one model under VRAMGuard; never send more than 30s to its encoder."""
    if not audios:
        return [], "none"
    contentvec_dir = resolve_contentvec_dir(models_cache_dir)
    safetensors = (contentvec_dir / "model.safetensors").is_file()
    hf = (contentvec_dir / "config.json").is_file() and (safetensors or (contentvec_dir / "pytorch_model.bin").is_file())
    script_path = resolve_hubert_weight(models_cache_dir)
    for kind, available in (("hf", hf), ("script", script_path.is_file())):
        if not available:
            continue
        try:
            import torch
            dev = select_device(device)
            use_half = kind == "hf" and str(dev).startswith("cuda")
            with VRAMGuard("contentvec_768_batch") as guard:
                if kind == "hf":
                    from transformers import HubertConfig, HubertModel
                    if safetensors:
                        model = HubertModel.from_pretrained(str(contentvec_dir), local_files_only=True)
                    else:
                        model = HubertModel(HubertConfig.from_pretrained(str(contentvec_dir), local_files_only=True))
                        state = torch.load(str(contentvec_dir / "pytorch_model.bin"), map_location="cpu", weights_only=False)
                        model.load_state_dict(state.get("state_dict", state), strict=False)
                        del state
                    stride, field = contentvec_geometry(model.config.conv_kernel, model.config.conv_stride)
                    backend = "contentvec_cuda" if use_half else "contentvec_cpu"
                else:
                    model = torch.jit.load(str(script_path), map_location="cpu")
                    if not isinstance(model, torch.jit.ScriptModule):
                        raise ValueError(f"Unsupported TorchScript HuBERT archive: {script_path}")
                    stride, field = contentvec_geometry(_BASE_KERNELS, _BASE_STRIDES)
                    backend = "contentvec_torchscript"
                if use_half:
                    model = model.half()
                model = model.eval().to(dev)
                guard.track(model)

                def forward(seg):
                    x = torch.from_numpy(seg)[None].to(dev)
                    if use_half:
                        x = x.half()
                    return model(x, output_hidden_states=False).last_hidden_state if kind == "hf" else model(x)

                arrays, records = [], []
                with torch.no_grad():
                    for i, a in enumerate(audios):
                        feats, meta = _extract_windows(_mono16(a, sr), forward, stride, field, backend,
                                                       opaque_script=(kind == "script"))
                        arrays.append(feats)
                        records.append(meta)
                        if on_item:
                            on_item(i, len(audios), backend)
            if timeline_meta is not None:
                timeline_meta.extend(records)
            return arrays, backend
        except Exception as exc:
            if not _allow_test_fallback():
                raise RuntimeError(f"ContentVec 768维特征提取失败 ({kind}): {exc}") from exc

    if not _allow_test_fallback():
        raise FileNotFoundError(f"缺少 ContentVec 768维预训练权重，请先下载至: {contentvec_dir}")
    arrays = []
    for i, audio in enumerate(audios):
        arr = _acoustic_768_fallback(audio, sr)
        arrays.append(arr)
        if timeline_meta is not None:
            timeline_meta.append(dict(backend="acoustic_768_fallback", actual_frames=len(arr)))
        if on_item:
            on_item(i, len(audios), "acoustic_768_fallback")
    return arrays, "acoustic_768_fallback"
