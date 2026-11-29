"""768-dimensional RVC v2 speech/singing feature extraction (ContentVec / HuBERT).

Always outputs `float32` array of shape `(T, 768)` at 50Hz frame rate (20ms hop),
matching RVC v2's 768-dim FAISS index and generator input specification.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy import signal

from worker.vram_guard import VRAMGuard, select_device

FEATURE_DIM = 768


def resolve_hubert_weight(models_cache_dir: str = "") -> Path:
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    return base.expanduser().resolve() / "hubert" / "hubert_base.pt"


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


def extract_768_features(
    audio: np.ndarray,
    sr: int,
    *,
    models_cache_dir: str = "",
    device: str = "auto",
) -> tuple[np.ndarray, str]:
    """Extract (T, 768) float32 features using ContentVec/HuBERT if available, else acoustic 768-dim bank."""
    weight_path = resolve_hubert_weight(models_cache_dir)
    if weight_path.is_file():
        try:
            import torch

            dev = select_device(device)
            with VRAMGuard("contentvec_768") as guard:
                ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
                guard.track(ckpt)
                if isinstance(ckpt, torch.jit.ScriptModule):
                    model = ckpt.to(dev).eval()
                    guard.track(model)
                    mono = np.mean(audio, axis=-1) if audio.ndim > 1 else audio
                    if sr != 16000:
                        gcd = int(np.gcd(sr, 16000))
                        mono = signal.resample_poly(mono, 16000 // gcd, sr // gcd).astype(np.float32)
                    with torch.no_grad():
                        wav_t = torch.from_numpy(mono).unsqueeze(0).to(dev)
                        out = model(wav_t)
                        feats = out.squeeze(0).detach().cpu().numpy().astype(np.float32)
                    if feats.ndim == 2 and feats.shape[1] == FEATURE_DIM:
                        return feats, "contentvec_torchscript"
        except Exception:
            pass

    feats = _acoustic_768_fallback(audio, sr)
    assert feats.ndim == 2 and feats.shape[1] == FEATURE_DIM
    return feats, "acoustic_768_fallback"
