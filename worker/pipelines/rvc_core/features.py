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


def extract_768_features(
    audio: np.ndarray,
    sr: int,
    *,
    models_cache_dir: str = "",
    device: str = "auto",
) -> tuple[np.ndarray, str]:
    """Extract (T, 768) float32 features at 50Hz using ContentVec/HuBERT if available, else acoustic 768-dim bank."""
    contentvec_dir = resolve_contentvec_dir(models_cache_dir)
    if (contentvec_dir / "config.json").is_file() and (
        (contentvec_dir / "pytorch_model.bin").is_file() or (contentvec_dir / "model.safetensors").is_file()
    ):
        try:
            import torch
            from transformers import HubertModel

            dev = select_device(device)
            use_half = str(dev).startswith("cuda")
            mono = np.mean(audio, axis=-1) if audio.ndim > 1 else audio
            mono = mono.astype(np.float32)
            if sr != 16000:
                gcd = int(np.gcd(sr, 16000))
                mono = signal.resample_poly(mono, 16000 // gcd, sr // gcd).astype(np.float32)

            with VRAMGuard("contentvec_768") as guard:
                from transformers import HubertConfig

                st_file = contentvec_dir / "model.safetensors"
                if st_file.is_file():
                    model = HubertModel.from_pretrained(str(contentvec_dir), local_files_only=True)
                else:
                    cfg = HubertConfig.from_pretrained(str(contentvec_dir), local_files_only=True)
                    model = HubertModel(cfg)
                    sd = torch.load(str(contentvec_dir / "pytorch_model.bin"), map_location="cpu", weights_only=False)
                    if isinstance(sd, dict) and "state_dict" in sd:
                        sd = sd["state_dict"]
                    model.load_state_dict(sd, strict=False)
                    del sd
                model.eval()
                if use_half:
                    model = model.half()
                model = model.to(dev)
                guard.track(model)

                # Chunk long audio into 30s segments (480k samples @ 16kHz) to keep 2060S VRAM low
                chunk_samples = 16000 * 30
                chunks_out: list[np.ndarray] = []
                with torch.no_grad():
                    for start in range(0, max(1, len(mono)), chunk_samples):
                        seg = mono[start : start + chunk_samples]
                        if len(seg) < 400:
                            seg = np.pad(seg, (0, 400 - len(seg)))
                        wav_t = torch.from_numpy(seg).unsqueeze(0).to(dev)
                        if use_half:
                            wav_t = wav_t.half()
                        out = model(wav_t, output_hidden_states=False).last_hidden_state
                        chunks_out.append(out.squeeze(0).float().cpu().numpy().astype(np.float32))
                feats = np.concatenate(chunks_out, axis=0) if chunks_out else np.zeros((1, FEATURE_DIM), dtype=np.float32)
                if feats.ndim == 2 and feats.shape[1] == FEATURE_DIM:
                    return feats, ("contentvec_cuda" if use_half else "contentvec_cpu")
                raise RuntimeError(f"ContentVec 输出维度异常: {feats.shape}，期望 (*, {FEATURE_DIM})")
        except Exception as exc:
            if not _allow_test_fallback():
                raise RuntimeError(f"ContentVec 768维特征提取失败: {exc}") from exc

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
                raise RuntimeError(f"HuBERT 权重文件格式不受支持: {weight_path}")
        except Exception as exc:
            if not _allow_test_fallback():
                raise RuntimeError(f"HuBERT 768维特征提取失败: {exc}") from exc

    if not _allow_test_fallback():
        raise FileNotFoundError(
            f"缺少 ContentVec 768维预训练权重，请先下载至: {contentvec_dir}"
        )

    feats = _acoustic_768_fallback(audio, sr)
    assert feats.ndim == 2 and feats.shape[1] == FEATURE_DIM
    return feats, "acoustic_768_fallback"


def extract_768_features_batch(
    audios: list[np.ndarray],
    sr: int,
    *,
    models_cache_dir: str = "",
    device: str = "auto",
    on_item: Any = None,
) -> tuple[list[np.ndarray], str]:
    """Load ContentVec ONCE inside VRAMGuard and extract 768-dim features for all slices."""
    if not audios:
        return [], "none"

    contentvec_dir = resolve_contentvec_dir(models_cache_dir)
    total = len(audios)
    if (contentvec_dir / "config.json").is_file() and (
        (contentvec_dir / "pytorch_model.bin").is_file() or (contentvec_dir / "model.safetensors").is_file()
    ):
        try:
            import torch
            from transformers import HubertConfig, HubertModel

            dev = select_device(device)
            use_half = str(dev).startswith("cuda")
            backend = "contentvec_cuda" if use_half else "contentvec_cpu"
            results: list[np.ndarray] = []

            with VRAMGuard("contentvec_768_batch") as guard:
                st_file = contentvec_dir / "model.safetensors"
                if st_file.is_file():
                    model = HubertModel.from_pretrained(str(contentvec_dir), local_files_only=True)
                else:
                    cfg = HubertConfig.from_pretrained(str(contentvec_dir), local_files_only=True)
                    model = HubertModel(cfg)
                    sd = torch.load(str(contentvec_dir / "pytorch_model.bin"), map_location="cpu", weights_only=False)
                    if isinstance(sd, dict) and "state_dict" in sd:
                        sd = sd["state_dict"]
                    model.load_state_dict(sd, strict=False)
                    del sd
                model.eval()
                if use_half:
                    model = model.half()
                model = model.to(dev)
                guard.track(model)

                chunk_samples = 16000 * 30
                gcd = int(np.gcd(sr, 16000)) if sr != 16000 else 1
                with torch.no_grad():
                    for idx, audio in enumerate(audios):
                        mono = np.mean(audio, axis=-1) if audio.ndim > 1 else audio
                        mono = mono.astype(np.float32)
                        if sr != 16000:
                            mono = signal.resample_poly(mono, 16000 // gcd, sr // gcd).astype(np.float32)
                        chunks_out: list[np.ndarray] = []
                        for start in range(0, max(1, len(mono)), chunk_samples):
                            seg = mono[start : start + chunk_samples]
                            if len(seg) < 400:
                                seg = np.pad(seg, (0, 400 - len(seg)))
                            wav_t = torch.from_numpy(seg).unsqueeze(0).to(dev)
                            if use_half:
                                wav_t = wav_t.half()
                            out = model(wav_t, output_hidden_states=False).last_hidden_state
                            chunks_out.append(out.squeeze(0).float().cpu().numpy().astype(np.float32))
                        feats = np.concatenate(chunks_out, axis=0) if chunks_out else np.zeros((1, FEATURE_DIM), dtype=np.float32)
                        results.append(feats)
                        if on_item:
                            on_item(idx, total, backend)
            return results, backend
        except Exception as exc:
            if not _allow_test_fallback():
                raise RuntimeError(f"批量 ContentVec 768维特征提取失败: {exc}") from exc

    if not _allow_test_fallback():
        raise FileNotFoundError(
            f"缺少 ContentVec 768维预训练权重，请先下载至: {contentvec_dir}"
        )

    results = []
    for idx, audio in enumerate(audios):
        feats = _acoustic_768_fallback(audio, sr)
        results.append(feats)
        if on_item:
            on_item(idx, total, "acoustic_768_fallback")
    return results, "acoustic_768_fallback"
