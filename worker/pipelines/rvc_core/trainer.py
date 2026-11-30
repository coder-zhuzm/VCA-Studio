"""RVC v2 (48k/40k) real vocoder training pipeline (Section 4.3).

Implements:
  - 48k/40k dataset slicing verification & preprocessing
  - RMVPE F0 extraction (real `rmvpe.pt` on CUDA/CPU, YIN fallback)
  - 768-dim ContentVec/HuBERT feature extraction + automatic `faiss-cpu` `.index` build
  - Full MIT `SynthesizerTrnMs768NSFsid` + `MultiPeriodDiscriminatorV2` GAN training loop
  - Hardware-adaptive batch_size / fp16 (RTX 2060S 8GB: batch 4, fp16=True; Colab L4 / 4090: batch 14)
  - Validation Mel-loss tracking & overfitting detection (marks best checkpoint)
  - Standard RVC v2 `.pth` checkpoint export + peak CUDA VRAM reporting
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from worker.protocol import write_json_atomic
from worker.vram_guard import VRAMGuard, get_gpu_memory_gb, recommend_rvc_batch_size, select_device
from .f0_rmvpe import compute_vocal_range_profile, extract_f0_rmvpe_batch
from .faiss_index import build_faiss_index
from .features import FEATURE_DIM, extract_768_features_batch

ProgressCallback = Callable[[str, float, str, str], None]


@dataclass
class OverfittingMonitor:
    """Tracks validation Mel loss per checkpoint and detects consecutive degradation."""

    patience: int = 3
    best_epoch: int = 0
    best_loss: float = float("inf")
    worse_streak: int = 0
    overfitting_detected: bool = False
    history: list[dict[str, float]] = field(default_factory=list)

    def record(self, epoch: int, val_mel_loss: float) -> bool:
        self.history.append({"epoch": int(epoch), "val_mel_loss": round(float(val_mel_loss), 5)})
        if val_mel_loss < self.best_loss - 1e-4:
            self.best_loss = float(val_mel_loss)
            self.best_epoch = int(epoch)
            self.worse_streak = 0
            return True
        self.worse_streak += 1
        if self.worse_streak >= self.patience:
            self.overfitting_detected = True
        return False


def resolve_pretrained_paths(
    sample_rate: int,
    models_cache_dir: str = "",
    custom_g: str = "",
    custom_d: str = "",
) -> tuple[Path, Path]:
    sr_tag = "48k" if int(sample_rate) == 48000 else "40k"
    base = Path(models_cache_dir or os.environ.get("VCA_MODELS_CACHE") or (Path.home() / ".cache" / "vca_studio"))
    pre_dir = base.expanduser().resolve() / "rvc_pretrained"
    g_path = Path(custom_g).expanduser().resolve() if custom_g else (pre_dir / f"f0G{sr_tag}.pth")
    d_path = Path(custom_d).expanduser().resolve() if custom_d else (pre_dir / f"f0D{sr_tag}.pth")
    return g_path, d_path


def preprocess_and_index_dataset(
    dataset_dir: Path,
    work_dir: Path,
    *,
    model_name: str,
    sample_rate: int = 48000,
    models_cache_dir: str = "",
    device: str = "auto",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Preprocess cleaned dataset slices -> RMVPE F0 -> 768-dim features -> FAISS `.index`."""
    wav_files = sorted(p for p in Path(dataset_dir).rglob("*.wav") if p.is_file())
    if not wav_files:
        raise FileNotFoundError(f"训练目录中未找到有效 WAV 切片: {dataset_dir}")

    gt_dir = work_dir / "0_gt_wavs"
    f0_dir = work_dir / "2a_f0"
    feat_dir = work_dir / "3_feature768"
    for d in (gt_dir, f0_dir, feat_dir):
        d.mkdir(parents=True, exist_ok=True)

    f0_arrays: list[np.ndarray] = []
    feat_arrays: list[np.ndarray] = []
    f0_backend = "unknown"
    feat_backend = "unknown"

    total = len(wav_files)
    # Prepare 48k/40k ground-truth wavs once
    audios_sr: list[np.ndarray] = []
    for idx, wav_path in enumerate(wav_files):
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != sample_rate:
            gcd = int(np.gcd(sr, sample_rate))
            audio = signal.resample_poly(audio, sample_rate // gcd, sr // gcd).astype(np.float32)
        gt_out = gt_dir / f"{idx:04d}.wav"
        sf.write(str(gt_out), audio, sample_rate, subtype="FLOAT")
        audios_sr.append(audio)

    # Stage 1: Load RMVPE ONCE inside VRAMGuard and batch-extract F0 for all slices
    def _on_f0(idx: int, tot: int, backend: str) -> None:
        if progress_cb and (idx % max(1, tot // 10) == 0 or idx == tot - 1):
            pct = 10.0 + 17.0 * ((idx + 1) / tot)
            progress_cb("rvc_f0", pct, f"提取 RMVPE F0 ({backend}) ({idx + 1}/{tot})...", "info")

    f0_arrays, f0_backend = extract_f0_rmvpe_batch(
        audios_sr,
        sample_rate,
        models_cache_dir=models_cache_dir,
        device=device,
        on_item=_on_f0,
    )
    for idx, f0 in enumerate(f0_arrays):
        np.save(str(f0_dir / f"{idx:04d}.wav.npy"), f0)

    # Stage 2: Load ContentVec ONCE inside VRAMGuard (after RMVPE freed) and batch-extract 768-dim features
    def _on_feat(idx: int, tot: int, backend: str) -> None:
        if progress_cb and (idx % max(1, tot // 10) == 0 or idx == tot - 1):
            pct = 27.0 + 18.0 * ((idx + 1) / tot)
            progress_cb("rvc_features", pct, f"提取 768 维特征 ({backend}) ({idx + 1}/{tot})...", "info")

    feat_arrays, feat_backend = extract_768_features_batch(
        audios_sr,
        sample_rate,
        models_cache_dir=models_cache_dir,
        device=device,
        on_item=_on_feat,
    )
    for idx, feats in enumerate(feat_arrays):
        np.save(str(feat_dir / f"{idx:04d}.npy"), feats)

    sr_tag = "48k" if int(sample_rate) == 48000 else "40k"
    index_path = work_dir / f"added_{model_name}_v2_{sr_tag}.index"
    if progress_cb:
        progress_cb("rvc_faiss", 48.0, "正在使用 faiss-cpu 构建 768 维检索索引...", "info")
    index_info = build_faiss_index(feat_arrays, index_path, expected_dim=FEATURE_DIM)
    profile = compute_vocal_range_profile(f0_arrays)

    return {
        "num_slices": total,
        "gt_dir": str(gt_dir),
        "f0_dir": str(f0_dir),
        "feat_dir": str(feat_dir),
        "f0_backend": f0_backend,
        "feature_backend": feat_backend,
        "index_info": index_info,
        "model_profile": profile,
    }


def _load_pretrained_state(model: Any, ckpt_path: Path) -> tuple[int, int]:
    """Load pretrained RVC v2 generator/discriminator weights (handles raw dict or {'model': ...})."""
    import torch

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        state = raw.get("model") or raw.get("weight") or raw
    else:
        return 0, len(model.state_dict())

    if not isinstance(state, dict):
        return 0, len(model.state_dict())

    model_sd = model.state_dict()
    matched = {k: v for k, v in state.items() if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)}
    if matched:
        model.load_state_dict(matched, strict=False)
    return len(matched), len(model_sd)


def _prepare_training_items(
    gt_dir: Path,
    f0_dir: Path,
    feat_dir: Path,
    *,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    min_frames: int,
) -> list[dict[str, Any]]:
    """Align 48k/40k wav, 100Hz spectrogram, 100Hz F0, and 50Hz->100Hz 768-dim features."""
    import torch
    from .synthesizer import f0_to_coarse, spectrogram_torch

    gt_files = sorted(gt_dir.glob("*.wav"))
    items: list[dict[str, Any]] = []
    for gt_f in gt_files:
        stem = gt_f.stem
        f0_f = f0_dir / f"{stem}.wav.npy"
        feat_f = feat_dir / f"{stem}.npy"
        if not f0_f.is_file() or not feat_f.is_file():
            continue

        wav, sr = sf.read(str(gt_f), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if sr != sample_rate:
            gcd = int(np.gcd(sr, sample_rate))
            wav = signal.resample_poly(wav, sample_rate // gcd, sr // gcd).astype(np.float32)

        min_samples = (min_frames + 2) * hop_length
        if len(wav) < min_samples:
            wav = np.pad(wav, (0, min_samples - len(wav)))

        f0 = np.load(str(f0_f)).astype(np.float32)
        feat_50 = np.load(str(feat_f)).astype(np.float32)
        feat_100 = np.repeat(feat_50, 2, axis=0)  # 50Hz -> 100Hz to align with hop_length=480/400

        wav_t = torch.from_numpy(wav).unsqueeze(0)
        spec_t = spectrogram_torch(wav_t, n_fft, sample_rate, hop_length, win_length, center=False).squeeze(0)
        n_spec = spec_t.shape[1]

        # Align frame lengths cleanly
        n_frames = min(n_spec, max(len(feat_100), min_frames), max(len(f0), min_frames))
        n_frames = max(min_frames, min(n_spec, n_frames))

        if len(feat_100) < n_frames:
            feat_100 = np.pad(feat_100, ((0, n_frames - len(feat_100)), (0, 0)), mode="edge")
        else:
            feat_100 = feat_100[:n_frames]

        if len(f0) < n_frames:
            f0 = np.pad(f0, (0, n_frames - len(f0)), mode="edge")
        else:
            f0 = f0[:n_frames]

        spec_t = spec_t[:, :n_frames].contiguous()
        wav_aligned = wav[: n_frames * hop_length]
        if len(wav_aligned) < n_frames * hop_length:
            wav_aligned = np.pad(wav_aligned, (0, n_frames * hop_length - len(wav_aligned)))

        items.append(
            {
                "phone": torch.from_numpy(feat_100.copy()),
                "pitch": torch.from_numpy(f0_to_coarse(f0)),
                "pitchf": torch.from_numpy(f0.copy()),
                "spec": spec_t,
                "wav": torch.from_numpy(wav_aligned.astype(np.float32)).unsqueeze(0),
                "n_frames": int(n_frames),
            }
        )
    return items


def _collate_batch(
    items: list[dict[str, Any]],
    hop_length: int,
    *,
    max_frames: int = 300,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    import torch

    bsz = len(items)
    spec_ch = items[0]["spec"].shape[0]
    sliced: list[tuple[int, int, dict[str, Any]]] = []
    for it in items:
        nf = it["n_frames"]
        if max_frames > 0 and nf > max_frames:
            st = int(rng.integers(0, nf - max_frames + 1)) if rng is not None else 0
            sliced.append((st, max_frames, it))
        else:
            sliced.append((0, nf, it))

    batch_max = max(length for _, length, _ in sliced)
    phone = torch.zeros(bsz, batch_max, FEATURE_DIM, dtype=torch.float32)
    pitch = torch.zeros(bsz, batch_max, dtype=torch.long)
    pitchf = torch.zeros(bsz, batch_max, dtype=torch.float32)
    spec = torch.zeros(bsz, spec_ch, batch_max, dtype=torch.float32)
    wav = torch.zeros(bsz, 1, batch_max * hop_length, dtype=torch.float32)
    lengths = torch.zeros(bsz, dtype=torch.long)

    for i, (st, nf, it) in enumerate(sliced):
        ed = st + nf
        phone[i, :nf] = it["phone"][st:ed]
        pitch[i, :nf] = it["pitch"][st:ed]
        pitchf[i, :nf] = it["pitchf"][st:ed]
        spec[i, :, :nf] = it["spec"][:, st:ed]
        wav[i, :, : nf * hop_length] = it["wav"][:, st * hop_length : ed * hop_length]
        lengths[i] = nf

    return {
        "phone": phone,
        "pitch": pitch,
        "pitchf": pitchf,
        "spec": spec,
        "wav": wav,
        "lengths": lengths,
        "sid": torch.zeros(bsz, dtype=torch.long),
    }


def run_rvc_train_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute real RVC v2 (48k/40k) SynthesizerTrnMs768NSFsid + MPD training with VRAMGuard."""
    dataset_dir = Path(str(payload["dataset_dir"])).expanduser().resolve()
    output_dir = Path(str(payload.get("output_dir") or payload.get("work_dir", "."))).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = str(payload.get("model_name") or "vca_model").strip()
    sample_rate = int(payload.get("sample_rate") or 48000)
    if sample_rate not in (48000, 40000):
        raise ValueError(f"RVC v2 仅支持 48000 或 40000 采样率，收到: {sample_rate}")

    epochs = int(payload.get("epochs") or 250)
    save_every = int(payload.get("save_every_epoch") or 25)
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = select_device(str(payload.get("device") or "auto"))

    vram_gb = get_gpu_memory_gb()
    auto_batch, auto_fp16 = recommend_rvc_batch_size(vram_gb)
    batch_size = int(payload.get("batch_size") or auto_batch)
    use_fp16 = bool(payload.get("fp16", auto_fp16)) and str(device).startswith("cuda")

    if progress_cb:
        progress_cb(
            "rvc_init",
            5.0,
            f"RVC v2 ({sample_rate // 1000}k) 训练初始化 | 设备={device} | VRAM={vram_gb:.1f}GB | batch_size={batch_size} | fp16={use_fp16}",
            "info",
        )

    prep = preprocess_and_index_dataset(
        dataset_dir,
        output_dir,
        model_name=model_name,
        sample_rate=sample_rate,
        models_cache_dir=models_cache_dir,
        device=device,
        progress_cb=progress_cb,
    )

    profile = payload.get("model_profile") or prep["model_profile"]
    profile_path = output_dir / "model_profile.json"
    write_json_atomic(profile_path, profile)

    g_path, d_path = resolve_pretrained_paths(
        sample_rate,
        models_cache_dir=models_cache_dir,
        custom_g=str(payload.get("pretrained_g_path") or ""),
        custom_d=str(payload.get("pretrained_d_path") or ""),
    )

    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            "RVC v2 模型训练需要 PyTorch 环境（当前环境未安装 torch）。"
            f"已完成数据预处理与 FAISS 索引构建：{prep['index_info']['index_path']}。"
            "请切换至 Colab L4 / AutoDL 4090 或 Windows RTX 2060S Worker 环境继续训练。"
        ) from exc

    if not g_path.is_file() or not d_path.is_file():
        raise FileNotFoundError(
            f"缺少 RVC v2 预训练底模权重：\n"
            f"  - Generator: {g_path} ({'存在' if g_path.is_file() else '缺失'})\n"
            f"  - Discriminator: {d_path} ({'存在' if d_path.is_file() else '缺失'})\n"
            "可运行 `python -m worker.cli download-models` 一键下载官方 f0G48k.pth / f0D48k.pth，"
            "或通过 pretrained_g_path / pretrained_d_path 指定本地路径。"
        )

    from .synthesizer import (
        MultiPeriodDiscriminatorV2,
        build_rvc_v2_generator,
        discriminator_loss,
        extract_rvc_inference_checkpoint,
        feature_loss,
        generator_loss,
        kl_loss,
        mel_spectrogram_torch,
        rvc_v2_config_for_sr,
        slice_segments,
        spec_to_mel_torch,
    )

    cfg = rvc_v2_config_for_sr(sample_rate)
    hop_length = int(cfg["hop_length"])
    seg_frames = int(cfg["segment_size"])
    seg_samples = seg_frames * hop_length

    items = _prepare_training_items(
        Path(prep["gt_dir"]),
        Path(prep["f0_dir"]),
        Path(prep["feat_dir"]),
        sample_rate=sample_rate,
        n_fft=int(cfg["n_fft"]),
        hop_length=hop_length,
        win_length=int(cfg["win_length"]),
        min_frames=seg_frames + 2,
    )
    if not items:
        raise RuntimeError("预处理后未得到有效训练样本。")

    split = max(1, int(len(items) * 0.9)) if len(items) > 1 else 1
    train_items = items[:split]
    val_items = items[split:] if split < len(items) else items[:1]

    monitor = OverfittingMonitor(patience=3)
    best_ckpt = output_dir / f"{model_name}_best.pth"
    latest_ckpt = output_dir / f"{model_name}.pth"
    peak_vram_gb = 0.0
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()

    with VRAMGuard("rvc_v2_train") as guard:
        if is_cuda:
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            torch.cuda.reset_peak_memory_stats()

        net_g = build_rvc_v2_generator(cfg["model_config"]).to(device)
        net_d = MultiPeriodDiscriminatorV2(use_spectral_norm=False).to(device)
        guard.track(net_g)
        guard.track(net_d)

        g_matched, g_total = _load_pretrained_state(net_g, g_path)
        d_matched, d_total = _load_pretrained_state(net_d, d_path)
        if progress_cb:
            progress_cb(
                "rvc_pretrained",
                50.0,
                f"已加载 RVC v2 预训练底模 | G={g_matched}/{g_total} 权重匹配 | D={d_matched}/{d_total} 权重匹配",
                "info",
            )

        optim_g = torch.optim.AdamW(net_g.parameters(), lr=1e-4, betas=(0.8, 0.99), eps=1e-9)
        optim_d = torch.optim.AdamW(net_d.parameters(), lr=1e-4, betas=(0.8, 0.99), eps=1e-9)
        scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999875)
        scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999875)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        rng = np.random.default_rng(42)
        c_mel = 45.0
        c_kl = 1.0

        for epoch in range(1, epochs + 1):
            net_g.train()
            net_d.train()
            order = rng.permutation(len(train_items))
            did_step = False

            for start in range(0, len(order), max(1, batch_size)):
                batch_idx = order[start : start + max(1, batch_size)]
                batch = _collate_batch([train_items[int(i)] for i in batch_idx], hop_length, max_frames=300, rng=rng)
                phone = batch["phone"].to(device, non_blocking=True)
                pitch = batch["pitch"].to(device, non_blocking=True)
                pitchf = batch["pitchf"].to(device, non_blocking=True)
                spec = batch["spec"].to(device, non_blocking=True)
                wav = batch["wav"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)
                sid = batch["sid"].to(device, non_blocking=True)

                # Forward Generator
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    y_hat, ids_slice, z_mask, (_, z_p, m_p, logs_p, _, logs_q) = net_g(
                        phone, lengths, pitch, pitchf, spec, lengths, sid
                    )
                    mel = spec_to_mel_torch(
                        spec, cfg["n_fft"], cfg["n_mel_channels"], sample_rate, cfg["mel_fmin"], cfg["mel_fmax"]
                    )
                    y_mel = slice_segments(mel, ids_slice, seg_frames)
                    y_hat_mel = mel_spectrogram_torch(
                        y_hat.float().squeeze(1),
                        cfg["n_fft"],
                        cfg["n_mel_channels"],
                        sample_rate,
                        hop_length,
                        cfg["win_length"],
                        cfg["mel_fmin"],
                        cfg["mel_fmax"],
                    )
                    y = slice_segments(wav, ids_slice * hop_length, seg_samples)
                    # Discriminator step
                    y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
                    loss_disc = discriminator_loss(y_d_hat_r, y_d_hat_g)

                optim_d.zero_grad(set_to_none=True)
                scaler.scale(loss_disc).backward()
                scaler.unscale_(optim_d)
                torch.nn.utils.clip_grad_norm_(net_d.parameters(), max_norm=10.0)
                scaler.step(optim_d)

                # Generator step
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
                    loss_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * c_mel
                    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * c_kl
                    loss_fm = feature_loss(fmap_r, fmap_g)
                    loss_gen = generator_loss(y_d_hat_g)
                    loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl

                optim_g.zero_grad(set_to_none=True)
                scaler.scale(loss_gen_all).backward()
                scaler.unscale_(optim_g)
                torch.nn.utils.clip_grad_norm_(net_g.parameters(), max_norm=10.0)
                scale_before = scaler.get_scale() if use_fp16 else 1.0
                scaler.step(optim_g)
                scaler.update()
                if (not use_fp16) or (scaler.get_scale() >= scale_before):
                    did_step = True

            if did_step:
                scheduler_g.step()
                scheduler_d.step()

            if epoch % save_every == 0 or epoch == epochs:
                net_g.eval()
                val_losses: list[float] = []
                with torch.no_grad():
                    for vi in range(0, len(val_items), max(1, batch_size)):
                        vbatch = _collate_batch(val_items[vi : vi + max(1, batch_size)], hop_length)
                        vphone = vbatch["phone"].to(device)
                        vpitch = vbatch["pitch"].to(device)
                        vpitchf = vbatch["pitchf"].to(device)
                        vspec = vbatch["spec"].to(device)
                        vlen = vbatch["lengths"].to(device)
                        vsid = vbatch["sid"].to(device)
                        with torch.amp.autocast("cuda", enabled=use_fp16):
                            vy_hat, vids_slice, _, _ = net_g(vphone, vlen, vpitch, vpitchf, vspec, vlen, vsid)
                            vmel = spec_to_mel_torch(
                                vspec, cfg["n_fft"], cfg["n_mel_channels"], sample_rate, cfg["mel_fmin"], cfg["mel_fmax"]
                            )
                            vy_mel = slice_segments(vmel, vids_slice, seg_frames)
                            vy_hat_mel = mel_spectrogram_torch(
                                vy_hat.float().squeeze(1),
                                cfg["n_fft"],
                                cfg["n_mel_channels"],
                                sample_rate,
                                hop_length,
                                cfg["win_length"],
                                cfg["mel_fmin"],
                                cfg["mel_fmax"],
                            )
                            val_losses.append(float(F.l1_loss(vy_mel.float(), vy_hat_mel.float()).item()))

                val_loss = float(np.mean(val_losses)) if val_losses else 0.0
                is_best = monitor.record(epoch, val_loss)
                if is_cuda:
                    peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated() / (1024.0**3))

                ckpt_payload = extract_rvc_inference_checkpoint(
                    net_g,
                    sample_rate=sample_rate,
                    epoch=epoch,
                    val_mel_loss=val_loss,
                    model_profile=profile,
                    fp16=use_fp16,
                )
                torch.save(ckpt_payload, str(latest_ckpt))
                if is_best:
                    torch.save(ckpt_payload, str(best_ckpt))

                if progress_cb:
                    pct = 50.0 + 48.0 * (epoch / epochs)
                    note = " [发现过拟合趋势，已保留最佳轮次]" if monitor.overfitting_detected else ""
                    vram_str = f" | peak_vram={peak_vram_gb:.2f}GB" if is_cuda else ""
                    progress_cb(
                        "rvc_train",
                        pct,
                        f"Epoch {epoch}/{epochs} | val_mel_loss={val_loss:.4f} | best_epoch={monitor.best_epoch}{vram_str}{note}",
                        "info",
                    )

    chosen_ckpt = best_ckpt if best_ckpt.is_file() else latest_ckpt

    # Red Line #10: Auto-clean bulky intermediate training caches after training finishes
    import shutil

    for cache_name in ("0_gt_wavs", "2a_f0", "3_feature768"):
        shutil.rmtree(output_dir / cache_name, ignore_errors=True)

    return {
        "checkpoint_path": str(chosen_ckpt),
        "latest_checkpoint_path": str(latest_ckpt),
        "index_path": prep["index_info"]["index_path"],
        "model_profile_path": str(profile_path),
        "model_profile": profile,
        "sample_rate": sample_rate,
        "batch_size": batch_size,
        "fp16": use_fp16,
        "device": device,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "f0_backend": prep["f0_backend"],
        "feature_backend": prep["feature_backend"],
        "best_epoch": monitor.best_epoch,
        "best_val_mel_loss": monitor.best_loss,
        "overfitting_detected": monitor.overfitting_detected,
        "history": monitor.history,
    }
