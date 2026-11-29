"""Tests for full MIT RVC v2 (48k) vocoder training/inference, RMVPE E2E, and Chinese Windows paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")


def _make_vocal_wav(path: Path, freq_hz: float = 261.63, duration_sec: float = 1.2, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # Harmonic vocal-like tone with mild vibrato
    vib = 1.0 + 0.015 * np.sin(2.0 * np.pi * 5.5 * t)
    phase = 2.0 * np.pi * np.cumsum(freq_hz * vib) / sr
    wave = (0.28 * np.sin(phase) + 0.12 * np.sin(2.0 * phase) + 0.06 * np.sin(3.0 * phase)).astype(np.float32)
    sf.write(str(path), wave, sr, subtype="FLOAT")
    return path


def test_rmvpe_e2e_architecture_forward() -> None:
    from worker.pipelines.rvc_core.rmvpe_model import E2E, MelSpectrogram

    mel_ext = MelSpectrogram()
    wav = torch.randn(1, 16000)
    mel = mel_ext(wav)
    assert mel.shape[0] == 1 and mel.shape[1] == 128

    # Pad to multiple of 32 frames
    n_pad = 32 * ((mel.shape[-1] - 1) // 32 + 1) - mel.shape[-1]
    mel_padded = torch.nn.functional.pad(mel, (0, n_pad))
    model = E2E().eval()
    with torch.no_grad():
        out = model(mel_padded)
    assert out.shape == (1, mel_padded.shape[-1], 360)


def test_rvc_v2_48k_train_and_infer_end_to_end_chinese_path(tmp_path: Path) -> None:
    from worker.pipelines.rvc_core.infer import run_rvc_infer_pipeline
    from worker.pipelines.rvc_core.synthesizer import (
        MultiPeriodDiscriminatorV2,
        build_rvc_v2_generator,
        rvc_v2_config_for_sr,
    )
    from worker.pipelines.rvc_core.trainer import run_rvc_train_pipeline

    # Red Line #6: verify Chinese + space paths work cleanly on Windows
    cn_dir = tmp_path / "测试歌手 2060S"
    ds_dir = cn_dir / "干声 切片"
    _make_vocal_wav(ds_dir / "低音 片段1.wav", freq_hz=220.0, duration_sec=0.8)
    _make_vocal_wav(ds_dir / "中音 片段2.wav", freq_hz=330.0, duration_sec=0.8)
    _make_vocal_wav(ds_dir / "高音 片段3.wav", freq_hz=440.0, duration_sec=0.8)

    # Create valid initialized RVC v2 48k pretrained G/D checkpoints locally for fast offline test
    cfg = rvc_v2_config_for_sr(48000)
    pre_dir = cn_dir / "预训练 底模"
    pre_dir.mkdir(parents=True, exist_ok=True)
    g_pre = pre_dir / "f0G48k.pth"
    d_pre = pre_dir / "f0D48k.pth"
    torch.save({"model": build_rvc_v2_generator(cfg["model_config"]).state_dict()}, str(g_pre))
    torch.save({"model": MultiPeriodDiscriminatorV2().state_dict()}, str(d_pre))

    out_dir = cn_dir / "模型 输出"
    train_logs: list[str] = []
    train_res = run_rvc_train_pipeline(
        {
            "dataset_dir": str(ds_dir),
            "output_dir": str(out_dir),
            "model_name": "测试歌手48k",
            "sample_rate": 48000,
            "epochs": 2,
            "save_every_epoch": 1,
            "batch_size": 2,
            "pretrained_g_path": str(g_pre),
            "pretrained_d_path": str(d_pre),
        },
        progress_cb=lambda stage, pct, msg, lvl: train_logs.append(f"[{stage}] {msg}"),
    )

    ckpt_path = Path(train_res["checkpoint_path"])
    index_path = Path(train_res["index_path"])
    assert ckpt_path.is_file()
    assert index_path.is_file()
    assert train_res["sample_rate"] == 48000
    assert train_res["best_epoch"] >= 1
    if torch.cuda.is_available():
        # Red Line #1: RTX 2060S 8GB peak VRAM must stay well below 5.5GB
        assert train_res["peak_vram_gb"] < 5.5

    # Run real RVC v2 inference with FAISS dim=768 verification
    infer_in = _make_vocal_wav(cn_dir / "待转换 干声.wav", freq_hz=293.66, duration_sec=0.8)
    infer_out = cn_dir / "推理 成品48k.wav"
    infer_logs: list[str] = []
    infer_res = run_rvc_infer_pipeline(
        {
            "input_path": str(infer_in),
            "output_path": str(infer_out),
            "checkpoint_path": str(ckpt_path),
            "index_path": str(index_path),
            "f0_up_key": 2.0,
            "index_rate": 0.70,
            "protect": 0.33,
            "rms_mix_rate": 0.80,
            "sample_rate": 48000,
        },
        progress_cb=lambda stage, pct, msg, lvl: infer_logs.append(msg),
    )

    assert infer_out.is_file()
    assert infer_res["synth_backend"] == "rvc_v2_nsf_hifigan"
    assert infer_res["faiss"]["applied"] is True
    assert infer_res["faiss"]["dim"] == 768
    assert any("dim=768" in line for line in infer_logs), f"Missing FAISS dim=768 log: {infer_logs}"
    wav_out, sr_out = sf.read(str(infer_out), dtype="float32")
    assert sr_out == 48000
    assert len(wav_out) > 16000
    assert np.isfinite(wav_out).all()


def test_model_downloader_skip_existing(tmp_path: Path) -> None:
    from worker.pipelines.rvc_core.model_downloader import MODEL_SPECS, download_rvc_base_models

    # Create dummy config file >= min_bytes to verify skip logic without network
    cfg_file = tmp_path / MODEL_SPECS["contentvec_config"]["rel_path"]
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text('{"model_type": "hubert", "hidden_size": 768}' + " " * 220, encoding="utf-8")

    logs: list[str] = []
    res = download_rvc_base_models(str(tmp_path), keys=["contentvec_config"], log_fn=logs.append)
    assert Path(res["files"]["contentvec_config"]) == cfg_file.resolve()
    assert any("[SKIP]" in line for line in logs)
