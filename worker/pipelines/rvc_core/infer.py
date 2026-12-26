"""RVC v2 (48k/40k) real SynthesizerTrnMs768NSFsid inference pipeline (Section 4.3).

Features:
  - Real `RMVPE` F0 extraction + `ContentVec/HuBERT` 768-dim feature extraction
  - Verified `faiss-cpu` 768-dim `.index` retrieval (Red Line #5)
  - Official RVC v2 `protect` unvoiced/voiceless feature blending before synthesis
  - Chunked overlap-add `SynthesizerTrnMs768NSFsid.infer(...)` with `fp16` + `VRAMGuard`
  - Source RMS envelope matching (`rms_mix_rate=0.80`) & peak CUDA VRAM telemetry
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from worker.vram_guard import VRAMGuard, select_device
from .f0_rmvpe import extract_f0_rmvpe
from .faiss_index import retrieve_with_faiss_index
from .features import FEATURE_DIM, extract_768_features
from .timeline import TimelineError, align_conditioning, finish_synthesis, protect_blend as _apply_protect_blend

ProgressCallback = Callable[[str, float, str, str], None]


def _allow_test_fallback() -> bool:
    return os.environ.get("VCA_ALLOW_TEST_FALLBACK", "").strip().lower() in {"1", "true", "yes"}


def _parse_rvc_sr(sr_raw: Any, config_list: Any) -> int:
    if isinstance(config_list, list) and len(config_list) >= 18:
        try:
            cfg_sr = int(config_list[-1])
            if cfg_sr in {32000, 40000, 48000}:
                return cfg_sr
        except (TypeError, ValueError):
            pass
    if isinstance(sr_raw, str):
        s = sr_raw.strip().lower()
        if "48" in s:
            return 48000
        if "40" in s:
            return 40000
        if "32" in s:
            return 32000
        if s.isdigit():
            val = int(s)
            if val in {32000, 40000, 48000}:
                return val
    elif isinstance(sr_raw, (int, float)):
        val = int(sr_raw)
        if val in {32000, 40000, 48000}:
            return val
    raise ValueError(f"无法识别 RVC v2 模型采样率（仅支持 32k/40k/48k），收到: sr={sr_raw!r}")


def _validate_rvc_v2_ckpt(ckpt: Any) -> tuple[dict[str, Any], list[Any], int, int]:
    if not isinstance(ckpt, dict):
        raise ValueError("RVC 权重文件格式无效：顶层结构不是字典。")
    state = ckpt.get("weight") or ckpt.get("model")
    if not isinstance(state, dict) or not state:
        raise ValueError("RVC 权重文件缺少 'weight'/'model' 参数字典。")
    ver = str(ckpt.get("version") or "").strip().lower()
    if ver == "v1":
        raise ValueError("不支持 RVC v1 (256维) 模型，请使用 RVC v2 (768维) 权重。")
    emb = state.get("enc_p.emb_phone.weight")
    if emb is not None and hasattr(emb, "shape") and len(emb.shape) == 2 and int(emb.shape[1]) != FEATURE_DIM:
        raise ValueError(
            f"RVC 模型声学特征维度为 {int(emb.shape[1])}（疑为 RVC v1），当前引擎仅支持 RVC v2 ({FEATURE_DIM} 维)。"
        )
    if "f0" in ckpt and int(ckpt["f0"]) == 0:
        raise ValueError("不支持无音高 (f0=0) 的 RVC 模型，请使用带音高预测 (f0=1) 的歌唱模型。")

    from .synthesizer import rvc_v2_config_for_sr

    config_list = ckpt.get("config")
    model_sr = _parse_rvc_sr(ckpt.get("sr"), config_list)
    if not isinstance(config_list, list) or len(config_list) < 18:
        config_list = rvc_v2_config_for_sr(model_sr)["model_config"]
    upsample_rates = config_list[12] if len(config_list) > 12 and isinstance(config_list[12], (list, tuple)) else None
    hop_length = int(math.prod(upsample_rates)) if upsample_rates else (model_sr // 100)
    return state, list(config_list), model_sr, hop_length


def match_rms_envelope(
    source: np.ndarray,
    target: np.ndarray,
    sr: int,
    rms_mix_rate: float = 0.80,
) -> np.ndarray:
    """Blend source vocal RMS envelope into synthesized output (default rms_mix_rate=0.80)."""
    rate = float(np.clip(rms_mix_rate, 0.0, 1.0))
    if rate >= 0.999:
        return target.astype(np.float32)

    n = min(len(source), len(target))
    win = min(n, max(64, int(sr * 0.04)))
    kernel = np.ones(win, dtype=np.float32) / win
    src_rms = np.sqrt(np.convolve(source[:n] ** 2, kernel, mode="same") + 1e-8)
    tgt_rms = np.sqrt(np.convolve(target[:n] ** 2, kernel, mode="same") + 1e-8)
    scale = np.power(src_rms / np.maximum(tgt_rms, 1e-5), 1.0 - rate)
    scale = np.clip(scale, 0.25, 4.0)
    out = target.copy().astype(np.float32)
    out[:n] *= scale
    return out


def align_resampled_phrase_length(
    wav: np.ndarray,
    *,
    src_sr: int,
    target_sr: int,
    start_sec: float,
    end_sec: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """Resample 40k/48k/32k audio to `target_sr` and align to exact phrase head/tail samples."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1).astype(np.float32)
    s_sr = int(src_sr)
    t_sr = int(target_sr)
    if s_sr > 0 and t_sr > 0 and s_sr != t_sr and arr.size > 0:
        gcd = int(np.gcd(s_sr, t_sr))
        arr = signal.resample_poly(arr, t_sr // gcd, s_sr // gcd).astype(np.float32)

    start_sample = max(0, int(round(max(0.0, float(start_sec)) * t_sr)))
    end_sample = max(start_sample + 1, int(round(max(float(start_sec), float(end_sec)) * t_sr)))
    target_len = end_sample - start_sample

    # Compatibility helper for callers already supplying phrase-local audio.
    # A partial 10 ms synthesis tick may be trimmed; at most one sample may
    # be missing due to independent timestamp rounding, never a whole lost span.
    if not arr.size or len(arr) < target_len - 1 or len(arr) - target_len >= (t_sr + 99) // 100:
        raise TimelineError(f"phrase duration mismatch: expected {target_len} samples, got {len(arr)}")
    if len(arr) > target_len:
        arr = arr[:target_len]
    elif len(arr) < target_len:
        arr = np.pad(arr, (0, target_len - len(arr)), mode="edge").astype(np.float32)

    return arr.astype(np.float32), {
        "sr": t_sr,
        "start_sample": start_sample,
        "end_sample_exclusive": end_sample,
        "frames": target_len,
    }


def _synthesize_with_rvc_v2_net(
    ckpt: dict[str, Any],
    feats_100: np.ndarray,
    f0_100: np.ndarray,
    *,
    device: str,
    use_fp16: bool,
    sid: int = 0,
) -> tuple[np.ndarray, int, float]:
    """Run real `SynthesizerTrnMs768NSFsid.infer` in memory-safe overlapping chunks."""
    import torch
    from .synthesizer import build_rvc_v2_generator, f0_to_coarse, rvc_v2_config_for_sr

    state, config_list, model_sr, hop_length = _validate_rvc_v2_ckpt(ckpt)
    n_frames = len(feats_100)
    if (feats_100.ndim != 2 or feats_100.shape[1] != FEATURE_DIM or
            f0_100.shape != (n_frames,) or n_frames < 4):
        raise ValueError(f"RVC synthesis expects aligned 100 Hz inputs (>=4 frames), got {feats_100.shape}, {f0_100.shape}")
    if hop_length * 100 != model_sr:
        raise ValueError(f"RVC synthesis hop {hop_length} incompatible with {model_sr} Hz at 100 frames/s")
    if not np.all(np.isfinite(f0_100)) or np.any(f0_100 < 0):
        raise ValueError("RVC synthesis requires finite, non-negative F0")
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    peak_vram_gb = 0.0

    with VRAMGuard("rvc_v2_infer_net") as guard:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        net_g = build_rvc_v2_generator(config_list)
        net_g.load_state_dict(state, strict=False)
        net_g.eval()
        if use_fp16 and is_cuda:
            net_g = net_g.half()
        net_g = net_g.to(device)
        guard.track(net_g)

        pitch_coarse = f0_to_coarse(f0_100)

        # Chunk by 1200 frames (12s) with 100 frames (1s) overlap to keep 2060S VRAM < 2GB
        chunk_frames = 1200
        overlap_frames = 100
        step_frames = chunk_frames - overlap_frames

        out_total_samples = n_frames * hop_length
        out_buf = np.zeros(out_total_samples, dtype=np.float32)
        win_buf = np.zeros(out_total_samples, dtype=np.float32)
        sid_t = torch.tensor([int(sid)], dtype=torch.long, device=device)

        # NSF integrates F0 to form its carrier. Restarting at zero for every
        # 11 s step can put adjacent chunks half a cycle apart. Advance by the
        # *step*, not the chunk length; unvoiced zero-Hz frames add no cycles.
        phase_origin_cycles = 0.0
        with torch.no_grad():
            for start in range(0, n_frames, step_frames):
                if start:
                    step_cycles = f0_100[start-step_frames:start].sum(dtype=np.float64) * hop_length / model_sr
                    phase_origin_cycles = float((phase_origin_cycles + step_cycles) % 1.0)
                end = min(n_frames, start + chunk_frames)
                sub_f = feats_100[start:end]
                sub_p = pitch_coarse[start:end]
                sub_pf = f0_100[start:end]
                nf = end - start
                phone_t = torch.from_numpy(sub_f).unsqueeze(0).to(device)
                if use_fp16 and is_cuda:
                    phone_t = phone_t.half()
                else:
                    phone_t = phone_t.float()
                lengths_t = torch.tensor([nf], dtype=torch.long, device=device)
                pitch_t = torch.from_numpy(sub_p).unsqueeze(0).to(device)
                pitchf_t = torch.from_numpy(sub_pf).unsqueeze(0).to(device).float()

                audio_t, _, _ = net_g.infer(
                    phone_t, lengths_t, pitch_t, pitchf_t, sid_t, phase_origin_cycles=phase_origin_cycles
                )
                if tuple(audio_t.shape) != (1, 1, nf * hop_length):
                    raise ValueError(f"RVC chunk at frame {start} expected {nf * hop_length} mono samples, got {tuple(audio_t.shape)}")
                chunk_wav = audio_t[0, 0].float().cpu().numpy()

                s_pos = start * hop_length
                e_pos = end * hop_length
                seg_len = e_pos - s_pos
                w = np.ones(seg_len, dtype=np.float32)
                fade = min(overlap_frames * hop_length // 2, seg_len // 4)
                if start > 0 and fade > 1:
                    w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if end < n_frames and fade > 1:
                    w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

                out_buf[s_pos:e_pos] += chunk_wav[:seg_len] * w
                win_buf[s_pos:e_pos] += w
                if end >= n_frames:
                    break

        if is_cuda:
            peak_vram_gb = torch.cuda.max_memory_allocated() / (1024.0**3)

    synthesized = out_buf / np.maximum(win_buf, 1e-6)
    return synthesized.astype(np.float32), model_sr, peak_vram_gb


def describe_rvc_backend(device: str, use_fp16: bool) -> dict[str, str]:
    """Return canonical RVC v2 inference device, precision, and backend identifier."""
    dev_str = str(device or "cpu").strip().lower()
    is_cuda = dev_str.startswith("cuda")
    precision = "fp16" if (is_cuda and bool(use_fp16)) else "fp32"
    dev_tag = "cuda" if is_cuda else ("mps" if dev_str.startswith("mps") else "cpu")
    return {
        "device": dev_str,
        "precision": precision,
        "backend": f"rvc_v2_nsf_hifigan_{dev_tag}_{precision}",
    }


def run_rvc_infer_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run RVC v2 48k voice conversion with RMVPE + ContentVec 768-dim + FAISS + NSF-HiFiGAN."""
    started = time.perf_counter()
    input_path = Path(str(payload["input_path"])).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"RVC 推理输入音频不存在: {input_path}")

    output_path = Path(
        str(payload.get("output_path") or (Path(payload.get("work_dir", ".")) / "rvc_output_48k.wav"))
    ).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(str(payload.get("checkpoint_path") or "")).expanduser()
    index_path_raw = str(payload.get("index_path") or "").strip()
    f0_up_key = float(payload.get("f0_up_key") or 0.0)
    index_rate = float(payload.get("index_rate", 0.70))
    protect = float(payload.get("protect", 0.33))
    filter_radius = int(payload.get("filter_radius", 3))
    rms_mix_rate = float(payload.get("rms_mix_rate", 0.80))
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = select_device(str(payload.get("device") or "auto"))
    target_sr = int(payload.get("sample_rate") or 48000)
    use_fp16 = bool(payload.get("fp16", True)) and str(device).startswith("cuda")

    if progress_cb:
        progress_cb("rvc_load", 10.0, "加载人声干声并统一采样率至 48kHz...", "info")

    audio, sr = sf.read(str(input_path), dtype="float32")
    native_samples, native_sr = len(audio), int(sr)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        audio = signal.resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)
        sr = target_sr

    # Official RVC 5th-order 48Hz high-pass filter to remove sub-bass rumble/DC offset
    if len(audio) > 64:
        sos_hp = signal.butter(5, 48.0, btype="highpass", fs=sr, output="sos")
        audio = signal.sosfilt(sos_hp, audio).astype(np.float32)

    if progress_cb:
        progress_cb("rvc_f0", 30.0, f"RMVPE 提取音高 (升降调={f0_up_key:+.1f}, filter_radius={filter_radius})...", "info")
    f0, f0_backend = extract_f0_rmvpe(
        audio,
        sr,
        models_cache_dir=models_cache_dir,
        device=device,
        f0_up_key=f0_up_key,
        filter_radius=filter_radius,
    )

    if progress_cb:
        progress_cb("rvc_features", 50.0, "提取 768 维声学特征...", "info")
    feature_info: dict = {}
    orig_feats_50, feat_backend = extract_768_features(audio, sr, models_cache_dir=models_cache_dir, device=device, timeline_meta=feature_info)

    feats_50 = orig_feats_50
    faiss_meta: dict[str, Any] = {"applied": False}
    if index_path_raw:
        def _log(msg: str) -> None:
            if progress_cb:
                progress_cb("rvc_faiss", 65.0, msg, "info")

        feats_50, faiss_meta = retrieve_with_faiss_index(
            orig_feats_50,
            index_path_raw,
            index_rate=index_rate,
            k=8,
            expected_dim=FEATURE_DIM,
            log_fn=_log,
        )

    if not str(checkpoint_path) or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"RVC v2 模型权重文件不存在: {checkpoint_path}。请先完成模型训练或导入有效的 .pth 权重。"
        )

    if progress_cb:
        progress_cb("rvc_synth", 80.0, f"执行 RVC v2 ({target_sr // 1000}k) 声码器推理合成...", "info")

    feats_100, f0_100, timeline = align_conditioning(
        orig_feats_50, feats_50, f0, source_samples=len(audio), source_sr=sr, protect=protect,
        feature_backend=feat_backend, f0_backend=f0_backend, feature_info=feature_info,
    )
    timeline.update(input_samples=native_samples, input_sr=native_sr)

    rvc_meta = describe_rvc_backend(device, use_fp16)
    synth_backend = "pitch_shift_fallback"
    peak_vram_gb = 0.0
    synthesized: np.ndarray | None = None

    try:
        import torch

        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        synthesized, model_sr, peak_vram_gb = _synthesize_with_rvc_v2_net(
            ckpt,
            feats_100,
            f0_100,
            device=device,
            use_fp16=use_fp16,
            sid=int(payload.get("sid") or 0),
        )
        synthesized = finish_synthesis(synthesized, model_sr, timeline)
        synth_backend = "rvc_v2_nsf_hifigan"
    except TimelineError:
        raise
    except Exception as exc:
        if not _allow_test_fallback():
            raise RuntimeError(f"RVC v2 声码器推理失败 ({checkpoint_path.name}): {exc}") from exc
        synthesized = None

    if synthesized is None:
        from worker.pipelines.auto_mix import pitch_shift_audio

        stereo = np.stack([audio, audio], axis=0)
        synthesized = pitch_shift_audio(stereo, sr, f0_up_key)[0]

    if len(synthesized) != len(audio):
        raise TimelineError(f"RVC output/source lengths differ: {len(synthesized)} vs {len(audio)}")
    synthesized = match_rms_envelope(audio, synthesized, sr, rms_mix_rate=rms_mix_rate)

    peak = float(np.max(np.abs(synthesized)) + 1e-9)
    if peak > 0.98:
        synthesized = (synthesized / peak * 0.98).astype(np.float32)

    sf.write(str(output_path), synthesized, sr, subtype="PCM_16")

    rvc_backend_detail = rvc_meta["backend"] if synth_backend == "rvc_v2_nsf_hifigan" else synth_backend
    if progress_cb:
        vram_note = f" | peak_vram={peak_vram_gb:.2f}GB" if peak_vram_gb > 0 else ""
        progress_cb("rvc_done", 100.0, f"RVC v2 ({sr // 1000}k) 推理完成 [{rvc_backend_detail}]{vram_note}", "info")

    return {
        "output_path": str(output_path),
        "sample_rate": sr,
        "synth_backend": synth_backend,
        "rvc_backend": rvc_backend_detail,
        "rvc_device": rvc_meta["device"],
        "rvc_precision": rvc_meta["precision"],
        "f0_backend": f0_backend,
        "feature_backend": feat_backend,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "faiss": faiss_meta,
        "timeline": timeline,
        "elapsed_sec": round(time.perf_counter() - started, 6),
        "params": {
            "f0_up_key": f0_up_key,
            "index_rate": index_rate,
            "protect": protect,
            "filter_radius": filter_radius,
            "rms_mix_rate": rms_mix_rate,
        },
    }
