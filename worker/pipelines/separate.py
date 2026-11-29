"""Three-stage high-fidelity vocal separation pipeline (Section 4.1).

Strictly loads ONE model at a time and releases VRAM inside `finally` after every stage
to guarantee peak VRAM < 5.5 GB on RTX 2060S (8GB):
  Stage 1: BS-Roformer / Mel-Band-Roformer -> vocals_all.wav + instrumental.wav
  Stage 2: Mel-Band-Roformer Karaoke       -> lead_raw.wav + backing_harmonies.wav
  Stage 3: Mel-Band-Roformer DeReverb      -> lead_dry.wav
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable

from worker.vram_guard import VRAMGuard, release_vram

ProgressCallback = Callable[[str, float, str, str], None]

DEFAULT_MODELS = {
    "main_vocal": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "main_vocal_fallback": "mel_band_roformer_kim_ft_unwa.ckpt",
    "karaoke": "mel_band_roformer_karaoke_aufr33_viperx.ckpt",
    "dereverb": "dereverb_mel_band_roformer_anvuew.ckpt",
    "dereverb_fallback": "UVR-DeEcho-DeReverb.pth",
}


def _resolve_model_dir(payload: dict[str, Any]) -> Path:
    cache_root = payload.get("models_cache_dir") or os.environ.get("VCA_MODELS_CACHE")
    if cache_root:
        p = Path(str(cache_root)).expanduser().resolve() / "audio_separator"
    else:
        p = Path.home() / ".cache" / "vca_studio" / "audio_separator"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _pick_output_by_keywords(paths: list[Path], keywords: tuple[str, ...]) -> Path | None:
    for p in paths:
        low = p.name.lower()
        if any(kw in low for kw in keywords):
            return p
    return None


def _run_audio_separator_stage(
    input_wav: Path,
    stage_dir: Path,
    model_filename: str,
    model_dir: Path,
    fallback_model: str | None = None,
    separator_factory: Any = None,
) -> list[Path]:
    """Run one audio-separator model inside VRAMGuard and unconditionally free GPU memory."""
    stage_dir.mkdir(parents=True, exist_ok=True)

    if separator_factory is None:
        try:
            from audio_separator.separator import Separator as _Separator
        except ImportError as exc:
            raise RuntimeError(
                f"加载 `audio-separator` 失败（原始错误: {exc}）。"
                "请在 Worker 环境中安装：`pip install 'audio-separator[gpu]' audioread`，"
                f"并确保模型缓存目录可写：{model_dir}"
            ) from exc
        separator_factory = _Separator

    sep = None
    with VRAMGuard(f"separate:{model_filename}") as guard:
        try:
            import torch

            use_autocast = bool(torch.cuda.is_available())
        except Exception:
            use_autocast = False

        try:
            try:
                sep = separator_factory(
                    output_dir=str(stage_dir),
                    output_format="WAV",
                    model_file_dir=str(model_dir),
                    use_autocast=use_autocast,
                )
            except TypeError:
                sep = separator_factory(
                    output_dir=str(stage_dir),
                    output_format="WAV",
                    model_file_dir=str(model_dir),
                )
            guard.track(sep)
            try:
                sep.load_model(model_filename=model_filename)
            except Exception as first_err:
                if fallback_model:
                    sep.load_model(model_filename=fallback_model)
                else:
                    raise RuntimeError(
                        f"加载分离模型 {model_filename} 失败（缓存目录: {model_dir}）。"
                        f"请检查网络或手动将权重放入缓存目录。原始错误: {first_err}"
                    ) from first_err
            raw_outputs = sep.separate(str(input_wav))
            out_paths: list[Path] = []
            for item in raw_outputs:
                cand = Path(item)
                if not cand.is_absolute():
                    cand = stage_dir / cand
                out_paths.append(cand.resolve())
            return out_paths
        finally:
            if sep is not None:
                del sep
            release_vram()


def run_karaoke_and_dereverb(
    vocal_wav: Path,
    output_dir: Path,
    *,
    models_cache_dir: str = "",
    separator_factory: Any = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, str]:
    """Reusable Stage 2 (Karaoke) + Stage 3 (DeReverb) for dataset QC wet-vocal rescue."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = _resolve_model_dir({"models_cache_dir": models_cache_dir})

    if progress_cb:
        progress_cb("separate_karaoke", 40.0, "执行 Karaoke 去和声（拆离主唱与和声）...", "info")
    s2_dir = output_dir / "_stage2_karaoke"
    s2_outs = _run_audio_separator_stage(
        vocal_wav,
        s2_dir,
        DEFAULT_MODELS["karaoke"],
        model_dir,
        separator_factory=separator_factory,
    )
    lead_src = _pick_output_by_keywords(s2_outs, ("vocal", "lead", "primary")) or s2_outs[0]
    harm_src = _pick_output_by_keywords(s2_outs, ("inst", "backing", "harmony", "other")) or (
        s2_outs[1] if len(s2_outs) > 1 else s2_outs[0]
    )
    lead_raw = output_dir / "lead_raw.wav"
    backing_harmonies = output_dir / "backing_harmonies.wav"
    shutil.copy2(lead_src, lead_raw)
    shutil.copy2(harm_src, backing_harmonies)

    if progress_cb:
        progress_cb("separate_dereverb", 75.0, "执行 Mel-Band DeReverb 主唱去混响...", "info")
    s3_dir = output_dir / "_stage3_dereverb"
    s3_outs = _run_audio_separator_stage(
        lead_raw,
        s3_dir,
        DEFAULT_MODELS["dereverb"],
        model_dir,
        fallback_model=DEFAULT_MODELS["dereverb_fallback"],
        separator_factory=separator_factory,
    )
    dry_src = _pick_output_by_keywords(s3_outs, ("noreverb", "dry", "vocal", "no_reverb")) or s3_outs[0]
    lead_dry = output_dir / "lead_dry.wav"
    shutil.copy2(dry_src, lead_dry)

    return {
        "lead_raw": str(lead_raw),
        "backing_harmonies": str(backing_harmonies),
        "lead_dry": str(lead_dry),
    }


def run_separate_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
    separator_factory: Any = None,
) -> dict[str, Any]:
    """Execute full 3-stage serial separation pipeline."""
    input_path = Path(str(payload["input_path"])).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"输入音频不存在: {input_path}")

    output_dir = Path(str(payload.get("output_dir") or (Path(payload.get("work_dir", ".")) / "stems"))).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = _resolve_model_dir(payload)

    main_model = str(payload.get("main_model") or DEFAULT_MODELS["main_vocal"])
    if progress_cb:
        progress_cb("separate_main", 10.0, f"阶段 1/3: 主伴奏分离 ({main_model})...", "info")

    s1_dir = output_dir / "_stage1_main"
    s1_outs = _run_audio_separator_stage(
        input_path,
        s1_dir,
        main_model,
        model_dir,
        fallback_model=DEFAULT_MODELS["main_vocal_fallback"],
        separator_factory=separator_factory,
    )
    if not s1_outs:
        raise RuntimeError("主伴奏分离未产出任何音频文件")

    vocals_src = _pick_output_by_keywords(s1_outs, ("vocal",)) or s1_outs[0]
    inst_src = _pick_output_by_keywords(s1_outs, ("inst", "other", "accompaniment")) or (
        s1_outs[1] if len(s1_outs) > 1 else s1_outs[0]
    )

    vocals_all = output_dir / "vocals_all.wav"
    instrumental = output_dir / "instrumental.wav"
    shutil.copy2(vocals_src, vocals_all)
    shutil.copy2(inst_src, instrumental)

    s23 = run_karaoke_and_dereverb(
        vocals_all,
        output_dir,
        models_cache_dir=str(payload.get("models_cache_dir") or ""),
        separator_factory=separator_factory,
        progress_cb=progress_cb,
    )

    if progress_cb:
        progress_cb("separate_done", 100.0, "三段式高保真分离全部完成", "info")

    return {
        "vocals_all": str(vocals_all),
        "instrumental": str(instrumental),
        "lead_raw": s23["lead_raw"],
        "backing_harmonies": s23["backing_harmonies"],
        "lead_dry": s23["lead_dry"],
        "models_used": {
            "main": main_model,
            "karaoke": DEFAULT_MODELS["karaoke"],
            "dereverb": DEFAULT_MODELS["dereverb"],
        },
    }
