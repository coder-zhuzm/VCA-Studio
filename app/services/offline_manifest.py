"""VCA-Studio V3 Offline Capability Matrix & Resource License Manifest (M4-01).

Separates offline readiness into three clear tiers matching exact worker loader paths:
  1. direct_rvc: Dry vocal -> RVC v2 (48k) WAV
     - rmvpe/rmvpe.pt
     - hubert/contentvec/config.json
     - hubert/contentvec/pytorch_model.bin (or model.safetensors)
  2. full_song_separation: Full song -> 3-stage stems
     - audio_separator/model_bs_roformer_ep_317_sdr_12.9755.ckpt (or mel_band_roformer_kim_ft_unwa.ckpt)
     - audio_separator/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt
     - audio_separator/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt (or UVR-DeEcho-DeReverb.pth)
  3. auto_refine: Phrase diagnostics + SoulX-Singer F0/MIDI local resing
     - SoulX-Singer full runtime contract (matching worker/pipelines/soulx_bridge.py:
       cli/inference.py, soulxsinger/utils/phoneme/phone_set.json,
       example/audio/zh_prompt.{mp3,wav} + zh_prompt.json,
       model.pt, and config.yaml / soulxsinger.yaml)
     - Optional: Whisper (model.bin / config.json), SOME (*.ckpt + infer.py), SOFA (*.ckpt + infer.py)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from app.services.separation_install import CATALOG, MODELS, valid_catalog

RESOURCE_MANIFEST: list[dict[str, Any]] = [
    {
        "id": "rmvpe",
        "tier": "direct_rvc",
        "name": "RMVPE 音高提取权重",
        "rel_path": "rmvpe/rmvpe.pt",
        "alt_rel_paths": [],
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "基础换声与扒谱必需",
    },
    {
        "id": "contentvec_config",
        "tier": "direct_rvc",
        "name": "ContentVec 模型配置 (config.json)",
        "rel_path": "hubert/contentvec/config.json",
        "alt_rel_paths": [],
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "RVC v2 768 维特征加载必需（与 pytorch_model.bin 同目录）",
    },
    {
        "id": "contentvec_weights",
        "tier": "direct_rvc",
        "name": "ContentVec 768 维声学特征权重",
        "rel_path": "hubert/contentvec/pytorch_model.bin",
        "alt_rel_paths": ["hubert/contentvec/model.safetensors"],
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "RVC v2 推理必需（支持 pytorch_model.bin 或 model.safetensors）",
    },
    {
        "id": "bs_roformer_main",
        "tier": "full_song_separation",
        "name": "BS-Roformer 主伴奏分离模型",
        "rel_path": "audio_separator/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "alt_rel_paths": ["audio_separator/mel_band_roformer_kim_ft_unwa.ckpt"],
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "整曲分离第 1 阶段（支持 mel_band_roformer_kim_ft_unwa.ckpt 备选权重）",
    },
    {
        "id": "mel_roformer_karaoke",
        "tier": "full_song_separation",
        "name": "Mel-Band Karaoke 去和声模型",
        "rel_path": "audio_separator/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        "alt_rel_paths": [],
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "整曲分离第 2 阶段",
    },
    {
        "id": "mel_roformer_dereverb",
        "tier": "full_song_separation",
        "name": "Mel-Band DeReverb 去混响模型",
        "rel_path": "audio_separator/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        "alt_rel_paths": ["audio_separator/UVR-DeEcho-DeReverb.pth"],
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "整曲分离第 3 阶段（支持 UVR-DeEcho-DeReverb.pth 备选权重）",
    },
    {
        "id": "soulx_singer",
        "tier": "auto_refine",
        "name": "SoulX-Singer 歌声合成完整套件",
        "rel_path": "soulx_singer/model.pt",
        "alt_rel_paths": [],
        "required": True,
        "license": "Apache-2.0",
        "commercial_ok": True,
        "note": "需备齐仓库代码 (cli/inference.py, phone_set.json, zh_prompt) 及 model.pt + config.yaml；缺失时仍可交付直接换声 A",
    },
    {
        "id": "whisper_asr",
        "tier": "auto_refine",
        "name": "faster-whisper large-v3-turbo（可选离线识词）",
        "rel_path": "whisper",
        "alt_rel_paths": [],
        "required": False,
        "license": "MIT",
        "commercial_ok": True,
        "note": "未贴歌词时自动识别时间轴歌词（需含 model.bin 与 config.json）",
    },
    {
        "id": "some_midi",
        "tier": "auto_refine",
        "name": "openvpi/SOME 歌声转 MIDI（可选）",
        "rel_path": "some",
        "alt_rel_paths": [],
        "required": False,
        "license": "CC BY-NC-SA 4.0",
        "commercial_ok": False,
        "note": "注意：SOME 预训练权重为非商业许可（NC），仅限个人/非商业用途；缺失时自动回退 RMVPE 颤音平滑切分",
    },
    {
        "id": "sofa_align",
        "tier": "auto_refine",
        "name": "qiuqiao/SOFA 强制对齐（可选）",
        "rel_path": "sofa",
        "alt_rel_paths": [],
        "required": False,
        "license": "MIT",
        "commercial_ok": True,
        "note": "可选音节级强制对齐，缺失时使用确定性音节对齐",
    },
]


def is_offline_mode(settings: dict[str, Any] | None = None) -> bool:
    if os.environ.get("VCA_OFFLINE_MODE", "").strip().lower() in ("1", "true", "yes"):
        return True
    if isinstance(settings, dict) and bool(settings.get("offline_mode", False)):
        return True
    return False


def _inspect_local_soulx_installation(cache_root: Path) -> tuple[bool, list[str]]:
    """Mirror `worker.pipelines.soulx_bridge.resolve_soulx_paths` strictly via filesystem checks (Red Line #10)."""
    if os.environ.get("VCA_DISABLE_SOULX", "").strip().lower() in ("1", "true", "yes"):
        return False, ["VCA_DISABLE_SOULX=1 已禁用 SoulX-Singer"]

    repo_cands: list[Path] = []
    if os.environ.get("VCA_SOULX_REPO", "").strip():
        repo_cands.append(Path(os.environ["VCA_SOULX_REPO"].strip()).expanduser())
    repo_cands.extend([cache_root / "SoulX-Singer", cache_root.parent / "SoulX-Singer", Path(r"D:\VCA_External\SoulX-Singer")])

    repo_dir: Path | None = None
    for cand in repo_cands:
        try:
            r = cand.resolve()
        except Exception:
            continue
        if (r / "cli" / "inference.py").is_file():
            repo_dir = r
            break

    model_cands: list[Path] = []
    if os.environ.get("VCA_SOULX_MODEL_DIR", "").strip():
        model_cands.append(Path(os.environ["VCA_SOULX_MODEL_DIR"].strip()).expanduser())
    model_cands.extend([cache_root / "soulx_singer", Path(r"D:\VCA_External\models_cache\soulx_singer")])
    if repo_dir is not None:
        model_cands.append(repo_dir / "pretrained_models" / "SoulX-Singer")

    model_dir: Path | None = None
    for cand in model_cands:
        try:
            m = cand.resolve()
        except Exception:
            continue
        if (m / "model.pt").is_file() and (m / "model.pt").stat().st_size > 0:
            model_dir = m
            break

    missing: list[str] = []
    if repo_dir is None:
        missing.append("SoulX-Singer/cli/inference.py")
    else:
        if not (repo_dir / "soulxsinger" / "utils" / "phoneme" / "phone_set.json").is_file():
            missing.append("SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json")
        has_prompt_wav = (repo_dir / "example" / "audio" / "zh_prompt.mp3").is_file() or (
            repo_dir / "example" / "audio" / "zh_prompt.wav"
        ).is_file()
        if not has_prompt_wav:
            missing.append("SoulX-Singer/example/audio/zh_prompt.mp3 (或 zh_prompt.wav)")
        if not (repo_dir / "example" / "audio" / "zh_prompt.json").is_file():
            missing.append("SoulX-Singer/example/audio/zh_prompt.json")

    if model_dir is None:
        missing.append("soulx_singer/model.pt")

    has_config = bool(
        (model_dir is not None and (model_dir / "config.yaml").is_file() and (model_dir / "config.yaml").stat().st_size > 0)
        or (repo_dir is not None and (repo_dir / "soulxsinger" / "config" / "soulxsinger.yaml").is_file())
    )
    if not has_config:
        missing.append("soulx_singer/config.yaml")

    return (len(missing) == 0), missing


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _check_resource_present(cache_root: Path, item: dict[str, Any]) -> tuple[bool, list[str]]:
    rid = item["id"]
    if rid == "soulx_singer":
        return _inspect_local_soulx_installation(cache_root)

    if rid == "whisper_asr":
        wdir = cache_root / item["rel_path"]
        if not wdir.is_dir():
            return False, ["whisper/ (需含 model.bin 与 config.json)"]
        has_bin = any(_is_nonempty_file(p) for p in wdir.rglob("model.bin"))
        has_cfg = any(_is_nonempty_file(p) for p in wdir.rglob("config.json"))
        miss = []
        if not has_bin:
            miss.append("whisper/**/model.bin")
        if not has_cfg:
            miss.append("whisper/**/config.json")
        return (len(miss) == 0), miss

    if rid in ("some_midi", "sofa_align"):
        ddir = cache_root / item["rel_path"]
        has_ckpt = ddir.is_dir() and any(_is_nonempty_file(p) for p in ddir.rglob("*.ckpt"))
        if not has_ckpt:
            return False, [f"{item['rel_path']}/*.ckpt"]
        return True, []

    if rid in MODELS:
        folder = cache_root / "audio_separator"
        weight, yaml = MODELS[rid]
        groups = [(weight, yaml)]
        if rid == "bs_roformer_main":
            groups.append(("mel_band_roformer_kim_ft_unwa.ckpt", "config_mel_band_roformer_kim_ft_unwa.yaml"))
        elif rid == "mel_roformer_dereverb":
            groups.append(("UVR-DeEcho-DeReverb.pth", "vr_model_data.json", "mdx_model_data.json"))
        missing = min(([f"audio_separator/{name}" for name in group if not _is_nonempty_file(folder / name)]
                       for group in groups), key=len)
        if not valid_catalog(folder / CATALOG):
            missing.append(f"audio_separator/{CATALOG}")
        return not missing, missing

    candidates = [item["rel_path"], *(item.get("alt_rel_paths") or [])]
    for rel in candidates:
        target = cache_root / rel
        if _is_nonempty_file(target):
            return True, []
    return False, [item["rel_path"]]


def inspect_offline_capabilities(
    *,
    models_cache_dir: Path | str,
    offline_mode: bool = False,
) -> dict[str, Any]:
    """Inspect local model cache strictly against worker loader contracts without network requests."""
    cache_root = Path(models_cache_dir).expanduser().resolve()
    eff_offline = offline_mode or is_offline_mode()

    items_status: list[dict[str, Any]] = []
    tiers: dict[str, dict[str, Any]] = {
        "direct_rvc": {"label": "干声直换", "ready": True, "missing": [], "missing_files": []},
        "full_song_separation": {"label": "整曲分离", "ready": True, "missing": [], "missing_files": []},
        "auto_refine": {"label": "自动精修", "ready": True, "missing": [], "missing_files": []},
    }

    for item in RESOURCE_MANIFEST:
        present, missing_files = _check_resource_present(cache_root, item)
        entry = {
            **item,
            "present": present,
            "missing_files": missing_files,
            "expected_path": str(cache_root / item["rel_path"]),
        }
        items_status.append(entry)
        tier = tiers[item["tier"]]
        if item["required"] and not present:
            tier["ready"] = False
            tier["missing"].append(item["name"])
            tier["missing_files"].extend(missing_files)

    return {
        "offline_mode": eff_offline,
        "models_cache_dir": str(cache_root),
        "tiers": tiers,
        "can_run_full_song_cover": bool(tiers["direct_rvc"]["ready"] and tiers["full_song_separation"]["ready"]),
        "resources": items_status,
        "network_guards": {
            "online_lyric_search_blocked": eff_offline,
            "cloud_dispatch_blocked": eff_offline,
            "implicit_hf_download_blocked": eff_offline,
        },
        "license_notices": [
            {
                "id": it["id"],
                "name": it["name"],
                "license": it["license"],
                "commercial_ok": it["commercial_ok"],
                "note": it["note"],
            }
            for it in RESOURCE_MANIFEST
        ],
    }
