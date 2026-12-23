"""VCA-Studio V3 Offline Capability Matrix & Resource License Manifest (M4-01).

Separates offline readiness into three clear tiers:
  1. direct_rvc: Dry vocal -> RVC v2 (48k) WAV (needs RMVPE + ContentVec + at least 1 singer .pth)
  2. full_song_separation: Full song -> 3-stage stems (needs audio-separator weights)
  3. auto_refine: Phrase diagnostics + SoulX-Singer F0/MIDI local resing (needs SoulX + optional SOME/SOFA/Whisper)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

RESOURCE_MANIFEST: list[dict[str, Any]] = [
    {
        "id": "rmvpe",
        "tier": "direct_rvc",
        "name": "RMVPE 音高提取权重",
        "rel_path": "rmvpe/rmvpe.pt",
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "基础换声与扒谱必需",
    },
    {
        "id": "contentvec_weights",
        "tier": "direct_rvc",
        "name": "ContentVec 768 维声学特征权重",
        "rel_path": "contentvec/pytorch_model.bin",
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "RVC v2 推理必需",
    },
    {
        "id": "bs_roformer_main",
        "tier": "full_song_separation",
        "name": "BS-Roformer 主伴奏分离模型",
        "rel_path": "audio_separator/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "整曲分离第 1 阶段",
    },
    {
        "id": "mel_roformer_karaoke",
        "tier": "full_song_separation",
        "name": "Mel-Band Karaoke 去和声模型",
        "rel_path": "audio_separator/mel_band_roformer_karaoke_aufr33_viperx.ckpt",
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "整曲分离第 2 阶段",
    },
    {
        "id": "mel_roformer_dereverb",
        "tier": "full_song_separation",
        "name": "Mel-Band DeReverb 去混响模型",
        "rel_path": "audio_separator/dereverb_mel_band_roformer_anvuew.ckpt",
        "required": True,
        "license": "MIT",
        "commercial_ok": True,
        "note": "整曲分离第 3 阶段",
    },
    {
        "id": "soulx_singer",
        "tier": "auto_refine",
        "name": "SoulX-Singer 歌声合成权重",
        "rel_path": "soulx_singer/model.pt",
        "required": True,
        "license": "Apache-2.0",
        "commercial_ok": True,
        "note": "局部 F0 / MIDI 重唱必需；缺失时仍可交付直接换声 A",
    },
    {
        "id": "whisper_asr",
        "tier": "auto_refine",
        "name": "faster-whisper large-v3-turbo（可选离线识词）",
        "rel_path": "whisper",
        "required": False,
        "license": "MIT",
        "commercial_ok": True,
        "note": "未贴歌词时自动识别时间轴歌词",
    },
    {
        "id": "some_midi",
        "tier": "auto_refine",
        "name": "openvpi/SOME 歌声转 MIDI（可选）",
        "rel_path": "some",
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


def _has_local_soulx_installation(cache_root: Path) -> bool:
    if os.environ.get("VCA_DISABLE_SOULX", "").strip().lower() in ("1", "true", "yes"):
        return False
    repo_cands = []
    if os.environ.get("VCA_SOULX_REPO", "").strip():
        repo_cands.append(Path(os.environ["VCA_SOULX_REPO"].strip()).expanduser())
    repo_cands.extend([cache_root / "SoulX-Singer", cache_root.parent / "SoulX-Singer", Path(r"D:\VCA_External\SoulX-Singer")])
    repo_ok = any((c / "cli" / "inference.py").is_file() for c in repo_cands)

    model_cands = []
    if os.environ.get("VCA_SOULX_MODEL_DIR", "").strip():
        model_cands.append(Path(os.environ["VCA_SOULX_MODEL_DIR"].strip()).expanduser())
    model_cands.extend([cache_root / "soulx_singer", Path(r"D:\VCA_External\models_cache\soulx_singer")])
    model_ok = any((c / "model.pt").is_file() for c in model_cands)
    return repo_ok and model_ok


def _check_resource_present(cache_root: Path, item: dict[str, Any]) -> bool:
    rid = item["id"]
    if rid == "soulx_singer":
        return _has_local_soulx_installation(cache_root)

    target = cache_root / item["rel_path"]
    if target.is_file():
        return target.stat().st_size > 0
    if target.is_dir():
        return any(target.rglob("*"))
    return False


def inspect_offline_capabilities(
    *,
    models_cache_dir: Path | str,
    offline_mode: bool = False,
) -> dict[str, Any]:
    """Inspect local model cache without making any network requests."""
    cache_root = Path(models_cache_dir).expanduser().resolve()
    eff_offline = offline_mode or is_offline_mode()

    items_status: list[dict[str, Any]] = []
    tiers: dict[str, dict[str, Any]] = {
        "direct_rvc": {"label": "干声直换", "ready": True, "missing": []},
        "full_song_separation": {"label": "整曲分离", "ready": True, "missing": []},
        "auto_refine": {"label": "自动精修", "ready": True, "missing": []},
    }

    for item in RESOURCE_MANIFEST:
        present = _check_resource_present(cache_root, item)
        entry = {**item, "present": present, "expected_path": str(cache_root / item["rel_path"])}
        items_status.append(entry)
        tier = tiers[item["tier"]]
        if item["required"] and not present:
            tier["ready"] = False
            tier["missing"].append(item["name"])

    # Full song separation also relies on direct_rvc for cover conversion
    return {
        "offline_mode": eff_offline,
        "models_cache_dir": str(cache_root),
        "tiers": tiers,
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
