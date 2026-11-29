"""One-click downloader for RVC v2 (48k) pretrained weights into `models_cache/`.

Downloads:
  - `rvc_pretrained/f0G48k.pth`  (Official RVC v2 48k Generator base)
  - `rvc_pretrained/f0D48k.pth`  (Official RVC v2 48k Discriminator base)
  - `rmvpe/rmvpe.pt`             (Official RMVPE F0 extractor weights)
  - `hubert/contentvec/`         (Transformers-native ContentVec 768-dim model, zero fairseq dependency)

Supports HuggingFace official endpoint or China mirror (`https://hf-mirror.com`).
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Callable

LogFn = Callable[[str], None]

DEFAULT_HF_MIRROR = "https://hf-mirror.com"
OFFICIAL_HF_ENDPOINT = "https://huggingface.co"

# Verified public HuggingFace paths for MIT-compatible RVC v2 base assets
MODEL_SPECS: dict[str, dict[str, str]] = {
    "f0G48k": {
        "repo_id": "lj1995/VoiceConversionWebUI",
        "filename": "pretrained_v2/f0G48k.pth",
        "rel_path": "rvc_pretrained/f0G48k.pth",
        "min_bytes": "50000000",
    },
    "f0D48k": {
        "repo_id": "lj1995/VoiceConversionWebUI",
        "filename": "pretrained_v2/f0D48k.pth",
        "rel_path": "rvc_pretrained/f0D48k.pth",
        "min_bytes": "50000000",
    },
    "rmvpe": {
        "repo_id": "lj1995/VoiceConversionWebUI",
        "filename": "rmvpe.pt",
        "rel_path": "rmvpe/rmvpe.pt",
        "min_bytes": "100000000",
    },
    "contentvec_config": {
        "repo_id": "lengyue233/content-vec-best",
        "filename": "config.json",
        "rel_path": "hubert/contentvec/config.json",
        "min_bytes": "200",
    },
    "contentvec_weights": {
        "repo_id": "lengyue233/content-vec-best",
        "filename": "pytorch_model.bin",
        "rel_path": "hubert/contentvec/pytorch_model.bin",
        "min_bytes": "300000000",
    },
}


def resolve_models_cache_dir(models_cache_dir: str = "") -> Path:
    base = Path(
        models_cache_dir
        or os.environ.get("VCA_MODELS_CACHE")
        or (Path.home() / ".cache" / "vca_studio")
    )
    resolved = base.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _download_with_resume(url: str, dest: Path, log_fn: LogFn | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.is_file() else 0
    headers = {"User-Agent": "VCA-Studio-V2/2.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        total = resp.headers.get("Content-Length")
        total_int = int(total) + (existing if mode == "ab" else 0) if total and total.isdigit() else 0
        downloaded = existing if mode == "ab" else 0
        next_report = downloaded + 15 * 1024 * 1024

        with tmp.open(mode) as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if log_fn and downloaded >= next_report:
                    mb = downloaded / (1024 * 1024)
                    if total_int > 0:
                        pct = downloaded * 100.0 / total_int
                        log_fn(f"  -> {dest.name}: {mb:.1f} MB ({pct:.1f}%)")
                    else:
                        log_fn(f"  -> {dest.name}: {mb:.1f} MB")
                    next_report = downloaded + 15 * 1024 * 1024

    shutil.move(str(tmp), str(dest))
    return dest


def download_rvc_base_models(
    models_cache_dir: str = "",
    *,
    keys: list[str] | None = None,
    hf_endpoint: str = "",
    force: bool = False,
    log_fn: LogFn | None = None,
) -> dict[str, Any]:
    """Download RVC v2 (48k) base models into `models_cache_dir` with mirror fallback."""
    cache_dir = resolve_models_cache_dir(models_cache_dir)
    selected = keys or list(MODEL_SPECS.keys())
    primary_ep = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_MIRROR).rstrip("/")
    endpoints = [primary_ep]
    if OFFICIAL_HF_ENDPOINT not in endpoints:
        endpoints.append(OFFICIAL_HF_ENDPOINT)

    results: dict[str, str] = {}
    for key in selected:
        if key not in MODEL_SPECS:
            raise ValueError(f"Unknown model key: {key} (available: {list(MODEL_SPECS.keys())})")
        spec = MODEL_SPECS[key]
        dest = cache_dir / spec["rel_path"]
        min_bytes = int(spec["min_bytes"])

        if not force and dest.is_file() and dest.stat().st_size >= min_bytes:
            if log_fn:
                log_fn(f"[SKIP] {key} 已存在: {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            results[key] = str(dest)
            continue

        last_err: Exception | None = None
        for ep in endpoints:
            url = f"{ep}/{spec['repo_id']}/resolve/main/{spec['filename']}"
            if log_fn:
                log_fn(f"[DOWNLOAD] {key} <- {url}")
            try:
                _download_with_resume(url, dest, log_fn=log_fn)
                if dest.stat().st_size < min_bytes:
                    raise RuntimeError(
                        f"Downloaded file too small ({dest.stat().st_size} < {min_bytes} bytes): {dest}"
                    )
                if log_fn:
                    log_fn(f"[OK] {key} -> {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
                results[key] = str(dest)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if log_fn:
                    log_fn(f"[WARN] {key} 从 {ep} 下载失败: {exc}")

        if last_err is not None:
            raise RuntimeError(f"无法下载 {key}，所有镜像均失败: {last_err}") from last_err

    return {"models_cache_dir": str(cache_dir), "files": results}
