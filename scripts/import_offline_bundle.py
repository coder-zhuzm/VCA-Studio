#!/usr/bin/env python3
"""VCA-Studio V3 Offline Model Resource Pack Checker & Importer (M4-01).

Usage:
  # Check current local models_cache readiness & license notices (zero network)
  python scripts/import_offline_bundle.py --check --cache-dir D:\\VCA_External\\models_cache

  # Import a local .zip archive or unpacked folder into models_cache
  python scripts/import_offline_bundle.py --bundle path/to/vca_offline_pack.zip --cache-dir D:\\VCA_External\\models_cache
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import config as app_config
from app.services.offline_manifest import inspect_offline_capabilities


def _safe_target_path(cache_root: Path, rel_member: str) -> Path:
    """Resolve archive/directory relative path safely under `cache_root` (blocks path traversal)."""
    normalized = rel_member.replace("\\", "/").lstrip("/")
    parts = [p for p in normalized.split("/") if p and p != "."]
    # Strip optional leading `models_cache/` wrapper folder in offline packs
    if parts and parts[0].lower() == "models_cache":
        parts = parts[1:]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"非法路径（检测到越界目录穿越）: {rel_member}")
    dest = (cache_root.joinpath(*parts)).resolve()
    root_resolved = cache_root.resolve()
    if dest != root_resolved and root_resolved not in dest.parents:
        raise ValueError(f"非法路径（越出缓存目录边界）: {rel_member}")
    return dest


def import_offline_bundle(
    bundle_path: Path | str,
    cache_dir: Path | str,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Import a local `.zip` or directory offline resource pack into `models_cache`."""
    src = Path(bundle_path).expanduser().resolve()
    dst_root = Path(cache_dir).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"离线资源包不存在: {src}")
    dst_root.mkdir(parents=True, exist_ok=True)

    imported: list[str] = []
    skipped: list[str] = []

    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = _safe_target_path(dst_root, info.filename)
                rel_out = str(target.relative_to(dst_root))
                if target.exists() and not overwrite:
                    skipped.append(rel_out)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as rfh, target.open("wb") as wfh:
                    shutil.copyfileobj(rfh, wfh)
                imported.append(rel_out)
    elif src.is_dir():
        for file_path in sorted(src.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(src).as_posix()
            target = _safe_target_path(dst_root, rel)
            rel_out = str(target.relative_to(dst_root))
            if target.exists() and not overwrite:
                skipped.append(rel_out)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, target)
            imported.append(rel_out)
    else:
        raise ValueError(f"仅支持 `.zip` 离线包或本地目录，收到: {src}")

    status = inspect_offline_capabilities(models_cache_dir=dst_root, offline_mode=True)
    return {
        "ok": True,
        "bundle": str(src),
        "cache_dir": str(dst_root),
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "imported": imported,
        "skipped": skipped,
        "offline_status": status,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="VCA-Studio V3 离线模型资源包检查与导入工具（零联网，支持 ZIP/目录）"
    )
    parser.add_argument(
        "--cache-dir",
        default="",
        help="目标 models_cache 目录（默认使用 VCA-Studio 配置目录）",
    )
    parser.add_argument(
        "--bundle",
        default="",
        help="本地离线资源包路径（.zip 文件或已解压目录）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="仅检查当前本地资源就绪情况与许可声明（不修改文件）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="导入时覆盖已存在的同名权重文件",
    )
    args = parser.parse_args(argv)

    cache_dir = (
        Path(args.cache_dir).expanduser().resolve()
        if args.cache_dir
        else app_config.ensure_data_dirs()["models_cache"]
    )

    if args.bundle:
        report = import_offline_bundle(args.bundle, cache_dir, overwrite=args.overwrite)
    else:
        status = inspect_offline_capabilities(models_cache_dir=cache_dir, offline_mode=True)
        report = {"ok": True, "cache_dir": str(cache_dir), "offline_status": status}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
