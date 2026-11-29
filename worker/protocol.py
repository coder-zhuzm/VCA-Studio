"""Unified JSON job protocol shared across Local, AutoDL SSH, and Colab Drive dispatchers."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class JobSpec:
    job_id: str
    job_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    work_dir: str = ""
    models_cache_dir: str = ""
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "payload": self.payload,
            "work_dir": self.work_dir,
            "models_cache_dir": self.models_cache_dir,
            "device": self.device,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobSpec":
        return cls(
            job_id=str(data["job_id"]),
            job_type=str(data["job_type"]),
            payload=dict(data.get("payload") or {}),
            work_dir=str(data.get("work_dir") or ""),
            models_cache_dir=str(data.get("models_cache_dir") or ""),
            device=str(data.get("device") or "auto"),
        )


def write_json_atomic(path: Path, data: dict[str, Any]) -> Path:
    """Atomically write UTF-8 JSON to disk so Drive/SSH watchers never read partial files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def make_progress_event(
    job_id: str,
    *,
    stage: str,
    progress: float,
    message: str,
    level: str = "info",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "type": "progress",
        "ts": utc_now(),
        "job_id": job_id,
        "stage": stage,
        "progress": max(0.0, min(100.0, float(progress))),
        "level": level,
        "message": message,
    }
    if extra:
        event["extra"] = extra
    return event
