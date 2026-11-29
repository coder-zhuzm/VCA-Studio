"""Abstract interface and factory for VCA-Studio V2 compute dispatchers.

Enforces Red Line #10: `app/` never imports `worker/` directly; all dispatchers
communicate via JSON job contracts over subprocess, SSH/HTTP, or Drive files.
"""

from __future__ import annotations

import json
import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

ProgressCallback = Callable[[str, float, str, str], None]


def write_json_atomic(path: Path, data: dict[str, Any]) -> Path:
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


class ComputeDispatcher(ABC):
    """Unified interface for running worker jobs on Local, AutoDL, or Colab."""

    def __init__(self, node_config: dict[str, Any]) -> None:
        self.node_config = dict(node_config or {})

    @abstractmethod
    def submit(
        self,
        job_spec: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Run a job synchronously (called from a background worker thread) and return result dict."""

    @abstractmethod
    def cancel(self, job_id: str) -> bool:
        """Attempt to cancel an in-flight job."""

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return health / readiness info for this compute node."""


def create_dispatcher(node_record: dict[str, Any]) -> ComputeDispatcher:
    node_type = str(node_record.get("node_type") or "local")
    cfg = dict(node_record.get("config") or {})
    if node_type == "local":
        from .local_runner import LocalSubprocessDispatcher

        return LocalSubprocessDispatcher(cfg)
    if node_type == "autodl_ssh":
        from .autodl_ssh import AutoDLSSHDispatcher

        return AutoDLSSHDispatcher(cfg)
    if node_type == "colab_drive":
        from .colab_drive import ColabDriveDispatcher

        return ColabDriveDispatcher(cfg)
    raise ValueError(f"Unsupported compute node type: {node_type}")
