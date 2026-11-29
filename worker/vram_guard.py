"""VRAM Guard enforcing Red Line #1: never hold two deep learning models in GPU memory.

Every stage exit unconditionally releases references, runs gc.collect(), and empties
CUDA / MPS allocator caches inside a `finally` block.
"""

from __future__ import annotations

import gc
import os
from contextlib import contextmanager
from typing import Any, Iterator


def release_vram(*objects: Any) -> None:
    """Explicitly release model references and flush GPU memory caches."""
    for obj in objects:
        try:
            if hasattr(obj, "to"):
                obj.to("cpu")
        except Exception:
            pass
    del objects
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except ImportError:
        pass
    except Exception:
        pass


class VRAMGuard:
    """Context manager tracking temporary models/tensors and guaranteeing cleanup on exit."""

    def __init__(self, stage_name: str = "stage") -> None:
        self.stage_name = stage_name
        self._tracked: list[Any] = []

    def track(self, obj: Any) -> Any:
        """Register a model or tensor object for guaranteed cleanup in __exit__."""
        self._tracked.append(obj)
        return obj

    def __enter__(self) -> "VRAMGuard":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            while self._tracked:
                obj = self._tracked.pop()
                try:
                    if hasattr(obj, "to"):
                        obj.to("cpu")
                except Exception:
                    pass
                del obj
        finally:
            release_vram()


@contextmanager
def vram_stage(stage_name: str) -> Iterator[VRAMGuard]:
    guard = VRAMGuard(stage_name)
    try:
        yield guard
    finally:
        guard.__exit__(None, None, None)


def get_gpu_memory_gb() -> float:
    """Return total GPU VRAM in GB, or 0.0 if no CUDA GPU is available."""
    override = os.environ.get("VCA_SIMULATE_VRAM_GB")
    if override:
        try:
            return float(override)
        except ValueError:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0


def select_device(preferred: str = "auto") -> str:
    """Select best available torch device ('cuda', 'mps', or 'cpu')."""
    if preferred and preferred != "auto":
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def recommend_rvc_batch_size(vram_gb: float | None = None) -> tuple[int, bool]:
    """Return (batch_size, fp16) tailored to RTX 2060S (8GB) vs Colab L4 / AutoDL 4090 (24GB)."""
    gb = get_gpu_memory_gb() if vram_gb is None else float(vram_gb)
    if gb >= 20.0:
        return 14, True
    if gb >= 12.0:
        return 8, True
    if gb >= 6.0:
        return 4, True
    return 2, False
