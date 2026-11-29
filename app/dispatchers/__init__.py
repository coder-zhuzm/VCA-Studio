"""VCA-Studio V2 compute dispatchers (Local / AutoDL SSH / Colab Drive)."""

from .autodl_ssh import AutoDLSSHDispatcher
from .base import ComputeDispatcher, ProgressCallback, create_dispatcher
from .colab_drive import ColabDriveDispatcher
from .local_runner import LocalSubprocessDispatcher

__all__ = [
    "ComputeDispatcher",
    "ProgressCallback",
    "LocalSubprocessDispatcher",
    "AutoDLSSHDispatcher",
    "ColabDriveDispatcher",
    "create_dispatcher",
]
