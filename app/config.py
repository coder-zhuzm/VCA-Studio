"""VCA-Studio V2 metadata, cross-platform paths, and subprocess helpers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

APP_NAME = "VCA-Studio"
APP_TITLE = "VCA-Studio V2"
APP_VERSION = "2.0.0"
DATA_DIR_NAME = ".vca_studio"

SERVER_HOST = os.environ.get("VCA_SERVER_HOST", "127.0.0.1")
SERVER_PORT = int(os.environ.get("VCA_SERVER_PORT", "17860"))

_FROZEN = bool(getattr(sys, "frozen", False))
if _FROZEN:
    BASE_DIR = Path(sys.executable).resolve().parent
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR))
else:
    BASE_DIR = Path(__file__).resolve().parent.parent
    BUNDLE_DIR = Path(__file__).resolve().parent

ROOT_DIR = BASE_DIR
DIST_DIR = BUNDLE_DIR / "web" / "dist" if _FROZEN else ROOT_DIR / "web" / "dist"
DIST_INDEX = DIST_DIR / "index.html"


def _default_external_root() -> Path | None:
    if sys.platform == "win32" and Path("D:/").exists():
        return Path("D:/VCA_External")
    return None


def _default_data_dir() -> Path:
    env = os.environ.get("VCA_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    ext = _default_external_root()
    if ext is not None:
        return (ext / "vca_data").resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME / DATA_DIR_NAME
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return root / APP_NAME / DATA_DIR_NAME


def _default_models_cache_dir(data_dir: Path | None = None) -> Path:
    env = os.environ.get("VCA_MODELS_CACHE")
    if env:
        return Path(env).expanduser().resolve()
    if data_dir is not None or os.environ.get("VCA_DATA_DIR"):
        base = (data_dir or DATA_DIR).expanduser().resolve()
        return (base / "models_cache").resolve()
    ext = _default_external_root()
    if ext is not None:
        return (ext / "models_cache").resolve()
    return (DATA_DIR / "models_cache").resolve()


DATA_DIR = _default_data_dir()
DB_PATH = DATA_DIR / "vca_v2.sqlite3"
MODELS_DIR = DATA_DIR / "models"
DATASETS_DIR = DATA_DIR / "datasets"
PROJECTS_DIR = DATA_DIR / "projects"
JOBS_DIR = DATA_DIR / "jobs"
MODELS_CACHE_DIR = _default_models_cache_dir()

# Legacy aliases kept for backwards compatibility
SETTINGS_DB = DATA_DIR / "settings.json"
MODELS_DB = DATA_DIR / "models.json"
WORKS_DIR = DATA_DIR / "works"
WORKS_DB = DATA_DIR / "works.json"


def ensure_data_dirs(data_dir: Path | None = None) -> dict[str, Path]:
    root = (data_dir or DATA_DIR).expanduser().resolve()
    dirs = {
        "data": root,
        "models": root / "models",
        "datasets": root / "datasets",
        "projects": root / "projects",
        "jobs": root / "jobs",
        "models_cache": _default_models_cache_dir(data_dir),
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def utf8_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return process env with UTF-8 enforced and venv Scripts/bin on PATH."""
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    bin_dir = str(Path(sys.executable).resolve().parent)
    cur_path = env.get("PATH", "")
    if bin_dir not in cur_path.split(os.pathsep):
        env["PATH"] = bin_dir + (os.pathsep + cur_path if cur_path else "")
    if extra:
        env.update(extra)
    return env


def subprocess_no_window() -> dict:
    if os.name != "nt":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        "startupinfo": startupinfo,
    }
