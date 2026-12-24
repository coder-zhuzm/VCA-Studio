"""Explicit, single-flight downloads of the three public separation models."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.request import urlopen

# audio-separator needs download_checks.json even for a fully cached Roformer.
CATALOG = "download_checks.json"
CATALOG_URL = "https://raw.githubusercontent.com/TRvlvr/application_data/08b5a45777dc75f03bec9f8e2c106023b3b0278c/filelists/" + CATALOG
MIRROR = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
UVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
# Pinned from nomadkaraoke/python-audio-separator, audio_separator/model-checksums.json.
SHA256 = {
    CATALOG: "4cea98897eb6784e7dbd5b03eb397f508a72b92ed4b3ec773fdea8b1587d7d29",
    "dereverb_mel_band_roformer_anvuew.yaml": "1599d9ea717ea2b5b3bc55d936f752b8d0f67baaa3de95acd6d03259a2f37784",
    "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": "9262877b87e9ebb0fb808a456b0a411fa677f5df31c8383c1254af531c078970",
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": "1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813",
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml": "b35077d94861f068097cce1a5e54633c055e7dcc2613eade4e4dc7c7c9c3f48b",
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
    "model_bs_roformer_ep_317_sdr_12.9755.yaml": "2bfdd16c656bd9519aba757cc4f8834b7ede675eb1e00ec4772d74ae1c41af7f",
}
MODELS = {
    "bs_roformer_main": ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "model_bs_roformer_ep_317_sdr_12.9755.yaml"),
    "mel_roformer_karaoke": ("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                             "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml"),
    "mel_roformer_dereverb": ("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
                               "dereverb_mel_band_roformer_anvuew.yaml"),
}


def valid_catalog(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        return (isinstance(data, dict) and isinstance(data.get("roformer_download_list"), dict)
                and any(isinstance(pair, dict) and pair.get(MODELS["bs_roformer_main"][0]) == MODELS["bs_roformer_main"][1]
                        for pair in data["roformer_download_list"].values()))
    except (OSError, ValueError):
        return False


class SeparationInstaller:
    """One installer per app. Never take a URL, path or checksum from the client."""

    def __init__(self, cache: Path, offline: Callable[[], bool]):
        self.folder = cache / "audio_separator"
        self.offline = offline
        self._lock = threading.Lock()
        self._state = {"state": "idle"}

    def snapshot(self) -> dict:
        with self._lock:
            return self._state.copy()

    def _update(self, **fields):
        with self._lock:
            self._state.update(fields)

    def _online(self):
        if self.offline():
            raise PermissionError("严格离线模式已启用，已停止下载。")

    def start(self, ids: list[str]) -> dict:
        if not ids or any(key not in MODELS for key in ids):
            raise ValueError("请选择缺失的整曲分离模型。")
        self._online()
        files = [CATALOG]
        for key in dict.fromkeys(ids):
            weight, config = MODELS[key]
            files.extend([config, weight])
        with self._lock:
            if self._state["state"] == "running":
                raise RuntimeError("已有模型正在下载。")
            self._state = {"state": "running", "total": len(files), "index": 1, "filename": CATALOG}
            thread = threading.Thread(target=self._run, args=(files,), daemon=True, name="vca-separation-install")
            try:
                thread.start()
            except RuntimeError:
                self._state = {"state": "idle"}
                raise
            return self._state.copy()

    def _run(self, files):
        try:
            self._online()
            override = os.getenv("AUDIO_SEPARATOR_MODEL_DIR")
            if override and Path(override).expanduser().resolve() != self.folder.resolve():
                raise ValueError("AUDIO_SEPARATOR_MODEL_DIR 与应用缓存目录不同，请先统一目录。")
            self.folder.mkdir(exist_ok=True, parents=True)
            for i, name in enumerate(files, 1):
                self._online()
                self._update(index=i, filename=name, received=0, size=0)
                path = self.folder / name
                if path.exists():
                    if name == CATALOG:
                        good = valid_catalog(path)
                    else:
                        with path.open("rb") as f:
                            good = hashlib.file_digest(f, "sha256").hexdigest() == SHA256[name]
                    if not good:
                        raise ValueError(f"现有文件校验失败，已保留原文件。请移出后重试：{path}")
                    continue
                urls = [CATALOG_URL] if name == CATALOG else [MIRROR + name, UVR + name]
                for url in urls:
                    self._online()
                    try:
                        self._download(url, path)
                        break
                    except PermissionError:
                        raise
                    except (OSError, ValueError):
                        if url == urls[-1]:
                            raise
            self._update(state="done")
        except Exception as exc:
            self._update(state="failed", error=str(exc)[:400])

    def _download(self, url, path):
        digest = hashlib.sha256()
        received = 0
        # Stage beside the destination. A crash or connection error cannot expose a partial model.
        with tempfile.TemporaryDirectory(prefix=".vca-install-", dir=self.folder) as tmp:
            staged = Path(tmp) / "payload.part"
            with urlopen(url, timeout=30) as response, staged.open("xb") as out:
                size = int(response.headers.get("Content-Length") or 0)
                self._update(size=size, received=0)
                check_at = 0.0
                while True:
                    if time.monotonic() >= check_at:
                        self._online()
                        check_at = time.monotonic() + 0.25
                    part = response.read(256 * 1024)
                    if not part:
                        break
                    received += len(part)
                    if received > (2 * 1024**3 if path.suffix == ".ckpt" else 4 * 1024**2):
                        raise ValueError("下载文件异常过大。")
                    digest.update(part)
                    out.write(part)
                    self._update(received=received)
            if digest.hexdigest() != SHA256[path.name]:
                raise ValueError(f"{path.name} 校验失败，请检查网络后重试。")
            self._online()
            if os.name == "nt":
                staged.rename(path)  # Windows rename refuses to replace an existing file.
            else:
                os.link(staged, path)
