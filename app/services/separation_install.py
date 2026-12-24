"""Explicit, single-flight downloads of the three public separation models."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.request import urlopen

from .range_download import Download, Paused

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


# Only fixed, public resources may pass through third-party mirrors.
HF_PATHS = {
    MODELS["bs_roformer_main"][0]: "Pragmaticl/music-source-separation-training-model/resolve/main/",
    MODELS["mel_roformer_karaoke"][0]: "Sucial/MSST-WebUI/resolve/main/All_Models/vocal_models/model_",
    MODELS["mel_roformer_dereverb"][0]: "anvuew/dereverb_mel_band_roformer/resolve/main/",
}


def sources_for(name: str, mode: str) -> list[tuple[str, str]]:
    urls = [CATALOG_URL] if name == CATALOG else [MIRROR + name, UVR + name]
    direct = [("GitHub" if i == 0 else "GitHub UVR", url) for i, url in enumerate(urls)]
    if mode == "direct":
        return direct
    mirrors = [("GH-Proxy", "https://gh-proxy.org/" + urls[0])]
    if name in HF_PATHS:
        mirrors.insert(0, ("HF-Mirror", "https://hf-mirror.com/" + HF_PATHS[name] + name))
    return mirrors + direct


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
        self._pause = threading.Event()
        self._state = {"state": "idle"}

    def snapshot(self) -> dict:
        with self._lock:
            status = self._state.copy()
        if time.monotonic() - status.pop("speed_time", 0) > 3 or status["state"] != "running":
            status["speed_bps"] = 0
        if status.get("speed_bps") and status.get("size"):
            status["eta_seconds"] = round((status["size"] - status["received"]) / status["speed_bps"])
        return status

    def pause(self):
        with self._lock:
            if self._state["state"] == "running":
                self._pause.set()
                self._state["pausing"] = True
        return self.snapshot()

    def _check(self):
        if self._pause.is_set():
            raise Paused()
        self._online()

    def _update(self, **fields):
        with self._lock:
            self._state.update(fields)

    def _online(self):
        if self.offline():
            raise PermissionError("严格离线模式已启用，已停止下载。")

    def start(self, ids: list[str], source="auto", threads=4) -> dict:
        if source not in ("auto", "cn", "direct") or not 1 <= threads <= 8:
            raise ValueError("下载设置无效。")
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
            self._pause.clear()
            self._state = {"state": "running", "source": source, "threads": threads,
                           "model_id": ids[0] if len(ids) == 1 else "all", "total": len(files), "index": 1, "filename": CATALOG}
            thread = threading.Thread(target=self._run, args=(files, source, threads), daemon=True, name="vca-separation-install")
            try:
                thread.start()
            except RuntimeError:
                self._state = {"state": "idle"}
                raise
            return self._state.copy()

    def _run(self, files, source, threads):
        try:
            self._online()
            override = os.getenv("AUDIO_SEPARATOR_MODEL_DIR")
            if override and Path(override).expanduser().resolve() != self.folder.resolve():
                raise ValueError("AUDIO_SEPARATOR_MODEL_DIR 与应用缓存目录不同，请先统一目录。")
            self.folder.mkdir(exist_ok=True, parents=True)
            for i, name in enumerate(files, 1):
                self._check()
                self._update(index=i, filename=name, received=0, size=0, resumed=0, workers=0,
                             speed_bps=0, active_source="", phase="verifying")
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
                download = Download(path, SHA256[name], threads, urlopen, self._check, self._update)
                download.run(sources_for(name, source), auto=source == "auto")
            self._update(state="done", pausing=False)
        except Paused:
            self._update(state="paused", pausing=False)
        except Exception as exc:
            self._update(state="failed", pausing=False, error=str(exc)[:400])
