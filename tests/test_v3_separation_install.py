"""Resource-panel regression tests. No internet, GPU or model weights required."""
import hashlib
import io
import json
import time
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from app.services import separation_install as si
from app.services.offline_manifest import RESOURCE_MANIFEST

URL = "/api/v3/separation_models"
CONFIRM = {"X-VCA-Install": "1"}


class Download(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


@pytest.fixture
def files(monkeypatch):
    monkeypatch.delenv("VCA_OFFLINE_MODE", raising=False)
    monkeypatch.delenv("AUDIO_SEPARATOR_MODEL_DIR", raising=False)
    blobs = {name: name.encode() for pair in si.MODELS.values() for name in pair}
    weight, config = si.MODELS["bs_roformer_main"]
    blobs[si.CATALOG] = json.dumps({"roformer_download_list": {"BS": {weight: config}}}).encode()
    monkeypatch.setattr(si, "SHA256", {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()})
    return blobs


def finish(get_state):
    for _ in range(300):
        result = get_state()
        if result["state"] != "running":
            return result
        time.sleep(0.01)
    pytest.fail("installer didn't finish")


def test_api_install_missing_single_then_all(tmp_path, files, monkeypatch):
    calls = []

    def fetch(url, **kw):
        name = url.rsplit("/", 1)[-1]
        calls.append(name)
        return Download(files[name])

    monkeypatch.setattr(si, "urlopen", fetch)
    app = create_app(data_dir=tmp_path, db_path=tmp_path / "vca.db", v3_auto_recover=False)
    folder = app.state.dirs["models_cache"] / "audio_separator"
    with TestClient(app) as client:
        assert client.post(URL).status_code == 400
        assert client.post(URL, headers={**CONFIRM, "Origin": "https://other.example"}).status_code == 403
        assert client.post(URL + "?model_id=unknown", headers=CONFIRM).status_code == 400
        client.put("/api/v3/offline_mode?enabled=true")
        assert client.post(URL, headers=CONFIRM).status_code == 409
        assert calls == []
        client.put("/api/v3/offline_mode?enabled=false")
        assert client.post(URL + "?model_id=mel_roformer_karaoke", headers=CONFIRM).status_code == 202
        assert finish(lambda: client.get(URL).json())["state"] == "done"
        assert len(calls) == 3
        assert client.post(URL, headers=CONFIRM).status_code == 202
        assert finish(lambda: client.get(URL).json())["state"] == "done"
        assert len(calls) == 7
        assert client.post(URL, headers=CONFIRM).json() == {"state": "done"}
        assert len(calls) == 7
        assert client.get("/api/v3/offline_status").json()["tiers"]["full_song_separation"]["ready"]
        assert {p.name for p in folder.iterdir()} == set(files)
        (folder / si.MODELS["mel_roformer_karaoke"][1]).unlink()
        assert not client.get("/api/v3/offline_status").json()["tiers"]["full_song_separation"]["ready"]
        assert client.post(URL, headers=CONFIRM).status_code == 202
        assert finish(lambda: client.get(URL).json())["state"] == "done"
        assert len(calls) == 8


def test_corruption_retry_and_existing_file_protection(files, tmp_path, monkeypatch):
    installer = si.SeparationInstaller(tmp_path, lambda: False)
    key = "mel_roformer_dereverb"
    weight, config = si.MODELS[key]
    bad = {**files, weight: b"wrong content"}
    monkeypatch.setattr(si, "urlopen", lambda url, **kw: Download(bad[url.split("/")[-1]]))
    installer.start([key])
    assert finish(installer.snapshot)["state"] == "failed"
    assert not (installer.folder / weight).exists()
    assert (installer.folder / config).read_bytes() == files[config]
    bad[weight] = files[weight]
    installer.start([key])
    assert finish(installer.snapshot)["state"] == "done"
    (installer.folder / weight).write_bytes(b"local")
    installer.start([key])
    assert finish(installer.snapshot)["state"] == "failed"
    assert (installer.folder / weight).read_bytes() == b"local"


def test_offline_during_install_stops_and_releases_slot(files, tmp_path, monkeypatch):
    offline, waiting, release = Event(), Event(), Event()

    def fetch(*args, **kwargs):
        waiting.set()
        assert release.wait(3)
        return Download(files[si.CATALOG])

    monkeypatch.setattr(si, "urlopen", fetch)
    installer = si.SeparationInstaller(tmp_path, offline.is_set)
    installer.start(list(si.MODELS))
    assert waiting.wait(2)
    with pytest.raises(RuntimeError):
        installer.start(list(si.MODELS))
    offline.set()
    release.set()
    assert finish(installer.snapshot)["state"] == "failed"
    assert list(installer.folder.iterdir()) == []


def test_manifest_matches_pinned_files():
    for key, (name, config) in si.MODELS.items():
        resource = next(item for item in RESOURCE_MANIFEST if item["id"] == key)
        assert resource["rel_path"] == f"audio_separator/{name}"
        assert len(si.SHA256[name]) == len(si.SHA256[config]) == 64
