"""Resource-panel regression tests. No internet, GPU or model weights required."""
import hashlib
import io
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from app.services import range_download as rd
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
    calls, probes = [], []

    def fetch(url, **kw):
        name = getattr(url, "full_url", url).rsplit("/", 1)[-1]
        (calls if isinstance(url, str) else probes).append(name)
        return Download(files[name])

    monkeypatch.setattr(si, "urlopen", fetch)
    app = create_app(data_dir=tmp_path, db_path=tmp_path / "vca.db", v3_auto_recover=False)
    folder = app.state.dirs["models_cache"] / "audio_separator"
    with TestClient(app) as client:
        assert client.post(URL).status_code == 400
        assert client.post(URL, headers={**CONFIRM, "Origin": "https://other.example"}).status_code == 403
        assert client.post(URL + "?model_id=unknown", headers=CONFIRM).status_code == 400
        assert client.post(URL + "?source=http://other", headers=CONFIRM).status_code == 422
        for count in [0, 9]:
            assert client.post(URL + f"?threads={count}", headers=CONFIRM).status_code == 422
        assert client.post(URL + "/pause").status_code == 400
        assert client.post(URL + "/pause", headers={**CONFIRM, "Origin": "https://other.example"}).status_code == 403
        client.put("/api/v3/offline_mode?enabled=true")
        assert client.post(URL, headers=CONFIRM).status_code == 409
        assert calls == probes == []
        client.put("/api/v3/offline_mode?enabled=false")
        assert client.post(URL + "?model_id=mel_roformer_karaoke&source=direct", headers=CONFIRM).status_code == 202
        assert finish(lambda: client.get(URL).json())["state"] == "done"
        assert len(calls) == 3
        assert client.post(URL + "?source=direct", headers=CONFIRM).status_code == 202
        assert finish(lambda: client.get(URL).json())["state"] == "done"
        assert len(calls) == 7
        assert client.post(URL, headers=CONFIRM).json() == {"state": "done"}
        assert len(calls) == 7
        assert client.get("/api/v3/offline_status").json()["tiers"]["full_song_separation"]["ready"]
        assert {p.name for p in folder.iterdir()} == set(files)
        (folder / si.MODELS["mel_roformer_karaoke"][1]).unlink()
        assert not client.get("/api/v3/offline_status").json()["tiers"]["full_song_separation"]["ready"]
        assert client.post(URL + "?source=direct", headers=CONFIRM).status_code == 202
        assert finish(lambda: client.get(URL).json())["state"] == "done"
        assert len(calls) == 8
        assert sorted(probes) == sorted(pair[0] for pair in si.MODELS.values())


def test_corruption_retry_and_existing_file_protection(files, tmp_path, monkeypatch):
    installer = si.SeparationInstaller(tmp_path, lambda: False)
    key = "mel_roformer_dereverb"
    weight, config = si.MODELS[key]
    bad = {**files, weight: b"wrong content"}
    monkeypatch.setattr(si, "urlopen", lambda url, **kw: Download(bad[getattr(url, "full_url", url).split("/")[-1]]))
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


def test_source_selection_and_original_filenames():
    for name in si.SHA256:
        direct = si.sources_for(name, "direct")
        assert all(url.startswith(("https://github.com/", "https://raw.githubusercontent.com/"))
                   for _, url in direct)
        cn = si.sources_for(name, "cn")
        assert cn[-len(direct):] == direct
        assert ("GH-Proxy", "https://gh-proxy.org/" + direct[0][1]) in cn
        if name.endswith(".ckpt"):
            assert cn[0][1].startswith("https://hf-mirror.com/") and cn[0][1].endswith(name)


@pytest.fixture
def local_server(files, monkeypatch):
    """Exercise urllib and real simultaneous TCP connections without any external requests."""
    key = "bs_roformer_main"
    weight, _ = si.MODELS[key]
    data = bytes(range(251)) * 5000
    files[weight] = data
    si.SHA256[weight] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(rd, "CHUNK", 256 * 1024)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    lock = Lock()
    stats = {"peak": 0, "active": 0, "requests": [], "mode": "ok"}
    blocked, release = Event(), Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            name = self.path.split("/")[-1]
            body = files[name]
            header = self.headers.get("Range")
            mode = stats["mode"]
            if not header or mode == "single":
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass  # The range probe closes a 200 response without reading its body.
                return
            first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", header).groups())
            last = min(last, len(body) - 1)
            probe = first == 0 and last in (0, 65535)
            if not probe:
                with lock:
                    stats["requests"].append((first, last))
                    stats["active"] += 1
                    stats["peak"] = max(stats["peak"], stats["active"])
            try:
                self.send_response(206)
                reported = first + int(mode == "wrong_range" and not probe)
                self.send_header("Content-Range", f"bytes {reported}-{last}/{len(body)}")
                self.send_header("Content-Length", str(last - first + 1))
                self.end_headers()
                payload = body[first:last + 1]
                if not probe:
                    time.sleep(0.03)
                    if mode == "block" and first >= rd.CHUNK:
                        blocked.set()
                        release.wait(2)
                    if mode == "drop":
                        payload = payload[:16384]
                    if mode == "bad":
                        payload = b"x" * len(payload)
                self.wfile.write(payload)
            except OSError:
                pass
            finally:
                if not probe:
                    with lock:
                        stats["active"] -= 1

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    base = f"http://127.0.0.1:{srv.server_port}/"
    monkeypatch.setattr(si, "sources_for", lambda name, mode: [("local", base + name)])
    thread = Thread(target=srv.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
    thread.start()
    try:
        yield key, weight, data, stats, blocked, release
    finally:
        release.set()
        srv.shutdown()
        srv.server_close()
        thread.join(2)


def test_parallel_pause_restart_reuses_finished_ranges(tmp_path, local_server):
    key, weight, data, stats, blocked, release = local_server
    first = si.SeparationInstaller(tmp_path, lambda: False)
    stats["mode"] = "block"
    first.start([key], threads=3)
    assert blocked.wait(2)
    for _ in range(200):
        if first.snapshot()["received"] >= rd.CHUNK:
            break
        time.sleep(.01)
    assert first.snapshot()["received"] == rd.CHUNK
    first.pause()
    release.set()
    assert finish(first.snapshot)["state"] == "paused"
    assert 2 <= stats["peak"] <= 3
    assert not (first.folder / weight).exists()
    stats.update(mode="ok", requests=[])
    second = si.SeparationInstaller(tmp_path, lambda: False)
    second.start([key], source="direct", threads=2)
    result = finish(second.snapshot)
    assert result["state"] == "done" and result["resumed"] >= rd.CHUNK
    assert all(start >= rd.CHUNK for start, _ in stats["requests"])
    assert (second.folder / weight).read_bytes() == data
    assert not list(second.folder.glob(".vca-parts-*"))


def test_truncated_socket_resumes_inside_chunk(tmp_path, local_server):
    key, weight, data, stats, _, _ = local_server
    installer = si.SeparationInstaller(tmp_path, lambda: False)
    stats["mode"] = "drop"
    installer.start([key], threads=1)
    assert finish(installer.snapshot)["state"] == "failed"
    assert not (installer.folder / weight).exists()
    assert [start for start, _ in stats["requests"]] == [0, 16384]
    stats.update(mode="ok", requests=[])
    installer.start([key], threads=1)
    status = finish(installer.snapshot)
    assert status["state"] == "done" and status["resumed"] == 32768
    assert stats["requests"][0][0] == 32768
    assert (installer.folder / weight).read_bytes() == data


def test_reject_invalid_ranges_and_bad_checksum_then_fallback_to_200(tmp_path, local_server):
    key, weight, data, stats, _, _ = local_server
    installer = si.SeparationInstaller(tmp_path, lambda: False)
    for mode in ["wrong_range", "bad"]:
        stats["mode"] = mode
        installer.start([key])
        assert finish(installer.snapshot)["state"] == "failed"
        assert not (installer.folder / weight).exists()
    assert not list(installer.folder.glob(".vca-parts-*"))
    stats.update(mode="single", requests=[])
    installer.start([key])
    status = finish(installer.snapshot)
    assert status["state"] == "done" and status["workers"] == 1
    assert not stats["requests"]
    assert (installer.folder / weight).read_bytes() == data


def test_probe_race_and_failover_keep_partial_bytes(tmp_path):
    data = b"0123456789" * 10000
    digest = hashlib.sha256(data).hexdigest()
    dest = tmp_path / "example.ckpt"
    starts, updates = [], []
    picked = Event()

    def fetch(req, **kwargs):
        url = req.full_url
        first, last = map(int, req.get_header("Range")[6:].split("-"))
        if last in (0, 65535):
            if last and url.endswith("slow"):
                assert picked.wait(2)
            payload = data[:last + 1]
        else:
            starts.append((url, first))
            picked.set()
            payload = data[first:first + 1000] if url.endswith("fast") else data[first:]
        result = Download(payload)
        result.headers = {"Content-Range": f"bytes {first}-{last}/{len(data)}",
                          "Content-Length": str(last - first + 1)}
        result.status = 206
        return result

    sources = [("slow", "https://example.org/slow"), ("fast", "https://example.org/fast")]
    job = rd.Download(dest, digest, 3, fetch, lambda: None, lambda **values: updates.append(values))
    job.run(sources, auto=True)
    assert starts == [(sources[1][1], 0), (sources[1][1], 1000), (sources[0][1], 2000)]
    assert any(fields.get("resumed") == 2000 for fields in updates)
    assert dest.read_bytes() == data
