"""P0 automated tests: SQLite WAL, HTTP Range 206 streaming, Worker CLI, and 3-way Dispatchers."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db.repo import SQLiteRepo
from app.dispatchers.autodl_ssh import AutoDLSSHDispatcher
from app.dispatchers.colab_drive import ColabDriveDispatcher
from app.dispatchers.local_runner import LocalSubprocessDispatcher
from app.server import create_app
from worker.vram_guard import VRAMGuard, recommend_rvc_batch_size


def test_sqlite_wal_and_crud(tmp_path: Path) -> None:
    repo = SQLiteRepo(tmp_path / "test.sqlite3")
    assert repo.get_journal_mode() == "wal"

    nodes = repo.list_compute_nodes()
    assert len(nodes) == 1
    assert nodes[0]["id"] == "node_local"
    assert nodes[0]["is_active"] is True

    colab = repo.upsert_compute_node(
        name="Colab L4",
        node_type="colab_drive",
        config={"drive_root": str(tmp_path / "gdrive")},
        is_active=True,
    )
    assert colab["is_active"] is True
    assert repo.get_active_compute_node()["id"] == colab["id"]

    ds = repo.create_dataset("歌手干声A")
    assert ds["status"] == "draft"
    ds2 = repo.update_dataset(ds["id"], total_song_sec=300.0, total_speech_sec=60.0, speech_ratio=0.2)
    assert ds2["speech_ratio"] == pytest.approx(0.2)

    mdl = repo.create_model(name="歌手A_48k", sample_rate=48000, dataset_id=ds["id"])
    assert mdl["is_default"] is True

    prj = repo.create_project(name="测试翻唱", model_id=mdl["id"])
    assert prj["model_id"] == mdl["id"]

    job = repo.create_job(job_type="echo", payload={"msg": "你好"}, project_id=prj["id"], node_id=colab["id"])
    updated = repo.update_job(
        job["id"],
        status="running",
        stage="work",
        progress=42.5,
        append_log={"level": "info", "message": "处理中"},
    )
    assert updated["progress"] == pytest.approx(42.5)
    assert len(updated["logs"]) == 1


def test_http_range_206_audio_streaming(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "db.sqlite3", data_dir=tmp_path / "data")
    client = TestClient(app)

    # Create a fake WAV file with known deterministic bytes
    audio_path = tmp_path / "测试 音频.wav"
    payload = bytes(range(256)) * 40  # 10240 bytes
    audio_path.write_bytes(payload)

    # Full request -> 200 OK + Accept-Ranges
    r_full = client.get("/api/audio/stream", params={"path": str(audio_path)})
    assert r_full.status_code == 200
    assert r_full.headers.get("accept-ranges") == "bytes"
    assert r_full.content == payload

    # Partial range -> 206 Partial Content
    r_part = client.get(
        "/api/audio/stream",
        params={"path": str(audio_path)},
        headers={"Range": "bytes=100-299"},
    )
    assert r_part.status_code == 206
    assert r_part.headers["content-range"] == f"bytes 100-299/{len(payload)}"
    assert r_part.headers["content-length"] == "200"
    assert r_part.content == payload[100:300]

    # Suffix range -> 206
    r_suffix = client.get(
        "/api/audio/stream",
        params={"path": str(audio_path)},
        headers={"Range": "bytes=-64"},
    )
    assert r_suffix.status_code == 206
    assert r_suffix.content == payload[-64:]

    # Out-of-bounds range -> 416
    r_bad = client.get(
        "/api/audio/stream",
        params={"path": str(audio_path)},
        headers={"Range": "bytes=999999-1000000"},
    )
    assert r_bad.status_code == 416


def test_local_dispatcher_worker_cli_contract(tmp_path: Path) -> None:
    # Include Chinese + space in work_dir to verify Red Line #6
    work_dir = tmp_path / "中文 路径 job"
    dispatcher = LocalSubprocessDispatcher({"python_executable": sys.executable})
    health = dispatcher.health_check()
    assert health["ok"] is True
    assert health["node_type"] == "local"

    events: list[tuple[str, float, str]] = []
    res = dispatcher.submit(
        {
            "job_id": "job_echo_001",
            "job_type": "echo",
            "payload": {"hello": "世界"},
            "work_dir": str(work_dir),
            "models_cache_dir": str(tmp_path / "models_cache"),
        },
        progress_cb=lambda stage, prog, msg, lvl: events.append((stage, prog, msg)),
    )
    assert res["ok"] is True, res
    assert res["output"]["echo"]["hello"] == "世界"
    assert any(stage == "done" and prog == 100.0 for stage, prog, _ in events)


def test_websocket_job_stream(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "db.sqlite3", data_dir=tmp_path / "data")
    client = TestClient(app)
    job = app.state.repo.create_job(job_type="echo", payload={"k": "v"})
    with client.websocket_connect(f"/ws/jobs/{job['id']}") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "job_update"
        assert msg["job"]["id"] == job["id"]


def test_colab_drive_dispatcher_and_notebook_compliance(tmp_path: Path) -> None:
    drive_root = tmp_path / "GoogleDrive" / "VCA-Studio"
    src_file = tmp_path / "input.wav"
    src_file.write_bytes(b"RIFF0000WAVE")
    local_out = tmp_path / "local_out"

    dispatcher = ColabDriveDispatcher({"drive_root": str(drive_root), "poll_interval_sec": 0.05})
    assert dispatcher.health_check()["ok"] is True

    # Background thread simulating the Colab L4 notebook worker loop
    def fake_colab_worker() -> None:
        inbox_job = drive_root / "jobs_inbox" / "job_colab_1" / "job.json"
        deadline = time.monotonic() + 5.0
        while not inbox_job.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert inbox_job.is_file()
        spec = json.loads(inbox_job.read_text(encoding="utf-8"))
        assert spec["payload"]["input_path"] == "inputs/input.wav"

        pfile = drive_root / "jobs_progress" / "job_colab_1.jsonl"
        pfile.write_text(
            json.dumps({"stage": "processing", "progress": 60.0, "message": "L4 running"}) + "\n",
            encoding="utf-8",
        )

        out_dir = drive_root / "jobs_outbox" / "job_colab_1"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = out_dir / "result_vocal.wav"
        out_wav.write_bytes(b"RIFF1111WAVE")
        (out_dir / "result.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "job_id": "job_colab_1",
                    "status": "succeeded",
                    "output": {"vocal_path": "result_vocal.wav"},
                }
            ),
            encoding="utf-8",
        )

    t = threading.Thread(target=fake_colab_worker, daemon=True)
    t.start()
    progress_seen: list[float] = []
    res = dispatcher.submit(
        {
            "job_id": "job_colab_1",
            "job_type": "separate",
            "payload": {"input_path": str(src_file)},
            "work_dir": str(local_out),
        },
        progress_cb=lambda s, p, m, l: progress_seen.append(p),
    )
    t.join(timeout=3.0)
    assert res["ok"] is True
    assert Path(res["output"]["vocal_path"]).is_file()
    assert 60.0 in progress_seen

    # Verify Red Line #2 on notebooks/VCA_Colab_Worker.ipynb
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "VCA_Colab_Worker.ipynb"
    nb_text = nb_path.read_text(encoding="utf-8")
    nb_json = json.loads(nb_text)
    assert nb_json["nbformat"] == 4
    assert "drive.mount" in nb_text
    assert "jobs_inbox" in nb_text and "jobs_outbox" in nb_text
    for forbidden in ("cloudflared", "ngrok", "localtunnel"):
        assert forbidden not in nb_text.lower()


def test_autodl_dispatcher_sftp_sync_and_autoshutdown(tmp_path: Path) -> None:
    class FakeSFTP:
        def __init__(self) -> None:
            self.uploaded: list[tuple[str, str]] = []
            self.downloaded: list[tuple[str, str]] = []
            self.dirs: set[str] = set()

        def stat(self, path: str) -> None:
            if path not in self.dirs:
                raise IOError("missing")

        def mkdir(self, path: str) -> None:
            self.dirs.add(path)

        def put(self, local_p: str, remote_p: str) -> None:
            self.uploaded.append((local_p, remote_p))

        def get(self, remote_p: str, local_p: str) -> None:
            self.downloaded.append((remote_p, local_p))
            Path(local_p).write_bytes(b"downloaded")

    class FakeSSH:
        def __init__(self) -> None:
            self.commands: list[str] = []

        def exec_command(self, cmd: str) -> None:
            self.commands.append(cmd)

    src = tmp_path / "song.wav"
    src.write_bytes(b"audio")
    disp = AutoDLSSHDispatcher({"host": "example.autodl.com", "auto_shutdown": True})
    sftp = FakeSFTP()
    rewritten = disp._sync_inputs(sftp, {"input_path": str(src)}, "/root/autodl-tmp/inputs")
    assert rewritten["input_path"] == "/root/autodl-tmp/inputs/song.wav"
    assert len(sftp.uploaded) == 1

    out_dir = tmp_path / "down"
    out = disp._sync_outputs(sftp, {"output_path": "/root/autodl-tmp/out/final.wav"}, out_dir)
    assert Path(out["output_path"]).is_file()

    ssh = FakeSSH()
    disp.trigger_auto_shutdown(ssh)
    assert ssh.commands == ["shutdown -h now"]


def test_vram_guard_and_hardware_batch_recommendation() -> None:
    with VRAMGuard("test_stage") as guard:
        guard.track({"dummy": [1, 2, 3]})
    assert recommend_rvc_batch_size(8.0) == (4, True)
    assert recommend_rvc_batch_size(24.0) == (14, True)


def test_red_line_10_app_never_imports_worker() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for py_file in (repo_root / "app").rglob("*.py"):
        if py_file.name.startswith("test_"):
            continue
        text = py_file.read_text(encoding="utf-8")
        assert "import worker" not in text and "from worker" not in text, f"Forbidden import in {py_file}"
