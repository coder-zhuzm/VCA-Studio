"""M2-01 regression tests: persistent V3 cover queue, idempotency, cancellation, late-event guard, and restart recovery."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from worker.pipelines.separate import StemSelectionError


def _make_wav(path: Path, dur: float = 0.6, sr: int = 48000, freq: float = 440.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def test_m2_01_submit_three_cancel_second_first_and_third_run_once(tmp_path: Path) -> None:
    """Acceptance: submit 3 songs, cancel #2 while #1 runs -> #1 and #3 each run once, #2 never completes."""
    gate_first = threading.Event()
    started_first = threading.Event()
    executed: dict[str, list[str]] = {}

    def stage_runner(stage: str, cov: dict[str, Any], _cb: Any) -> dict[str, Any]:
        cid = cov["id"]
        executed.setdefault(cid, []).append(stage)
        out_dir = tmp_path / "artifacts" / cid
        out_dir.mkdir(parents=True, exist_ok=True)
        if cov["title"] == "Song_1" and stage == "prepare":
            started_first.set()
            gate_first.wait(timeout=5.0)
        if stage == "prepare":
            p = _make_wav(out_dir / "lead_dry.wav")
            return {"output_path": str(p), "artifacts": {"lead_dry": str(p)}}
        if stage == "base_convert":
            p = _make_wav(out_dir / "direct_vocal_a.wav")
            return {"output_path": str(p), "artifacts": {"direct_vocal_a": str(p), "active_export_path": str(p)}}
        return {"output_path": "", "artifacts": {}}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=stage_runner, v3_auto_recover=False)
    client = TestClient(app)

    wav1 = _make_wav(tmp_path / "song1_干声.wav")
    wav2 = _make_wav(tmp_path / "song2_干声.wav")
    wav3 = _make_wav(tmp_path / "song3_干声.wav")

    r1 = client.post("/api/v3/covers", json={"title": "Song_1", "source_audio_path": str(wav1), "auto_refine": False}).json()
    assert started_first.wait(timeout=3.0)
    r2 = client.post("/api/v3/covers", json={"title": "Song_2", "source_audio_path": str(wav2), "auto_refine": False}).json()
    r3 = client.post("/api/v3/covers", json={"title": "Song_3", "source_audio_path": str(wav3), "auto_refine": False}).json()

    c1, c2, c3 = r1["cover"]["id"], r2["cover"]["id"], r3["cover"]["id"]

    # Cancel Song_2 while queued behind Song_1
    rc = client.post(f"/api/v3/covers/{c2}/cancel")
    assert rc.status_code == 200
    assert rc.json()["cover"]["status"] == "cancelled"

    gate_first.set()
    assert app.state.v3_orchestrator.wait_until_idle(timeout=10.0)

    s1 = client.get(f"/api/v3/covers/{c1}").json()["cover"]
    s2 = client.get(f"/api/v3/covers/{c2}").json()["cover"]
    s3 = client.get(f"/api/v3/covers/{c3}").json()["cover"]

    assert s1["status"] == "completed"
    assert s2["status"] == "cancelled"
    assert s3["status"] == "completed"

    # Song_1 and Song_3 ran prepare -> base_convert -> finalize ONCE each (skipping refine stages!)
    assert executed[c1] == ["prepare", "base_convert", "finalize"]
    assert executed.get(c2, []) == []
    assert executed[c3] == ["prepare", "base_convert", "finalize"]


def test_m2_01_idempotent_dedup_and_late_completion_rejected_after_cancel(tmp_path: Path) -> None:
    """Same client_request_id deduplicates; cancelling mid-stage rejects late stage completion."""
    stage_started = threading.Event()
    release_stage = threading.Event()

    def slow_runner(stage: str, cov: dict[str, Any], _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            stage_started.set()
            release_stage.wait(timeout=5.0)
            p = _make_wav(tmp_path / "late" / "lead_dry.wav")
            return {"output_path": str(p), "artifacts": {"lead_dry": str(p)}}
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=slow_runner, v3_auto_recover=False)
    client = TestClient(app)
    src = _make_wav(tmp_path / "input_dry.wav")

    a = client.post(
        "/api/v3/covers",
        json={"source_audio_path": str(src), "client_request_id": "req-dup-001", "auto_refine": False},
    ).json()
    b = client.post(
        "/api/v3/covers",
        json={"source_audio_path": str(src), "client_request_id": "req-dup-001", "auto_refine": False},
    ).json()
    assert a["deduplicated"] is False
    assert b["deduplicated"] is True
    assert a["cover"]["id"] == b["cover"]["id"]

    cid = a["cover"]["id"]
    assert stage_started.wait(timeout=3.0)

    # Cancel while prepare is still running
    client.post(f"/api/v3/covers/{cid}/cancel")
    # Let the in-flight worker stage finish late
    release_stage.set()
    assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

    final_cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]
    assert final_cov["status"] == "cancelled"
    assert final_cov["stages"]["prepare"]["status"] != "succeeded"


def test_m2_01_restart_recovery_skips_verified_completed_stages(tmp_path: Path) -> None:
    """After restart, already-verified stages on disk are NOT re-executed; resumes from first missing stage."""
    db_path = tmp_path / "data" / "vca_v2.sqlite3"
    src = _make_wav(tmp_path / "src_dry.wav")
    prepared_file = _make_wav(tmp_path / "data" / "prepared_lead.wav")

    # Boot 1: create cover and simulate crash right after prepare succeeded and base_convert was running
    app1 = create_app(db_path=db_path, data_dir=tmp_path / "data", v3_stage_runner=lambda *a: {}, v3_auto_recover=False)
    repo1 = app1.state.repo
    proj = repo1.create_project(name="CrashSong", source_audio_path=str(src), project_dir=str(tmp_path / "data" / "projects" / "p1"))
    cov, _ = repo1.create_v3_cover(
        project_id=proj["id"],
        title="CrashSong",
        source_audio_path=str(src),
        auto_refine=False,
        stages={
            "prepare": {"status": "succeeded", "label": "素材准备", "output_path": str(prepared_file)},
            "base_convert": {"status": "running", "label": "基础换声", "output_path": ""},
            "phrase_check": {"status": "skipped", "label": "逐句检查", "output_path": ""},
            "local_refine": {"status": "skipped", "label": "局部修复", "output_path": ""},
            "finalize": {"status": "pending", "label": "结果整理", "output_path": ""},
        },
    )
    repo1.update_v3_cover(cov["id"], status="running", artifacts={"lead_dry": str(prepared_file)})

    # Boot 2: restart app with auto_recover=True and record which stages run
    ran_stages: list[str] = []

    def recover_runner(stage: str, c: dict[str, Any], _cb: Any) -> dict[str, Any]:
        ran_stages.append(stage)
        if stage == "base_convert":
            out_a = _make_wav(tmp_path / "data" / "direct_a.wav")
            return {"output_path": str(out_a), "artifacts": {"direct_vocal_a": str(out_a), "active_export_path": str(out_a)}}
        return {}

    app2 = create_app(db_path=db_path, data_dir=tmp_path / "data", v3_stage_runner=recover_runner, v3_auto_recover=True)
    assert app2.state.v3_orchestrator.wait_until_idle(timeout=5.0)

    # prepare MUST NOT re-run because prepared_file exists and was verified!
    assert ran_stages == ["base_convert", "finalize"]
    recovered_cov = app2.state.repo.get_v3_cover(cov["id"])
    assert recovered_cov["status"] == "completed"


def test_m2_01_stem_ambiguity_pause_and_soulx_failure_degrades_to_direct_only(tmp_path: Path) -> None:
    """Stem ambiguity pauses in needs_track_selection & resumes via select_tracks; refine error keeps playable A."""
    attempts = {"prepare": 0}

    def runner(stage: str, cov: dict[str, Any], _cb: Any) -> dict[str, Any]:
        out_dir = tmp_path / "run" / cov["id"]
        if stage == "prepare":
            attempts["prepare"] += 1
            if attempts["prepare"] == 1:
                raise StemSelectionError(
                    "无法确定主唱轨",
                    stage="main",
                    model_filename="custom_sep.ckpt",
                    reason="unknown_stem_tag",
                    candidates=[{"path": "/tmp/a.wav", "filename": "a.wav"}, {"path": "/tmp/b.wav", "filename": "b.wav"}],
                )
            p = _make_wav(out_dir / "lead_dry.wav")
            return {"output_path": str(p), "artifacts": {"lead_dry": str(p)}}
        if stage == "base_convert":
            a_wav = _make_wav(out_dir / "direct_vocal_a.wav")
            return {"output_path": str(a_wav), "artifacts": {"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)}}
        if stage == "phrase_check":
            return {"output_path": "", "diagnostics": [{"phrase_id": "phr_001", "flagged": True}]}
        if stage == "local_refine":
            raise FileNotFoundError("SoulX-Singer 未部署")
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    client = TestClient(app)
    src = _make_wav(tmp_path / "full_song.wav")

    res = client.post("/api/v3/covers", json={"source_audio_path": str(src), "input_mode": "full_song", "auto_refine": True}).json()
    cid = res["cover"]["id"]
    assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

    c_paused = client.get(f"/api/v3/covers/{cid}").json()["cover"]
    assert c_paused["status"] == "needs_track_selection"
    assert len(c_paused["error_detail"]["candidates"]) == 2

    # User selects track mapping and remembers it -> resumes -> base_convert delivers A -> refine fails -> completed_direct_only!
    r_sel = client.post(
        f"/api/v3/covers/{cid}/select_tracks",
        json={"stage": "main", "model_filename": "custom_sep.ckpt", "mapping": {"vocals": "a.wav", "instrumental": "b.wav"}, "remember_mapping": True},
    )
    assert r_sel.status_code == 200
    assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

    c_done = client.get(f"/api/v3/covers/{cid}").json()["cover"]
    assert c_done["status"] == "completed_direct_only"
    assert c_done["playable_a"] is True
    assert "SoulX-Singer" in c_done["error"]

    # Playable direct A streams via HTTP Range (206)
    audio_r = client.get(f"/api/v3/covers/{cid}/audio/direct_a", headers={"Range": "bytes=0-1023"})
    assert audio_r.status_code == 206
    assert len(audio_r.content) == 1024

    # WebSocket snapshot check
    with client.websocket_connect("/ws/v3/covers") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "v3_snapshot"
        assert any(c["id"] == cid for c in snap["covers"])
