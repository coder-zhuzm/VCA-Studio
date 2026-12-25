"""M4-01 tests: Offline resource tiers, network guards, bundle importer, and V2 DB/artifact compatibility."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from scripts.import_offline_bundle import import_offline_bundle
from worker.cli import execute_job_file
from worker.pipelines.separate import run_separate_pipeline
from worker.pipelines.transcribe_score import _run_chinese_asr


def _write_sine_wav(path: Path, *, dur_sec: float = 1.5, freq: float = 261.63, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    audio = 0.25 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return path


def _wait_cover_terminal(client: TestClient, cover_id: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/v3/covers/{cover_id}")
        assert resp.status_code == 200
        cov = resp.json()["cover"]
        if cov["status"] in ("completed", "completed_direct_only", "failed", "cancelled", "needs_stem_mapping"):
            return cov
        time.sleep(0.05)
    raise AssertionError(f"Cover {cover_id} did not reach terminal state within {timeout}s")


def test_legacy_v2_sqlite_migration_and_artifact_isolation(tmp_path: Path) -> None:
    """Opening an existing V2-only SQLite database adds V3 tables without breaking V2 rows or project files."""
    data_dir = tmp_path / "data"
    db_path = data_dir / "vca_v2.sqlite3"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Create a pure V2 schema (without v3_* tables) and seed legacy records
    v2_proj_dir = data_dir / "projects" / "proj_v2_legacy"
    (v2_proj_dir / "stems").mkdir(parents=True, exist_ok=True)
    legacy_lead = _write_sine_wav(v2_proj_dir / "stems" / "lead_dry.wav", dur_sec=1.0)
    legacy_score = v2_proj_dir / "score.json"
    legacy_score.write_text(json.dumps({"version": 1, "phrases": [{"id": "p1"}]}, ensure_ascii=False), encoding="utf-8")
    legacy_score_bytes = legacy_score.read_bytes()

    legacy_pth = data_dir / "models" / "mdl_v2_legacy" / "singer.pth"
    legacy_pth.parent.mkdir(parents=True, exist_ok=True)
    legacy_pth.write_bytes(b"legacy-v2-weights")

    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA foreign_keys = ON;
        CREATE TABLE compute_nodes (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            node_type TEXT NOT NULL CHECK (node_type IN ('local', 'autodl_ssh', 'colab_drive')),
            config_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'idle',
            is_active INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE datasets (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'draft',
            files_json TEXT NOT NULL DEFAULT '[]',
            qc_report_json TEXT NOT NULL DEFAULT '{}',
            output_dir TEXT NOT NULL DEFAULT '',
            total_song_sec REAL NOT NULL DEFAULT 0.0,
            total_speech_sec REAL NOT NULL DEFAULT 0.0,
            speech_ratio REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE models (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            framework TEXT NOT NULL DEFAULT 'rvc_v2',
            sample_rate INTEGER NOT NULL DEFAULT 48000,
            checkpoint_path TEXT NOT NULL DEFAULT '',
            index_path TEXT NOT NULL DEFAULT '',
            profile_json TEXT NOT NULL DEFAULT '{}',
            dataset_id TEXT,
            status TEXT NOT NULL DEFAULT 'ready',
            is_default INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL
        );
        CREATE TABLE projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            source_audio_path TEXT NOT NULL DEFAULT '',
            model_id TEXT,
            status TEXT NOT NULL DEFAULT 'created',
            stems_json TEXT NOT NULL DEFAULT '{}',
            score_json TEXT NOT NULL DEFAULT '{}',
            mix_params_json TEXT NOT NULL DEFAULT '{}',
            output_path TEXT NOT NULL DEFAULT '',
            project_dir TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE SET NULL
        );
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            project_id TEXT,
            dataset_id TEXT,
            model_id TEXT,
            job_type TEXT NOT NULL,
            node_id TEXT,
            status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'cancelled')),
            stage TEXT NOT NULL DEFAULT 'queued',
            progress REAL NOT NULL DEFAULT 0.0,
            payload_json TEXT NOT NULL DEFAULT '{}',
            result_json TEXT NOT NULL DEFAULT '{}',
            error TEXT NOT NULL DEFAULT '',
            logs_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE SET NULL,
            FOREIGN KEY (node_id) REFERENCES compute_nodes(id) ON DELETE SET NULL
        );
        CREATE TABLE settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL DEFAULT 'null',
            updated_at TEXT NOT NULL
        );
        """
    )
    now = "2026-01-01T00:00:00+00:00"
    conn.execute(
        "INSERT INTO compute_nodes VALUES (?,?,?,?,?,?,?,?)",
        ("node_local", "Local GPU", "local", "{}", "idle", 1, now, now),
    )
    conn.execute(
        "INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        ("mdl_v2_legacy", "LegacySinger", "rvc_v2", 48000, str(legacy_pth), "", "{}", None, "ready", 1, now, now),
    )
    conn.execute(
        "INSERT INTO projects VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "proj_v2_legacy",
            "LegacyV2Song",
            str(legacy_lead),
            "mdl_v2_legacy",
            "ready",
            json.dumps({"lead_dry": str(legacy_lead)}),
            "{}",
            "{}",
            "",
            str(v2_proj_dir),
            now,
            now,
        ),
    )
    conn.execute(
        "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("job_v2_legacy", "proj_v2_legacy", None, None, "separate", "node_local", "succeeded", "done", 100.0, "{}", "{}", "", "[]", now, now),
    )
    conn.commit()
    conn.close()

    # Boot V3 app against the legacy V2 DB
    def fake_stage_runner(stage: str, cover: dict[str, Any], progress_cb: Any) -> dict[str, Any]:
        pdir = data_dir / "projects" / cover["project_id"] / "v3"
        pdir.mkdir(parents=True, exist_ok=True)
        if stage == "prepare":
            return {"input_mode": "dry_vocal", "artifacts": {"lead_dry": cover["source_audio_path"]}}
        if stage == "base_convert":
            out_a = _write_sine_wav(pdir / "direct_vocal_a.wav", dur_sec=1.0, freq=330.0)
            return {"artifacts": {"direct_vocal_a": str(out_a)}}
        if stage == "finalize":
            out_exp = _write_sine_wav(pdir / "export_v1.wav", dur_sec=1.0, freq=330.0)
            return {"artifacts": {"final_export_wav": str(out_exp)}}
        return {}

    app = create_app(db_path=db_path, data_dir=data_dir, v3_stage_runner=fake_stage_runner, v3_auto_recover=False)
    with TestClient(app) as client:
        # Legacy V2 rows must remain intact and accessible through V2 endpoints
        models = client.get("/api/models").json()["models"]
        assert any(m["id"] == "mdl_v2_legacy" and m["name"] == "LegacySinger" for m in models)

        projects = client.get("/api/projects").json()["projects"]
        assert any(p["id"] == "proj_v2_legacy" and p["name"] == "LegacyV2Song" for p in projects)

        jobs = client.get("/api/jobs").json()["jobs"]
        assert any(j["id"] == "job_v2_legacy" and j["status"] == "succeeded" for j in jobs)

        # Create a V3 cover reusing the legacy singer model
        dry_src = _write_sine_wav(tmp_path / "new_dry.wav", dur_sec=1.0)
        res = client.post(
            "/api/v3/covers",
            json={
                "source_audio_path": str(dry_src),
                "model_id": "mdl_v2_legacy",
                "input_mode": "dry_vocal",
                "auto_refine": False,
                "name": "V3Cover",
            },
        )
        assert res.status_code == 200
        cov = _wait_cover_terminal(client, res.json()["cover"]["id"])
        assert cov["status"] == "completed"
        assert "/v3/" in cov["artifacts"]["direct_vocal_a"].replace("\\", "/")

    # Legacy V2 project artifacts must be completely untouched
    assert legacy_score.read_bytes() == legacy_score_bytes
    assert legacy_lead.is_file()


def test_offline_mode_blocks_online_lyrics_and_cloud_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Enabling offline_mode blocks /api/lyrics/* and non-local compute node dispatch."""
    monkeypatch.delenv("VCA_OFFLINE_MODE", raising=False)
    data_dir = tmp_path / "data"
    app = create_app(db_path=data_dir / "vca.sqlite3", data_dir=data_dir, v3_auto_recover=False)

    with TestClient(app) as client:
        # Turn on offline mode via V3 endpoint
        r_on = client.put("/api/v3/offline_mode?enabled=true")
        assert r_on.status_code == 200
        assert r_on.json()["offline_mode"] is True
        assert r_on.json()["network_guards"] == {
            "online_lyric_search_blocked": True,
            "cloud_dispatch_blocked": True,
            "implicit_hf_download_blocked": True,
        }

        # Reflected in V2 /api/settings as well
        assert client.get("/api/settings").json()["settings"]["offline_mode"] is True

        # Online lyric endpoints must fail fast with 503
        assert client.get("/api/lyrics/search?q=晴天").status_code == 503
        assert client.get("/api/lyrics/fetch?mid=12345").status_code == 503

        # Register a cloud AutoDL node and try dispatching a job -> blocked with 503
        r_node = client.post(
            "/api/nodes",
            json={
                "id": "node_cloud_test",
                "name": "AutoDL Cloud",
                "node_type": "autodl_ssh",
                "config": {"ssh_host": "example.invalid", "ssh_port": 22},
                "is_active": False,
            },
        )
        assert r_node.status_code == 200
        r_job = client.post(
            "/api/jobs",
            json={"job_type": "echo", "payload": {"msg": "hi"}, "node_id": "node_cloud_test"},
        )
        assert r_job.status_code == 503
        assert "离线模式" in r_job.json()["detail"]

        # Toggle offline mode back off via /api/settings
        r_off = client.put("/api/settings", json={"offline_mode": False})
        assert r_off.status_code == 200
        assert r_off.json()["settings"]["offline_mode"] is False


def test_offline_mode_worker_guards_prevent_implicit_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker separate/ASR pipelines and CLI refuse online downloads when offline_mode is enabled."""
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("VCA_OFFLINE_MODE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    wav = _write_sine_wav(tmp_path / "song.wav", dur_sec=1.0)
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir(parents=True, exist_ok=True)

    # 1. Separate pipeline must fail with FileNotFoundError instead of downloading missing weights
    with pytest.raises(FileNotFoundError) as exc_info:
        run_separate_pipeline(
            {
                "input_path": str(wav),
                "output_dir": str(tmp_path / "stems"),
                "models_cache_dir": str(empty_cache),
                "offline_mode": True,
            }
        )
    assert "离线模式" in str(exc_info.value)
    assert "model_bs_roformer" in str(exc_info.value)

    # 2. Whisper ASR in offline mode with empty whisper cache returns "" cleanly & does not set HF_ENDPOINT
    logs: list[str] = []
    text = _run_chinese_asr(
        wav,
        models_cache_dir=str(empty_cache),
        progress_cb=lambda _s, _p, msg, _l: logs.append(msg),
        offline_mode=True,
    )
    assert text == ""
    assert any("离线模式" in m for m in logs)
    assert "HF_ENDPOINT" not in os.environ

    # 3. worker.cli.execute_job_file exports offline env vars when payload.offline_mode is True
    job_path = tmp_path / "job_offline_echo.json"
    result_path = tmp_path / "result_offline_echo.json"
    job_path.write_text(
        json.dumps(
            {
                "job_id": "job_off_1",
                "job_type": "echo",
                "payload": {"offline_mode": True, "ping": 1},
                "work_dir": str(tmp_path / "work"),
                "models_cache_dir": str(empty_cache),
                "device": "cpu",
            }
        ),
        encoding="utf-8",
    )
    res = execute_job_file(job_path, result_path=result_path)
    assert res["ok"] is True
    assert os.environ.get("VCA_OFFLINE_MODE") == "1"
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def test_offline_status_matrix_license_manifest_and_bundle_importer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 3-tier offline matrix, SOME CC BY-NC-SA 4.0 license warning, and safe ZIP bundle import."""
    monkeypatch.delenv("VCA_MODELS_CACHE", raising=False)
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    data_dir = tmp_path / "data"
    app = create_app(db_path=data_dir / "vca.sqlite3", data_dir=data_dir, v3_auto_recover=False)
    cache_dir = app.state.dirs["models_cache"]

    with TestClient(app) as client:
        # Initially empty cache -> all 3 tiers not ready
        s0 = client.get("/api/v3/offline_status").json()
        assert s0["ok"] is True
        assert set(s0["tiers"].keys()) == {"direct_rvc", "full_song_separation", "auto_refine"}
        assert s0["tiers"]["direct_rvc"]["ready"] is False
        assert s0["tiers"]["full_song_separation"]["ready"] is False
        assert s0["tiers"]["auto_refine"]["ready"] is False

        # License notices must highlight SOME CC BY-NC-SA 4.0 non-commercial notice
        some_notices = [n for n in s0["license_notices"] if n["id"] == "some_midi"]
        assert len(some_notices) == 1
        assert "CC BY-NC-SA 4.0" in some_notices[0]["license"]
        assert some_notices[0]["commercial_ok"] is False

        # Build a local ZIP offline bundle containing direct_rvc + full_song_separation weights
        bundle_zip = tmp_path / "offline_pack.zip"
        with zipfile.ZipFile(bundle_zip, "w") as zf:
            zf.writestr("models_cache/rmvpe/rmvpe.pt", b"rmvpe-bytes")
            zf.writestr("models_cache/hubert/contentvec/config.json", b'{"model_type":"hubert"}')
            zf.writestr("models_cache/hubert/contentvec/pytorch_model.bin", b"contentvec-bytes")
            zf.writestr("models_cache/audio_separator/model_bs_roformer_ep_317_sdr_12.9755.ckpt", b"bs-roformer")
            zf.writestr("models_cache/audio_separator/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", b"karaoke")
            zf.writestr("models_cache/audio_separator/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", b"dereverb")

            zf.writestr("models_cache/audio_separator/download_checks.json", json.dumps({
                "roformer_download_list": {"BS": {"model_bs_roformer_ep_317_sdr_12.9755.ckpt":
                                                 "model_bs_roformer_ep_317_sdr_12.9755.yaml"}}
            }))
            for name in ("model_bs_roformer_ep_317_sdr_12.9755.yaml",
                         "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
                         "dereverb_mel_band_roformer_anvuew.yaml"):
                zf.writestr(f"models_cache/audio_separator/{name}", b"model: {}")
        imp = import_offline_bundle(bundle_zip, cache_dir)
        assert imp["ok"] is True
        assert imp["imported_count"] == 10
        assert imp["offline_status"]["tiers"]["direct_rvc"]["ready"] is True
        assert imp["offline_status"]["tiers"]["full_song_separation"]["ready"] is True
        # SoulX still missing/disabled -> auto_refine stays False
        assert imp["offline_status"]["tiers"]["auto_refine"]["ready"] is False

        # Re-check via API -> matches
        s1 = client.get("/api/v3/offline_status").json()
        assert s1["tiers"]["direct_rvc"]["ready"] is True
        assert s1["tiers"]["full_song_separation"]["ready"] is True
        assert s1["tiers"]["auto_refine"]["ready"] is False

    # Zip-slip traversal must be blocked
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escaped.txt", b"bad")
    with pytest.raises(ValueError):
        import_offline_bundle(evil_zip, cache_dir)


def test_offline_dry_vocal_and_soulx_missing_downgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In offline mode, dry-vocal succeeds directly and missing SoulX degrades cleanly to completed_direct_only."""
    monkeypatch.delenv("VCA_MODELS_CACHE", raising=False)
    monkeypatch.setenv("VCA_OFFLINE_MODE", "1")
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")

    data_dir = tmp_path / "data"
    dry_wav = _write_sine_wav(tmp_path / "dry_input.wav", dur_sec=1.2)
    pth = tmp_path / "singer.pth"
    pth.write_bytes(b"weights")

    def stage_runner(stage: str, cover: dict[str, Any], progress_cb: Any) -> dict[str, Any]:
        v3_dir = data_dir / "projects" / cover["project_id"] / "v3"
        v3_dir.mkdir(parents=True, exist_ok=True)
        if stage == "prepare":
            return {"input_mode": "dry_vocal", "artifacts": {"lead_dry": cover["source_audio_path"]}}
        if stage == "base_convert":
            out_a = _write_sine_wav(v3_dir / "direct_vocal_a.wav", dur_sec=1.2, freq=330.0)
            return {"artifacts": {"direct_vocal_a": str(out_a)}}
        if stage == "phrase_check":
            return {
                "diagnostics": {
                    "phrases": [
                        {
                            "phrase_id": "phr_001",
                            "start": 0.1,
                            "end": 1.0,
                            "flagged": True,
                            "severity": "high",
                            "tags": ["rvc_mumble"],
                            "reason": "咬字发糊",
                        }
                    ]
                }
            }
        if stage == "local_refine":
            return {
                "direct_only_reason": "离线模式下未检测到本地 SoulX-Singer 权重，已保留直接换声版本 A",
                "candidates": [],
                "refinements": {},
            }
        if stage == "finalize":
            out_exp = _write_sine_wav(v3_dir / "export_v1.wav", dur_sec=1.2, freq=330.0)
            return {"artifacts": {"final_export_wav": str(out_exp)}}
        return {}

    app = create_app(db_path=data_dir / "vca.sqlite3", data_dir=data_dir, v3_stage_runner=stage_runner, v3_auto_recover=False)
    with TestClient(app) as client:
        mdl = app.state.repo.create_model(name="OfflineSinger", checkpoint_path=str(pth))

        # Case 1: auto_refine=False -> completed
        r1 = client.post(
            "/api/v3/covers",
            json={
                "source_audio_path": str(dry_wav),
                "model_id": mdl["id"],
                "input_mode": "dry_vocal",
                "auto_refine": False,
            },
        )
        assert r1.status_code == 200
        c1 = _wait_cover_terminal(client, r1.json()["cover"]["id"])
        assert c1["status"] == "completed"
        assert Path(c1["artifacts"]["final_export_wav"]).is_file()

        # Case 2: auto_refine=True with SoulX missing -> completed_direct_only, still exportable!
        r2 = client.post(
            "/api/v3/covers",
            json={
                "source_audio_path": str(dry_wav),
                "model_id": mdl["id"],
                "input_mode": "dry_vocal",
                "auto_refine": True,
            },
        )
        assert r2.status_code == 200
        c2 = _wait_cover_terminal(client, r2.json()["cover"]["id"])
        assert c2["status"] == "completed_direct_only"
        assert "SoulX-Singer" in c2["artifacts"].get("refine_skipped_reason", "")
        assert "SoulX-Singer" in c2.get("error", "")
        assert Path(c2["artifacts"]["direct_vocal_a"]).is_file()

        # Export A succeeds in offline mode
        exp = client.post(f"/api/v3/covers/{c2['id']}/export", json={"label": "offline_a"})
        assert exp.status_code == 200
        assert Path(exp.json()["export"]["path"]).is_file()
