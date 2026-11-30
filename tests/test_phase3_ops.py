"""Phase 3 regression tests: physical disk cleanup on delete (B-10),
audio stream directory whitelist & true 206 Range for phrase_orig (B-12),
and job cancellation status persistence (B-05).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app


def _write_wav(path: Path, dur: float = 1.0, sr: int = 48000) -> Path:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def test_b10_physical_disk_cleanup_on_delete(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # 1. Project delete removes project_dir on disk
    p_res = client.post("/api/projects", json={"name": "del_proj"})
    assert p_res.status_code == 200
    proj = p_res.json()["project"]
    proj_dir = Path(proj["project_dir"])
    (proj_dir / "dummy.wav").write_bytes(b"1234")
    assert proj_dir.is_dir()

    del_p = client.delete(f"/api/projects/{proj['id']}")
    assert del_p.status_code == 200
    assert not proj_dir.exists()

    # 2. Dataset delete removes dataset output_dir on disk
    d_res = client.post("/api/datasets", json={"name": "del_ds"})
    assert d_res.status_code == 200
    ds = d_res.json()["dataset"]
    ds_dir = Path(ds["output_dir"])
    (ds_dir / "slice.wav").write_bytes(b"5678")
    assert ds_dir.is_dir()

    del_d = client.delete(f"/api/datasets/{ds['id']}")
    assert del_d.status_code == 200
    assert not ds_dir.exists()

    # 3. Model delete removes folder inside models/, but never deletes external files
    m_dir = tmp_path / "models" / "m_local_copy"
    m_dir.mkdir(parents=True, exist_ok=True)
    ckpt = m_dir / "singer.pth"
    ckpt.write_bytes(b"pth")
    m_res = client.post(
        "/api/models",
        json={"name": "m_local", "checkpoint_path": str(ckpt), "sample_rate": 48000},
    )
    assert m_res.status_code == 200
    mid = m_res.json()["model"]["id"]
    del_m = client.delete(f"/api/models/{mid}")
    assert del_m.status_code == 200
    assert not m_dir.exists()


def test_b12_audio_stream_whitelist_and_phrase_orig_range(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # Path outside allowed roots -> 403
    outside_wav = Path("d:/GitHub/VCA-Studio/outside_forbidden.wav")
    r_forbid = client.get("/api/audio/stream", params={"path": str(outside_wav)})
    assert r_forbid.status_code == 403

    # phrase_orig returns true HTTP 206 Partial Content
    p_res = client.post("/api/projects", json={"name": "range_proj"})
    proj = p_res.json()["project"]
    lead_dry = _write_wav(Path(proj["project_dir"]) / "lead_dry.wav", dur=1.5)
    app.state.repo.update_project(proj["id"], stems={"lead_dry": str(lead_dry)})

    r_206 = client.get(
        f"/api/projects/{proj['id']}/audio/phrase_orig",
        params={"start": 0.2, "end": 0.8},
        headers={"Range": "bytes=0-127"},
    )
    assert r_206.status_code == 206
    assert len(r_206.content) == 128
    assert r_206.headers.get("accept-ranges") == "bytes"
    assert r_206.headers.get("content-range", "").startswith("bytes 0-127/")


def test_b05_cancel_job_marks_cancelled(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    job = app.state.repo.create_job(job_type="noop", payload={})
    r = client.post(f"/api/jobs/{job['id']}/cancel")
    assert r.status_code == 200
    assert r.json()["job"]["status"] == "cancelled"
