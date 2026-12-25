"""V3.1 Q10 regression tests: local curated song library, 3 songs x 2 voices reuse without re-separation or ASR,
strict voice isolation, file change/move/missing detection, relocation, version rollback, offline local-only guards,
and independent feature toggle.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app

SR = 16000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _tone(freq: float, dur: float, sr: int = SR, amp: float = 0.22) -> np.ndarray:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_q10_three_songs_two_voices_reuses_stems_and_confirmed_lyrics_without_resep_or_asr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q10: 3 curated songs x 2 voice models -> zero separation, zero ASR, voice outputs strictly isolated."""
    app = create_app(data_dir=tmp_path / "data", v3_auto_recover=False)
    repo = app.state.repo
    orch = app.state.v3_orchestrator

    # Create 2 distinct local voice models with dummy checkpoint files
    ckpt_a = tmp_path / "models" / "voice_alpha.pth"
    ckpt_b = tmp_path / "models" / "voice_beta.pth"
    ckpt_a.parent.mkdir(parents=True, exist_ok=True)
    ckpt_a.write_bytes(b"ALPHA_WEIGHTS")
    ckpt_b.write_bytes(b"BETA_WEIGHTS")
    model_a = repo.create_model(name="音色甲", checkpoint_path=str(ckpt_a), sample_rate=48000)
    model_b = repo.create_model(name="音色乙", checkpoint_path=str(ckpt_b), sample_rate=48000)

    # Track every worker job dispatched
    dispatched_jobs: list[tuple[str, dict[str, Any]]] = []

    def fake_dispatch(**kwargs: Any) -> dict[str, Any]:
        jtype = str(kwargs["job_type"])
        payload = dict(kwargs["payload"])
        dispatched_jobs.append((jtype, payload))
        if jtype == "separate":
            raise AssertionError("Q10 violation: separate MUST NOT run when reusing curated library stems!")
        if jtype == "transcribe_score":
            raise AssertionError("Q10 violation: transcribe_score MUST NOT run when reusing curated library score/lyrics!")
        if jtype == "rvc_infer":
            out_p = Path(payload["output_path"])
            # Produce distinct waveform per model so we can prove old voice is NEVER reused!
            freq = 330.0 if "voice_alpha" in str(payload["checkpoint_path"]) else 523.25
            _write_wav(out_p, _tone(freq, 1.0))
            return {"output_path": str(out_p)}
        if jtype == "v3_diagnose":
            # Confirm confirmed lyrics & F0 arrived intact without ASR
            sc = payload.get("score") or {}
            phrases = sc.get("phrases") or []
            assert len(phrases) == 1
            assert phrases[0]["lyrics_source"] == "confirmed"
            return {
                "diagnostics": [
                    {
                        "phrase_id": phrases[0]["id"],
                        "start": 0.0,
                        "end": 1.0,
                        "lyrics": phrases[0]["orig_lyrics"],
                        "issue_type": "clean",
                        "reason": "稳定",
                        "severity": "low",
                        "suggested_action": "keep_direct",
                        "flagged": False,
                    }
                ]
            }
        return {}

    monkeypatch.setattr(orch, "_dispatch_worker_stage", fake_dispatch)

    with TestClient(app) as client:
        song_ids: list[str] = []
        for idx, (title, key, lyrics, base_freq) in enumerate(
            [
                ("样板一·晴空", "C major", "微风拂过海面", 240.0),
                ("样板二·夜雨", "A minor", "细雨落满窗台", 280.0),
                ("样板三·晨光", "G major", "清晨第一缕光", 310.0),
            ],
            start=1,
        ):
            sdir = tmp_path / f"song_{idx}"
            lead_dry = _write_wav(sdir / "lead_dry.wav", _tone(base_freq, 1.0))
            backing = _write_wav(sdir / "backing.wav", _tone(base_freq * 1.25, 1.0, amp=0.10))
            inst = _write_wav(sdir / "inst.wav", _tone(base_freq * 0.5, 1.0, amp=0.15))

            r_save = client.post(
                "/api/v3/library",
                json={
                    "title": title,
                    "source_origin": "local_authorized",
                    "license_note": f"个人已授权样板 #{idx}",
                    "musical_key": key,
                    "lead_dry_path": str(lead_dry),
                    "backing_harmonies_path": str(backing),
                    "instrumental_path": str(inst),
                    "score": {
                        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [base_freq] * 100},
                        "phrases": [
                            {
                                "id": f"phr_{idx}",
                                "start": 0.0,
                                "end": 1.0,
                                "orig_lyrics": lyrics,
                                "lyrics_source": "confirmed",
                                "lyrics_confirmed": True,
                                "notes": [{"start": 0.0, "end": 1.0, "midi": 60 + idx, "char": lyrics[0], "type": "lyric"}],
                            }
                        ],
                    },
                },
            )
            assert r_save.status_code == 200, r_save.text
            song = r_save.json()["song"]
            assert song["license_note"] == f"个人已授权样板 #{idx}"
            assert song["musical_key"] == key
            assert song["current_version"]["file_status"]["lead_dry_path"]["status"] == "ok"
            song_ids.append(song["id"])

        # Run each of the 3 songs with both voice models (6 covers total)
        for sid in song_ids:
            r_a = client.post(
                f"/api/v3/library/{sid}/create_cover",
                json={"model_id": model_a["id"], "auto_refine": True},
            )
            assert r_a.status_code == 200, r_a.text
            cid_a = r_a.json()["cover"]["id"]
            assert orch.wait_until_idle(timeout=5.0)

            r_b = client.post(
                f"/api/v3/library/{sid}/create_cover",
                json={"model_id": model_b["id"], "auto_refine": True},
            )
            assert r_b.status_code == 200, r_b.text
            cid_b = r_b.json()["cover"]["id"]
            assert orch.wait_until_idle(timeout=5.0)

            cov_a = client.get(f"/api/v3/covers/{cid_a}").json()["cover"]
            cov_b = client.get(f"/api/v3/covers/{cid_b}").json()["cover"]
            assert cov_a["status"] == "completed"
            assert cov_b["status"] == "completed"
            # Separate voice outputs on disk with distinct audio content (never reuses old voice!)
            pa = Path(cov_a["artifacts"]["direct_vocal_a"])
            pb = Path(cov_b["artifacts"]["direct_vocal_a"])
            assert pa != pb
            assert _sha256(pa) != _sha256(pb)

            # Library song tracks both voice runs separately
            song_detail = client.get(f"/api/v3/library/{sid}").json()["song"]
            run_models = {r["model_id"] for r in song_detail["voice_runs"]}
            assert run_models == {model_a["id"], model_b["id"]}

        # Verify ZERO separate and ZERO transcribe_score calls across all 6 covers!
        job_types = [jt for jt, _ in dispatched_jobs]
        assert "separate" not in job_types
        assert "transcribe_score" not in job_types
        assert job_types.count("rvc_infer") == 6
        assert job_types.count("v3_diagnose") == 6


def test_q10_file_change_move_missing_relocation_and_version_rollback(tmp_path: Path) -> None:
    """Q10: detect file modification, move, missing; relocate creates v2; rollback restores v1 cleanly."""
    app = create_app(data_dir=tmp_path / "data", v3_auto_recover=False)
    orig_dir = tmp_path / "orig"
    moved_dir = tmp_path / "moved"
    lead = _write_wav(orig_dir / "lead_dry.wav", _tone(260.0, 1.0, amp=0.20))

    with TestClient(app) as client:
        r_save = client.post(
            "/api/v3/library",
            json={
                "title": "迁移与回退样板",
                "license_note": "本地授权测试",
                "musical_key": "D major",
                "lead_dry_path": str(lead),
                "score": {"phrases": [{"id": "p1", "start": 0.0, "end": 1.0, "orig_lyrics": "测试", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []}]},
            },
        )
        assert r_save.status_code == 200
        sid = r_save.json()["song"]["id"]

        # 1. Modify file contents on disk -> detected as "changed", create_cover blocked with 409!
        _write_wav(lead, _tone(440.0, 1.0, amp=0.25))
        s_changed = client.get(f"/api/v3/library/{sid}").json()["song"]
        assert s_changed["current_version"]["file_status"]["lead_dry_path"]["status"] == "changed"
        r_block_chg = client.post(f"/api/v3/library/{sid}/create_cover", json={"auto_refine": False})
        assert r_block_chg.status_code == 409

        # Restore original file, then move it to a new directory -> detected as "missing", create_cover blocked with 422!
        _write_wav(lead, _tone(260.0, 1.0, amp=0.20))
        moved_dir.mkdir(parents=True, exist_ok=True)
        moved_lead = moved_dir / "lead_dry.wav"
        shutil.move(str(lead), str(moved_lead))

        s_missing = client.get(f"/api/v3/library/{sid}").json()["song"]
        assert s_missing["current_version"]["file_status"]["lead_dry_path"]["status"] == "missing"
        r_block_miss = client.post(f"/api/v3/library/{sid}/create_cover", json={"auto_refine": False})
        assert r_block_miss.status_code == 422

        # 2. Relocate to moved path -> creates v2 with exact digest match!
        r_reloc = client.post(
            f"/api/v3/library/{sid}/relocate",
            json={"files": {"lead_dry_path": str(moved_lead)}, "note": "目录迁移重定位"},
        )
        assert r_reloc.status_code == 200, r_reloc.text
        reloc_song = r_reloc.json()["song"]
        assert reloc_song["active_version"] == 2
        assert len(reloc_song["versions"]) == 2
        assert reloc_song["current_version"]["file_status"]["lead_dry_path"]["status"] == "ok"

        # 3. Rollback to v1 -> active_version returns to 1 cleanly!
        r_rb = client.post(f"/api/v3/library/{sid}/rollback", json={"version": 1})
        assert r_rb.status_code == 200
        rb_song = r_rb.json()["song"]
        assert rb_song["active_version"] == 1
        assert rb_song["current_version"]["lead_dry_path"] == str(lead)


def test_q10_offline_local_only_and_independent_feature_toggle(tmp_path: Path) -> None:
    """Q10: rejects remote URLs, works in strict offline mode, and can be disabled independently without affecting main cover queue."""
    app = create_app(data_dir=tmp_path / "data", v3_auto_recover=False)
    lead = _write_wav(tmp_path / "local.wav", _tone(300.0, 1.0))

    with TestClient(app) as client:
        # Enable strict offline mode
        client.put("/api/v3/offline_mode?enabled=true")

        # Reject remote URLs outright (no online dependency or upload)
        r_url = client.post(
            "/api/v3/library",
            json={"title": "远程禁止", "lead_dry_path": "https://example.com/song.wav"},
        )
        assert r_url.status_code == 422

        # Local authorized file works cleanly under strict offline mode
        r_ok = client.post(
            "/api/v3/library",
            json={"title": "离线本地样板", "license_note": "本地离线素材", "lead_dry_path": str(lead)},
        )
        assert r_ok.status_code == 200

        # Independently disable song library feature
        r_off = client.put("/api/v3/library/enabled?enabled=false")
        assert r_off.status_code == 200
        assert r_off.json()["library_enabled"] is False

        # Library creation blocked while disabled, but core cover list remains 200 OK
        r_dis = client.post("/api/v3/library", json={"title": "禁用态", "lead_dry_path": str(lead)})
        assert r_dis.status_code == 503
        assert client.get("/api/v3/covers").status_code == 200
