"""Q02 regression tests: take_id version binding across preview, adopt, undo, and export,
atomic SQLite transaction on 409 conflict, tamper/missing/cross-cover guards, and legacy compat.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from test_pr3_review_attempt_history import chromium
from worker.pipelines.auto_refine import run_v3_local_refine_pipeline
from worker.pipelines.transcribe_score import align_lyrics_to_notes

SR = 16000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _tone(freq: float, dur: float, sr: int = SR, amp: float = 0.25) -> np.ndarray:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _notes(start: float = 0.5, end: float = 1.5) -> list[dict[str, Any]]:
    mid = (start + end) / 2.0
    return [{"start": start, "end": mid, "midi": 60}, {"start": mid, "end": end, "midi": 62}]


def _setup_two_take_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create app + cover with direct A (220Hz), auto B1 (330Hz), and stubbed resing producing B2 (523Hz)."""
    a_wav = _write_wav(tmp_path / "direct_a.wav", _tone(220.0, 2.0))
    b1_wav = _write_wav(tmp_path / "b1_init.wav", _tone(330.0, 1.0))
    a_digest_before = _sha256(a_wav)

    phrase = align_lyrics_to_notes(_notes(0.5, 1.5), "春风")[0]
    phrase["lyrics_source"] = "confirmed"
    pid = phrase["id"]

    def runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(a_wav), "artifacts": {"lead_dry": str(a_wav)}}
        if stage == "base_convert":
            return {"output_path": str(a_wav), "artifacts": {"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)}}
        if stage == "phrase_check":
            return {
                "project_score": {"phrases": [phrase]},
                "diagnostics": [{"phrase_id": pid, "start": 0.5, "end": 1.5, "lyrics": "春风", "flagged": True}],
            }
        if stage == "local_refine":
            return {
                "output_path": str(b1_wav),
                "artifacts": {
                    "candidate_manifest": {
                        pid: {
                            "phrase_id": pid,
                            "take_id": "take_b1",
                            "action": "resing_f0",
                            "cache_key": "ck_b1",
                            "wav_path": str(b1_wav),
                            "backend": "stub_b1",
                            "start": 0.5,
                            "end": 1.5,
                        }
                    }
                },
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    orch = app.state.v3_orchestrator
    resing_counter = {"n": 0}

    def dispatch(**kwargs: Any) -> dict[str, Any]:
        resing_counter["n"] += 1
        data = kwargs["payload"]
        freq = 523.25 if resing_counter["n"] == 1 else 659.25
        out = Path(data["cache_dir"]) / f"take_{resing_counter['n']}.wav"
        _write_wav(out, _tone(freq, 1.0))
        return {
            "candidate_manifest": {
                pid: {
                    "phrase_id": pid,
                    "action": data["phrase_actions"][pid],
                    "cache_key": f"ck_{resing_counter['n']}",
                    "wav_path": str(out),
                    "backend": f"stub_b{resing_counter['n'] + 1}",
                    "start": 0.5,
                    "end": 1.5,
                }
            }
        }

    monkeypatch.setattr(orch, "_dispatch_worker_stage", dispatch)
    return app, pid, a_wav, b1_wav, a_digest_before


def test_q02_adopt_b1_generate_b2_export_still_b1_then_adopt_b2_undo_restores_b1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adopt B1 -> generate B2 without adopting -> export MUST still be B1; adopt B2 -> undo -> back to B1."""
    app, pid, a_wav, b1_wav, a_digest_before = _setup_two_take_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

        cov0 = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        t_b1 = cov0["artifacts"]["candidate_manifest"][pid]["take_id"]
        assert t_b1

        # 1. Adopt B1 explicitly with expected_version + take_id
        r_adopt1 = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": pid, "choice": "B", "take_id": t_b1, "expected_version": cov0["version"]},
        )
        assert r_adopt1.status_code == 200, r_adopt1.text
        cov1 = r_adopt1.json()["cover"]
        assert cov1["decisions"]["phrases"][pid]["take_id"] == t_b1

        # 2. Generate B2 (new lyrics + new audio 523Hz) WITHOUT adopting B2
        r_b2 = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": pid, "action": "resing_f0", "new_lyrics": "秋雨", "expected_version": cov1["version"]},
        )
        assert r_b2.status_code == 200, r_b2.text
        t_b2 = r_b2.json()["candidate"]["take_id"]
        b2_wav = Path(r_b2.json()["candidate"]["wav_path"])
        assert t_b2 != t_b1
        assert b2_wav != b1_wav
        cov2 = r_b2.json()["cover"]
        # Preview is B2, adopted is STILL B1
        assert cov2["artifacts"]["candidate_manifest"][pid]["take_id"] == t_b2
        assert cov2["decisions"]["phrases"][pid]["take_id"] == t_b1

        # Preview endpoint MUST genuinely look up by take_id (B1 vs B2 return different bytes!)
        r_stream_b1 = client.get(f"/api/v3/covers/{cid}/audio/candidate", params={"phrase_id": pid, "take_id": t_b1})
        r_stream_b2 = client.get(f"/api/v3/covers/{cid}/audio/candidate", params={"phrase_id": pid, "take_id": t_b2})
        assert r_stream_b1.status_code == 200
        assert r_stream_b2.status_code == 200
        assert r_stream_b1.content == b1_wav.read_bytes()
        assert r_stream_b2.content == b2_wav.read_bytes()
        assert r_stream_b1.content != r_stream_b2.content

        # 3. Export now -> MUST splice B1 (330Hz), NOT B2 (523Hz)!
        r_exp1 = client.post(f"/api/v3/covers/{cid}/export", json={"label": "export_b1"})
        assert r_exp1.status_code == 200, r_exp1.text
        exp1_path = Path(r_exp1.json()["export"]["path"])
        exp1_audio, _ = sf.read(str(exp1_path), dtype="float32")
        b1_audio, _ = sf.read(str(b1_wav), dtype="float32")
        b2_audio, _ = sf.read(str(b2_wav), dtype="float32")
        # Compare interior of [0.5s, 1.5s] (away from crossfade edges)
        s0, s1 = int(0.65 * SR), int(1.35 * SR)
        l0, l1 = int(0.15 * SR), int(0.85 * SR)
        err_vs_b1 = float(np.mean(np.abs(exp1_audio[s0:s1] - b1_audio[l0:l1])))
        err_vs_b2 = float(np.mean(np.abs(exp1_audio[s0:s1] - b2_audio[l0:l1])))
        assert err_vs_b1 < 1e-3, f"Expected B1 in export, got err_vs_b1={err_vs_b1}"
        assert err_vs_b2 > 0.05

        # 4. Adopt B2, then Undo -> MUST restore B1 (including take_id & export audio)!
        cov_after_exp = r_exp1.json()["cover"]
        r_adopt2 = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": pid, "choice": "B", "take_id": t_b2, "expected_version": cov_after_exp["version"]},
        )
        assert r_adopt2.status_code == 200
        cov3 = r_adopt2.json()["cover"]
        assert cov3["decisions"]["phrases"][pid]["take_id"] == t_b2

        r_undo = client.post(f"/api/v3/covers/{cid}/undo", json={"expected_version": cov3["version"]})
        assert r_undo.status_code == 200
        cov4 = r_undo.json()["cover"]
        assert cov4["decisions"]["phrases"][pid]["choice"] == "B"
        assert cov4["decisions"]["phrases"][pid]["take_id"] == t_b1

        r_exp2 = client.post(f"/api/v3/covers/{cid}/export", json={"label": "export_after_undo"})
        assert r_exp2.status_code == 200
        exp2_audio, _ = sf.read(r_exp2.json()["export"]["path"], dtype="float32")
        assert float(np.mean(np.abs(exp2_audio[s0:s1] - b1_audio[l0:l1]))) < 1e-3

        # Direct A digest MUST remain completely unchanged
        assert _sha256(a_wav) == a_digest_before


def test_q02_concurrent_stale_version_requests_atomic_409_no_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two concurrent requests sharing the same expected_version: exactly one succeeds, the other gets 409 with zero DB side effects."""
    app, pid, a_wav, _b1_wav, a_digest_before = _setup_two_take_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)
        cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        v0 = cov["version"]
        t_b1 = cov["artifacts"]["candidate_manifest"][pid]["take_id"]

        # First confirm direct sequential 409 has ZERO side effect on project.score user_action!
        r_ok = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": pid, "choice": "B", "take_id": t_b1, "expected_version": v0},
        )
        assert r_ok.status_code == 200
        proj_after_b = app.state.repo.get_project(cov["project_id"])
        assert proj_after_b["score"]["phrases"][0]["user_action"] == "resing_f0"

        # Now send stale version v0 trying to switch to A -> MUST get 409 AND NOT overwrite project.score user_action!
        r_stale = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": pid, "choice": "A", "expected_version": v0},
        )
        assert r_stale.status_code == 409
        proj_after_stale = app.state.repo.get_project(cov["project_id"])
        assert proj_after_stale["score"]["phrases"][0]["user_action"] == "resing_f0", (
            "409 conflict leaked partial side effect into project.score!"
        )

        # Now test two genuinely concurrent requests at the same version v1
        cov_v1 = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        v1 = cov_v1["version"]

        def _req(choice: str) -> int:
            payload: dict[str, Any] = {"phrase_id": pid, "choice": choice, "expected_version": v1}
            if choice == "B":
                payload["take_id"] = t_b1
            return client.post(f"/api/v3/covers/{cid}/decisions", json=payload).status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_req, "A")
            f2 = pool.submit(_req, "B")
            codes = sorted([f1.result(), f2.result()])
        assert codes == [200, 409]

        # Winning decision and project.score user_action MUST agree!
        final_cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        final_proj = app.state.repo.get_project(cov["project_id"])
        win_choice = final_cov["decisions"]["phrases"][pid]["choice"]
        expected_ua = "keep_direct" if win_choice == "A" else "resing_f0"
        assert final_proj["score"]["phrases"][0]["user_action"] == expected_ua
        assert _sha256(a_wav) == a_digest_before


def test_q02_missing_tampered_forged_and_cross_cover_take_ids_never_fallback_to_latest_b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing file, tampered digest, forged take_id, or another cover's take_id MUST fail and never fall back to latest B."""
    app, pid, a_wav, b1_wav, a_digest_before = _setup_two_take_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        cid1 = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        cid2 = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

        cov1 = client.get(f"/api/v3/covers/{cid1}").json()["cover"]
        t_b1 = cov1["artifacts"]["candidate_manifest"][pid]["take_id"]

        # Create B2 on cover 1
        r_b2 = client.post(
            f"/api/v3/covers/{cid1}/resing_phrase",
            json={"phrase_id": pid, "action": "resing_f0", "expected_version": cov1["version"]},
        )
        assert r_b2.status_code == 200
        t_b2 = r_b2.json()["candidate"]["take_id"]
        cov1_v2 = r_b2.json()["cover"]

        # 1. Forged / nonexistent take_id -> 404 on preview and adopt (NEVER falls back to B2)
        assert client.get(f"/api/v3/covers/{cid1}/audio/candidate", params={"phrase_id": pid, "take_id": "forged_999"}).status_code == 404
        assert client.post(
            f"/api/v3/covers/{cid1}/decisions",
            json={"phrase_id": pid, "choice": "B", "take_id": "forged_999", "expected_version": cov1_v2["version"]},
        ).status_code == 404

        # 2. Cross-cover take_id (use cover1's B2 take_id on cover2) -> 404
        cov2 = client.get(f"/api/v3/covers/{cid2}").json()["cover"]
        assert client.get(f"/api/v3/covers/{cid2}/audio/candidate", params={"phrase_id": pid, "take_id": t_b2}).status_code == 404
        assert client.post(
            f"/api/v3/covers/{cid2}/decisions",
            json={"phrase_id": pid, "choice": "B", "take_id": t_b2, "expected_version": cov2["version"]},
        ).status_code == 404

        # 3. Tamper B1 file on disk (different valid audio -> digest mismatch!) -> 422, NEVER falls back to B2
        assert client.post(
            f"/api/v3/covers/{cid1}/decisions",
            json={"phrase_id": pid, "choice": "B", "take_id": t_b1, "expected_version": cov1_v2["version"]},
        ).status_code == 200
        _write_wav(b1_wav, _tone(440.0, 1.0))  # Valid audio, but tampered bytes!
        assert client.get(f"/api/v3/covers/{cid1}/audio/candidate", params={"phrase_id": pid, "take_id": t_b1}).status_code == 422
        assert client.post(f"/api/v3/covers/{cid1}/export", json={}).status_code == 422

        # 4. Missing B1 file on disk -> 404 on preview, 404/422 on export, NEVER falls back to B2
        b1_wav.unlink()
        assert client.get(f"/api/v3/covers/{cid1}/audio/candidate", params={"phrase_id": pid, "take_id": t_b1}).status_code == 404
        assert client.post(f"/api/v3/covers/{cid1}/export", json={}).status_code in (404, 422)

        assert _sha256(a_wav) == a_digest_before


def test_q02_auto_refine_writes_unique_files_and_legacy_candidate_readonly_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto refine writes unique take files per run; legacy manifest entries work only via unique path+digest+span match."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")
    lead_dry = _write_wav(tmp_path / "lead_dry.wav", _tone(330.0, 2.0))
    direct_a = _write_wav(tmp_path / "direct_a.wav", _tone(261.63, 2.0))
    a_digest_before = _sha256(direct_a)

    phrase = align_lyrics_to_notes(_notes(0.5, 1.5), "清风")[0]
    phrase["lyrics_source"] = "confirmed"
    pid = phrase["id"]
    score = {
        "transpose_vocal_semitones": 0,
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 200},
        "phrases": [phrase],
    }
    diags = [{"phrase_id": pid, "start": 0.5, "end": 1.5, "flagged": True, "suggested_action": "resing_f0"}]

    cdir = tmp_path / "cands"
    r1 = run_v3_local_refine_pipeline(
        {
            "score": score,
            "diagnostics": diags,
            "reference_vocal_path": str(lead_dry),
            "direct_vocal_a_path": str(direct_a),
            "candidates_dir": str(cdir),
            "require_rvc": False,
        }
    )
    r2 = run_v3_local_refine_pipeline(
        {
            "score": score,
            "diagnostics": diags,
            "reference_vocal_path": str(lead_dry),
            "direct_vocal_a_path": str(direct_a),
            "candidates_dir": str(cdir),
            "require_rvc": False,
        }
    )
    c1 = r1["candidate_manifest"][pid]
    c2 = r2["candidate_manifest"][pid]
    assert c1["take_id"] and c2["take_id"] and c1["take_id"] != c2["take_id"]
    assert Path(c1["wav_path"]) != Path(c2["wav_path"])
    assert Path(c1["wav_path"]).is_file() and Path(c2["wav_path"]).is_file()

    # Legacy read-only candidate compatibility (no take_id / no candidate_takes in DB)
    legacy_wav = _write_wav(tmp_path / "legacy_b.wav", _tone(392.0, 1.0))
    legacy_bytes = legacy_wav.read_bytes()

    def legacy_runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(lead_dry), "artifacts": {"lead_dry": str(lead_dry)}}
        if stage == "base_convert":
            return {"output_path": str(direct_a), "artifacts": {"direct_vocal_a": str(direct_a), "active_export_path": str(direct_a)}}
        if stage == "phrase_check":
            return {"project_score": score, "diagnostics": diags}
        if stage == "local_refine":
            return {
                "output_path": str(legacy_wav),
                "artifacts": {
                    "candidate_manifest": {
                        pid: {
                            "phrase_id": pid,
                            "action": "resing_f0",
                            "wav_path": str(legacy_wav),
                            "start": 0.5,
                            "end": 1.5,
                        }
                    }
                },
            }
        return {}

    app = create_app(data_dir=tmp_path / "legacy_data", v3_stage_runner=legacy_runner, v3_auto_recover=False)
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(lead_dry), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)
        # Clear candidate_takes to simulate pre-Q02 legacy DB row
        cov = app.state.repo.get_v3_cover(cid)
        art = dict(cov["artifacts"])
        art.pop("candidate_takes", None)
        app.state.repo.update_v3_cover(cid, artifacts=art)

        # Valid legacy candidate streams & adopts & exports cleanly (read-only)
        assert client.get(f"/api/v3/covers/{cid}/audio/candidate", params={"phrase_id": pid}).status_code == 200
        assert client.post(f"/api/v3/covers/{cid}/decisions", json={"phrase_id": pid, "choice": "B"}).status_code == 200
        assert client.post(f"/api/v3/covers/{cid}/export", json={}).status_code == 200
        assert legacy_wav.read_bytes() == legacy_bytes

        # Mismatched span in legacy manifest -> rejected (422)
        cov2 = app.state.repo.get_v3_cover(cid)
        art2 = dict(cov2["artifacts"])
        art2["candidate_manifest"][pid]["start"] = 0.0
        art2["candidate_manifest"][pid]["end"] = 0.2
        app.state.repo.update_v3_cover(cid, artifacts=art2)
        assert client.get(f"/api/v3/covers/{cid}/audio/candidate", params={"phrase_id": pid}).status_code == 422

    assert _sha256(direct_a) == a_digest_before


@pytest.mark.parametrize("choice", [None, "A", "B"])
@pytest.mark.parametrize("action", ["rvc_retry", "clean_local"])
def test_original_source_repair_uses_accepted_original_not_unadopted_words(tmp_path, monkeypatch, choice, action):
    """Retry after a draft is valid if direct A or an unmodified B is still selected."""
    app, pid, a, _, _ = _setup_two_take_app(tmp_path, monkeypatch)
    worker = app.state.v3_orchestrator
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a), "auto_refine": True}).json()["cover"]["id"]
        assert worker.wait_until_idle(timeout=5)
        url = f"/api/v3/covers/{cid}"
        if choice:
            decision = {"phrase_id": pid, "choice": choice}
            if choice == "B":
                decision["take_id"] = client.get(url).json()["cover"]["artifacts"]["candidate_manifest"][pid]["take_id"]
            assert client.post(url + "/decisions", json=decision).status_code == 200
        draft = client.post(url + "/resing_phrase", json={"phrase_id": pid, "action": "resing_f0", "new_lyrics": "秋雨"})
        assert draft.status_code == 200, draft.text
        before = client.get(url).json()["cover"]
        payloads = []
        dispatch = worker._dispatch_worker_stage
        def capture(**kwargs):
            payloads.append(kwargs["payload"])
            return dispatch(**kwargs)
        monkeypatch.setattr(worker, "_dispatch_worker_stage", capture)
        res = client.post(url + "/resing_phrase", json={"phrase_id": pid, "action": action})
        assert res.status_code == 200, res.text
        assert len(payloads) == 1 and payloads[0]["reference_vocal_path"] == str(a)
        for ph in (payloads[0]["score"]["phrases"][0], res.json()["candidate"]["score_snapshot"]):
            assert (ph.get("new_lyrics") or ph["orig_lyrics"]) == "春风"
        assert res.json()["cover"]["decisions"] == before["decisions"]


@pytest.mark.parametrize("action", ["rvc_retry", "clean_local"])
def test_original_source_repair_ambiguous_legacy_decision_rejects_even_with_a_latest_preview(tmp_path, action):
    from fastapi import HTTPException
    from app.v3_routes import _require_original_retry_source
    wav = _write_wav(tmp_path / "old.wav", _tone(220, 1.0))
    original = {"id": "p", "start": 0, "end": 1, "orig_lyrics": "春风"}
    proj = {"score": {"phrases": [original]}}
    cov = {"artifacts": {"candidate_manifest": {"p": {"take_id": "latest", "score_snapshot": original}}},
           "decisions": {"phrases": {"p": {"choice": "B"}}}}
    for old_ref in ({}, {"candidate_wav": str(wav)}):
        cov["decisions"]["phrases"]["p"].update(old_ref)
        with pytest.raises(HTTPException) as exc:
            _require_original_retry_source(cov, proj, "p", original, action=action)
        assert exc.value.status_code == 422
        assert exc.value.detail["code"] == "accepted_pre_rvc_guide_unavailable"


@pytest.mark.parametrize("action", ["rvc_retry", "clean_local"])
def test_original_source_repair_cannot_accept_new_words_or_silently_ignore_requested_selection(tmp_path, monkeypatch, action):
    app, pid, a, _, _ = _setup_two_take_app(tmp_path, monkeypatch)
    worker = app.state.v3_orchestrator
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a), "auto_refine": True}).json()["cover"]["id"]
        assert worker.wait_until_idle(timeout=5)
        url = f"/api/v3/covers/{cid}"
        version = client.get(url).json()["cover"]["version"]
        dispatched = []
        def unexpected_dispatch(**kwargs):
            dispatched.append(kwargs["payload"])
            return {}
        monkeypatch.setattr(worker, "_dispatch_worker_stage", unexpected_dispatch)
        for extra in ({"new_lyrics": "秋雨"}, {"edit_start": .5}, {"edit_end": 1.0},
                      {"edit_start": .5, "edit_end": 1.0}, {"new_lyrics": "秋", "edit_start": .5, "edit_end": 1.0}):
            res = client.post(url + "/resing_phrase", json={"phrase_id": pid, "action": action, **extra})
            assert res.status_code == 422, res.text
            assert res.json()["detail"]["code"] == "accepted_pre_rvc_guide_unavailable"
            assert "选区" in res.json()["detail"]["message"]
            assert ("降噪" if action == "clean_local" else "重跑 RVC") in res.json()["detail"]["message"]
        assert not dispatched and client.get(url).json()["cover"]["version"] == version


@pytest.mark.parametrize("action", ["rvc_retry", "clean_local"])
@pytest.mark.parametrize("edited", [True, False], ids=["accepted-edit", "original-words"])
def test_review_page_original_source_repair(chromium, tmp_path, monkeypatch, action, edited):
    """Click the actual manual actions in Chromium against the real FastAPI routes."""
    app, pid, source, _, _ = _setup_two_take_app(tmp_path, monkeypatch)
    worker = app.state.v3_orchestrator
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(source), "auto_refine": True}).json()["cover"]["id"]
        assert worker.wait_until_idle(timeout=5)
        url = f"/api/v3/covers/{cid}"
        if edited:
            edit = client.post(url + "/resing_phrase", json={"phrase_id": pid, "action": "resing_f0", "new_lyrics": "秋雨"})
            assert edit.status_code == 200, edit.text
            tid = edit.json()["take_id"]
        else:
            tid = client.get(url).json()["cover"]["artifacts"]["candidate_manifest"][pid]["take_id"]
        adoption = client.post(url + "/decisions", json={"phrase_id": pid, "choice": "B", "take_id": tid})
        assert adoption.status_code == 200, adoption.text
        before = client.get(url).json()["cover"]
        pcm_before = client.get(url + "/audio/candidate", params={"phrase_id": pid, "take_id": tid}).content
        dispatched = []
        dispatch = worker._dispatch_worker_stage
        def capture(**kwargs):
            dispatched.append(kwargs["payload"])
            return dispatch(**kwargs)
        monkeypatch.setattr(worker, "_dispatch_worker_stage", capture)

        with chromium.new_context() as context:
            def serve(route):
                parsed = urlsplit(route.request.url)
                assert parsed.hostname == "127.0.0.1"
                target = parsed.path + ("?" + parsed.query if parsed.query else "")
                request = route.request
                headers = {k: v for k, v in request.headers.items() if k in ("range", "content-type")}
                response = client.request(request.method, target, headers=headers,
                                          content=request.post_data if request.method != "GET" else None)
                route.fulfill(status=response.status_code, body=response.content, headers={
                    k: v for k, v in response.headers.items() if k in ("content-type", "content-range", "accept-ranges")})
            context.route("**/*", serve)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(f"http://127.0.0.1/#/review/{cid}")
            b_button = page.get_by_role("button", name="B 精修换声")
            b_button.wait_for(state="visible", timeout=10000)
            b_button.click()
            active_class = "bg-[#2a3042]"
            assert active_class in b_button.get_attribute("class")
            if action == "clean_local":
                page.get_by_role("button", name="更多参数").click()
                page.get_by_role("combobox").filter(has=page.get_by_role("option", name="句缘温和降噪清理")).select_option("clean_local")
                execute = page.get_by_role("button", name="生成候选 B")
            else:
                execute = page.get_by_role("button", name="仅重跑 RVC")

            with page.expect_response(lambda res: res.url.endswith("/resing_phrase") and res.request.method == "POST") as pending:
                execute.click()
            response = pending.value
            assert response.request.post_data_json["action"] == action
            assert response.status == (422 if edited else 200)
            if edited:
                detail = response.json()["detail"]
                assert detail["code"] == "accepted_pre_rvc_guide_unavailable"
                expected_action = "降噪" if action == "clean_local" else "重跑 RVC"
                assert expected_action in detail["message"]
                page.get_by_text(detail["message"], exact=False).wait_for(state="visible")
            else:
                page.get_by_text("已为该句生成新候选 B", exact=False).wait_for(state="visible")
            assert active_class in b_button.get_attribute("class")
            assert errors == []

        after = client.get(url).json()["cover"]
        assert after["decisions"] == before["decisions"]
        assert client.get(url + "/audio/candidate", params={"phrase_id": pid, "take_id": tid}).content == pcm_before
        if edited:
            assert not dispatched
            assert after["version"] == before["version"]
            assert after["artifacts"] == before["artifacts"] and after["score"] == before["score"]
        else:
            assert len(dispatched) == 1 and dispatched[0]["reference_vocal_path"] == str(source)
            assert after["artifacts"]["preview_takes"][pid] != tid
