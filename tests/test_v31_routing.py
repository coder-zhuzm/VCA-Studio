"""V3.1 Q07 regression tests: decision-table routing, serial fallback budgeting, cross-restart caps, cancellation, OOM, missing SoulX/index, and user-decision preservation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from worker.pipelines.auto_refine import (
    plan_phrase_repair_route,
    run_v3_local_refine_pipeline,
)

SR = 48000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _tone(freq: float = 330.0, dur: float = 1.2, sr: int = SR) -> np.ndarray:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    return (0.25 * np.sin(2.0 * np.pi * freq * t) + 0.12 * np.sin(2.0 * np.pi * 3800.0 * t)).astype(np.float32)


def _phrase(pid: str = "phr_1", start: float = 0.0, end: float = 1.2, confirmed: bool = True) -> dict:
    return {
        "id": pid,
        "start": start,
        "end": end,
        "orig_lyrics": "晚风轻吹",
        "new_lyrics": "晚风轻吹",
        "lyrics_source": "confirmed" if confirmed else "asr",
        "lyrics_confirmed": confirmed,
        "lyrics_language": "zh",
        "pronunciation_verified": confirmed,
        "notes": [
            {"id": f"{pid}_n{i+1}", "start": start + i * 0.3, "end": start + (i + 1) * 0.3, "midi": 64, "char": ch, "type": "lyric"}
            for i, ch in enumerate("晚风轻吹")
        ],
    }


def test_q07_decision_table_and_zero_calls_when_no_anomaly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Q07: decision table chooses exact primary/fallback; clean phrases trigger zero render calls."""
    # Clean -> keep_direct, no fallback
    r_clean = plan_phrase_repair_route(_phrase(), {"flagged": False, "issue_type": "clean"}, soulx_available=True)
    assert r_clean["primary"] == "keep_direct" and r_clean["fallback"] is None

    # rvc_mumble with confirmed lyrics -> primary rvc_retry, fallback resing_f0 (when SoulX available)
    r_mumble = plan_phrase_repair_route(_phrase(), {"flagged": True, "issue_type": "rvc_mumble", "suggested_action": "rvc_retry"}, soulx_available=True)
    assert r_mumble["primary"] == "rvc_retry" and r_mumble["fallback"] == "resing_f0"

    # rvc_mumble with unconfirmed lyrics -> primary rvc_retry, NO SVS fallback!
    r_mumble_unconf = plan_phrase_repair_route(_phrase(confirmed=False), {"flagged": True, "issue_type": "rvc_mumble", "suggested_action": "rvc_retry"}, soulx_available=True)
    assert r_mumble_unconf["primary"] == "rvc_retry" and r_mumble_unconf["fallback"] is None

    # source_mumble -> primary resing_f0, fallback resing_midi
    r_src = plan_phrase_repair_route(_phrase(), {"flagged": True, "issue_type": "source_mumble", "suggested_action": "resing_f0"}, soulx_available=True)
    assert r_src["primary"] == "resing_f0" and r_src["fallback"] == "resing_midi"

    # dereverb_damage -> primary rvc_retry (lead_raw), no blind SVS fallback
    r_derev = plan_phrase_repair_route(_phrase(), {"flagged": True, "issue_type": "dereverb_damage", "preferred_source": "lead_raw", "suggested_action": "rvc_retry"}, soulx_available=True)
    assert r_derev["primary"] == "rvc_retry" and r_derev["fallback"] is None

    # No anomaly -> ZERO render invocations
    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", lambda *_: pytest.fail("Should not render when clean"))
    res = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": [_phrase()]},
            "diagnostics": [{"phrase_id": "phr_1", "flagged": False, "issue_type": "clean", "suggested_action": "keep_direct"}],
            "candidates_dir": str(tmp_path / "cands"),
        }
    )
    assert res["candidate_manifest"] == {}
    assert res["auto_attempts_used"] == 0


def test_q07_serial_fallback_when_primary_rejected_and_both_fail_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q07: primary fails -> tries distinct fallback once; when both fail, records attempts & keeps A."""
    sr = SR
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    src = 0.25 * np.sin(2.0 * np.pi * 300.0 * t) + 0.18 * np.sin(2.0 * np.pi * 4200.0 * t)
    muffled = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    src_p = _write_wav(tmp_path / "src.wav", src, sr)
    dir_p = _write_wav(tmp_path / "dir_a.wav", muffled, sr)
    orig_a_bytes = dir_p.read_bytes()

    actions_called: list[str] = []

    def fake_render_both_fail(payload: dict) -> dict:
        act = payload["phrase_actions"]["phr_1"]
        actions_called.append(act)
        out = Path(payload["cache_dir"]) / f"{act}.wav"
        if act == "rvc_retry":
            _write_wav(out, muffled, sr)  # unimproved -> rejected by Q05 gate
        else:
            _write_wav(out, np.zeros(int(sr * 1.2), dtype=np.float32), sr)  # silent -> rejected by Q03 gate
        return {
            "candidate_manifest": {
                "phr_1": {
                    "phrase_id": "phr_1",
                    "action": act,
                    "cache_key": f"k_{act}",
                    "wav_path": str(out),
                    "backend": "stub",
                    "start": 0.0,
                    "end": 1.2,
                }
            }
        }

    monkeypatch.setattr("worker.pipelines.auto_refine._has_soulx_backend", lambda *a, **kw: True)
    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", fake_render_both_fail)

    res = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": [_phrase()], "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [300.0] * 120}},
            "diagnostics": [{"phrase_id": "phr_1", "start": 0.0, "end": 1.2, "flagged": True, "issue_type": "rvc_mumble", "suggested_action": "rvc_retry"}],
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "candidates_dir": str(tmp_path / "cands"),
            "rvc_index_path": "",  # missing index works cleanly
            "require_rvc": False,
            "preset": {"index_rate": 0.0, "protect": 0.33, "rms_mix_rate": 0.8},
        }
    )
    # Tried primary (rvc_retry), then distinct fallback (resing_f0), then stopped (cap=2)
    assert actions_called == ["rvc_retry", "resing_f0"]
    assert res["candidate_manifest"] == {}
    assert res["auto_attempts_used"] == 2
    hist = res["attempt_history"]["phr_1"]
    assert len(hist) == 2
    assert hist[0]["method"] == "rvc_retry" and hist[0]["status"] == "rejected"
    assert hist[1]["method"] == "resing_f0" and hist[1]["status"] == "rejected"
    for rec in hist:
        assert rec["input_digest"]
        assert isinstance(rec["elapsed_ms"], (int, float))
        assert rec["rejection_reason"]
    assert dir_p.read_bytes() == orig_a_bytes


def test_q07_attempt_cap_persists_across_restart_and_user_decisions_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q07: auto attempt caps survive restart via persisted history; user decisions are never overwritten."""
    src_p = _write_wav(tmp_path / "src.wav", _tone(), SR)
    dir_p = _write_wav(tmp_path / "dir_a.wav", _tone(), SR)
    calls: list[str] = []

    def fake_render(payload: dict) -> dict:
        pid = payload["phrase_ids"][0]
        calls.append(pid)
        out = Path(payload["cache_dir"]) / f"{pid}.wav"
        _write_wav(out, _tone(350.0), SR)
        return {
            "candidate_manifest": {
                pid: {
                    "phrase_id": pid,
                    "action": payload["phrase_actions"][pid],
                    "cache_key": "k",
                    "wav_path": str(out),
                    "backend": "stub",
                    "start": 0.0,
                    "end": 1.2,
                }
            }
        }

    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", fake_render)

    # Simulate restart where phr_1 already exhausted its 2-attempt cap AND phr_2 already has user decision "A"
    p1 = _phrase("phr_1", 0.0, 1.2)
    p2 = _phrase("phr_2", 1.5, 2.7)
    res = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": [p1, p2]},
            "diagnostics": [
                {"phrase_id": "phr_1", "start": 0.0, "end": 1.2, "flagged": True, "issue_type": "source_mumble", "suggested_action": "resing_f0"},
                {"phrase_id": "phr_2", "start": 1.5, "end": 2.7, "flagged": True, "issue_type": "source_mumble", "suggested_action": "resing_f0"},
            ],
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "candidates_dir": str(tmp_path / "cands"),
            "require_rvc": False,
            "prior_attempt_history": {
                "phr_1": [
                    {"attempt_index": 1, "method": "resing_f0", "status": "rejected", "rejection_reason": "prior1"},
                    {"attempt_index": 2, "method": "resing_midi", "status": "rejected", "rejection_reason": "prior2"},
                ]
            },
            "prior_attempts_used": 2,
            "max_auto_attempts_per_phrase": 2,
            "existing_decisions": {"phr_2": {"choice": "A", "action": "keep_direct"}},
        }
    )
    assert calls == []
    assert res["candidate_manifest"] == {}
    assert "上限" in res["skipped_reasons"]["phr_1"]
    assert "用户" in res["skipped_reasons"]["phr_2"] or res["attempt_history"]["phr_2"][-1]["status"] == "skipped"


def test_q07_oom_and_cancellation_stop_subsequent_attempts_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q07: OOM releases resources & returns deterministic error; cancel stops launching next attempts."""
    src_p = _write_wav(tmp_path / "src.wav", _tone(), SR)
    dir_p = _write_wav(tmp_path / "dir_a.wav", _tone(), SR)

    # 1. OOM during primary -> deterministic rejection, does NOT launch fallback!
    oom_calls: list[str] = []

    def fake_oom(payload: dict) -> dict:
        oom_calls.append(payload["phrase_actions"]["phr_1"])
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr("worker.pipelines.auto_refine._has_soulx_backend", lambda *a, **kw: True)
    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", fake_oom)
    res_oom = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": [_phrase()]},
            "diagnostics": [{"phrase_id": "phr_1", "start": 0.0, "end": 1.2, "flagged": True, "issue_type": "rvc_mumble", "suggested_action": "rvc_retry"}],
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "candidates_dir": str(tmp_path / "cands_oom"),
            "require_rvc": False,
        }
    )
    assert len(oom_calls) == 1  # did not launch fallback after OOM!
    assert "phr_1" not in res_oom["candidate_manifest"]
    assert res_oom["attempt_history"]["phr_1"][0]["first_fault"] == "oom"

    # 2. Cancellation flag -> stops BEFORE starting subsequent phrase attempts
    cancel_file = tmp_path / ".cancelled"
    cancel_calls: list[str] = []

    def fake_cancel_after_first(payload: dict) -> dict:
        pid = payload["phrase_ids"][0]
        cancel_calls.append(pid)
        cancel_file.write_text("1", encoding="utf-8")
        out = Path(payload["cache_dir"]) / f"{pid}.wav"
        _write_wav(out, _tone(350.0), SR)
        return {
            "candidate_manifest": {
                pid: {
                    "phrase_id": pid,
                    "action": payload["phrase_actions"][pid],
                    "cache_key": "k",
                    "wav_path": str(out),
                    "backend": "stub",
                    "start": 0.0,
                    "end": 1.2,
                }
            }
        }

    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", fake_cancel_after_first)
    res_cancel = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": [_phrase("phr_1", 0.0, 1.2), _phrase("phr_2", 1.5, 2.7)]},
            "diagnostics": [
                {"phrase_id": "phr_1", "start": 0.0, "end": 1.2, "flagged": True, "issue_type": "inter_phrase_noise", "suggested_action": "clean_local"},
                {"phrase_id": "phr_2", "start": 1.5, "end": 2.7, "flagged": True, "issue_type": "source_mumble", "suggested_action": "resing_f0"},
            ],
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "candidates_dir": str(tmp_path / "cands_cancel"),
            "require_rvc": False,
            "cancel_flag_path": str(cancel_file),
        }
    )
    assert cancel_calls == ["phr_1"]
    assert res_cancel["cancelled"] is True
    assert "phr_2" not in res_cancel["candidate_manifest"]


def test_v311_p0_01_missing_rvc_ckpt_and_bypass_backend_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-01: auto_refine defaults to require_rvc=True, refuses missing/empty RVC ckpt and rejects bypass_no_rvc candidates."""
    src_p = _write_wav(tmp_path / "src.wav", _tone(330.0, 2.0), SR)
    dir_p = _write_wav(tmp_path / "dir_a.wav", _tone(260.0, 2.0), SR)
    missing_ckpt = tmp_path / "missing_model.pth"

    # 1. Missing checkpoint -> ZERO render calls, ZERO candidates, direct_only_reason set
    monkeypatch.setattr(
        "worker.pipelines.auto_refine.run_svs_render_pipeline",
        lambda *_: pytest.fail("Must NOT render when RVC checkpoint is missing under default require_rvc=True"),
    )
    res_missing = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": [_phrase("phr_1", 0.0, 1.2)]},
            "diagnostics": [{"phrase_id": "phr_1", "start": 0.0, "end": 1.2, "flagged": True, "issue_type": "inter_phrase_noise", "suggested_action": "clean_local"}],
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "rvc_checkpoint_path": str(missing_ckpt),
            "candidates_dir": str(tmp_path / "cands_missing"),
        }
    )
    assert res_missing["candidate_manifest"] == {}
    assert "phr_1" in res_missing["skipped_reasons"]
    assert "RVC" in res_missing["direct_only_reason"]

    # 2. Even if a render stub returns rvc_backend="bypass_no_rvc", auto_refine rejects it strictly!
    dummy_ckpt = tmp_path / "dummy.pth"
    dummy_ckpt.write_bytes(b"weights")

    def fake_bypass(payload: dict) -> dict:
        assert payload.get("require_rvc") is True
        pid = payload["phrase_ids"][0]
        out = Path(payload["cache_dir"]) / f"{pid}.wav"
        _write_wav(out, _tone(330.0, 1.2), SR)
        return {
            "candidate_manifest": {
                pid: {
                    "phrase_id": pid,
                    "action": payload["phrase_actions"][pid],
                    "cache_key": "k_bypass",
                    "wav_path": str(out),
                    "backend": "orig_lead_dry_clean_local",
                    "rvc_backend": "bypass_no_rvc",
                    "start": 0.0,
                    "end": 1.2,
                }
            }
        }

    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", fake_bypass)
    res_bypass = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": [_phrase("phr_1", 0.0, 1.2)]},
            "diagnostics": [{"phrase_id": "phr_1", "start": 0.0, "end": 1.2, "flagged": True, "issue_type": "inter_phrase_noise", "suggested_action": "clean_local"}],
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "rvc_checkpoint_path": str(dummy_ckpt),
            "candidates_dir": str(tmp_path / "cands_bypass"),
        }
    )
    assert res_bypass["candidate_manifest"] == {}
    assert "phr_1" in res_bypass["skipped_reasons"]
    assert res_bypass["attempt_history"]["phr_1"][0]["status"] == "rejected"


def test_v311_p1_02_per_cover_attempt_cap_slices_batch_strictly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-02: with 11/12 attempts used and 3 flagged phrases remaining, auto_refine executes exactly 1 and stops at 12."""
    src_p = _write_wav(tmp_path / "src.wav", _tone(330.0, 5.0), SR)
    dir_p = _write_wav(tmp_path / "dir_a.wav", _tone(260.0, 5.0), SR)
    dummy_ckpt = tmp_path / "dummy.pth"
    dummy_ckpt.write_bytes(b"weights")

    rendered_batches: list[list[str]] = []

    def fake_render(payload: dict) -> dict:
        pids = list(payload["phrase_ids"])
        rendered_batches.append(pids)
        manifest = {}
        for pid in pids:
            out = Path(payload["cache_dir"]) / f"{pid}.wav"
            _write_wav(out, _tone(350.0, 1.2), SR)
            phr = next(p for p in payload["score"]["phrases"] if p["id"] == pid)
            manifest[pid] = {
                "phrase_id": pid,
                "action": payload["phrase_actions"][pid],
                "cache_key": f"k_{pid}",
                "wav_path": str(out),
                "backend": "stub",
                "rvc_backend": "rvc_v2_stub",
                "start": phr["start"],
                "end": phr["end"],
            }
        return {"candidate_manifest": manifest}

    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", fake_render)
    phrases = [_phrase("phr_1", 0.0, 1.2), _phrase("phr_2", 1.5, 2.7), _phrase("phr_3", 3.0, 4.2)]
    diags = [
        {"phrase_id": p["id"], "start": p["start"], "end": p["end"], "flagged": True, "issue_type": "inter_phrase_noise", "suggested_action": "clean_local"}
        for p in phrases
    ]
    res = run_v3_local_refine_pipeline(
        {
            "score": {"phrases": phrases},
            "diagnostics": diags,
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "rvc_checkpoint_path": str(dummy_ckpt),
            "candidates_dir": str(tmp_path / "cands_cap"),
            "prior_attempts_used": 11,
            "max_auto_attempts_per_cover": 12,
        }
    )
    assert rendered_batches == [["phr_1"]]
    assert res["auto_attempts_used"] == 12
    assert list(res["candidate_manifest"].keys()) == ["phr_1"]
    assert "phr_2" in res["skipped_reasons"] and "上限" in res["skipped_reasons"]["phr_2"]
    assert "phr_3" in res["skipped_reasons"] and "上限" in res["skipped_reasons"]["phr_3"]
