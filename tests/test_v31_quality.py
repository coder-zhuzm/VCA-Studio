"""Q03 regression tests: unified structured candidate checks, frozen 50ms/6-frame/60% boundary rules,
quiet/breathy/pause/short/corrupt edge cases, guide-stage early skip, per-phrase batch isolation,
A-abnormal review hint, and '改词未完成' lyric-edit failure messaging.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from vca_candidate import (
    CHECK_FRAME_SEC,
    DROPOUT_CONSECUTIVE_FRAMES,
    DROPOUT_RATIO_THRESHOLD,
    check_candidate,
    evaluate_candidate,
    evaluate_guide_audio,
    evaluate_lyrics,
)
from worker.pipelines.auto_refine import run_v3_local_refine_pipeline
from worker.pipelines.svs_render import TARGET_SR, run_svs_render_pipeline
from worker.pipelines.transcribe_score import align_lyrics_to_notes

SR = 16000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _voiced(dur: float, sr: int = SR, amp: float = 0.12, freq: float = 293.66) -> np.ndarray:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_q03_frozen_50ms_6frame_and_60pct_boundaries_and_shared_rests(tmp_path: Path) -> None:
    """Freeze 50ms window, 6 consecutive frames, and 60% ratio rules; test both sides of each threshold."""
    assert CHECK_FRAME_SEC == pytest.approx(0.05)
    assert DROPOUT_CONSECUTIVE_FRAMES == 6
    assert DROPOUT_RATIO_THRESHOLD == pytest.approx(0.60)

    # 1.0s = 20 frames of 50ms each
    frame_n = int(round(SR * 0.05))
    a_seg = _voiced(1.0, sr=SR, amp=0.10)
    a_wav = _write_wav(tmp_path / "a.wav", a_seg)

    # Boundary 1a: 5 consecutive dropout frames (250ms < 300ms, 25% < 60%) -> PASS
    b_5 = a_seg.copy()
    b_5[2 * frame_n : 7 * frame_n] = 0.0
    b5_wav = _write_wav(tmp_path / "b5.wav", b_5)
    res5 = evaluate_candidate(b5_wav, duration=1.0, direct_a=a_wav, start=0.0)
    assert res5["ok"] is True
    assert res5["metrics"]["max_consecutive_dropout_frames"] == 5
    assert check_candidate(b5_wav, 1.0, str(a_wav), 0.0)[0] is True

    # Boundary 1b: 6 consecutive dropout frames (300ms == 6 frames) -> FAIL (new_dropout)
    b_6 = a_seg.copy()
    b_6[2 * frame_n : 8 * frame_n] = 0.0
    b6_wav = _write_wav(tmp_path / "b6.wav", b_6)
    res6 = evaluate_candidate(b6_wav, duration=1.0, direct_a=a_wav, start=0.0)
    assert res6["ok"] is False
    assert res6["code"] == "new_dropout"
    assert res6["metrics"]["max_consecutive_dropout_frames"] == 6
    assert res6["metrics"]["dropout_ms"] >= 300.0
    assert check_candidate(b6_wav, 1.0, str(a_wav), 0.0)[0] is False

    # Boundary 2a: 11/20 = 55% scattered dropout (max run <= 3 < 6) -> PASS
    b_55 = a_seg.copy()
    for idx in (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13):  # 11 frames, max run = 3
        b_55[idx * frame_n : (idx + 1) * frame_n] = 0.0
    b55_wav = _write_wav(tmp_path / "b55.wav", b_55)
    res55 = evaluate_candidate(b55_wav, duration=1.0, direct_a=a_wav, start=0.0)
    assert res55["ok"] is True
    assert res55["metrics"]["dropout_ratio"] == pytest.approx(0.55)

    # Boundary 2b: 12/20 = 60% scattered dropout (max run <= 3 < 6) -> FAIL (new_dropout)
    b_60 = b_55.copy()
    b_60[14 * frame_n : 15 * frame_n] = 0.0  # 12 frames = 60%
    b60_wav = _write_wav(tmp_path / "b60.wav", b_60)
    res60 = evaluate_candidate(b60_wav, duration=1.0, direct_a=a_wav, start=0.0)
    assert res60["ok"] is False
    assert res60["code"] == "new_dropout"
    assert res60["metrics"]["dropout_ratio"] == pytest.approx(0.60)

    # Shared rest / legitimate pause (50% of phrase silent in BOTH A and B) -> PASS
    paused = a_seg.copy()
    paused[4 * frame_n : 14 * frame_n] = 0.0
    a_pause = _write_wav(tmp_path / "a_pause.wav", paused)
    b_pause = _write_wav(tmp_path / "b_pause.wav", paused)
    res_pause = evaluate_candidate(b_pause, duration=1.0, direct_a=a_pause, start=0.0)
    assert res_pause["ok"] is True
    assert res_pause["metrics"]["dropout_ratio"] == 0.0


def test_q03_quiet_breathy_short_corrupt_and_abnormal_a_regressions(tmp_path: Path) -> None:
    """Quiet voice, breathy voice, very short phrase pass; corrupt WAV rejected cleanly; abnormal A flags review."""
    rng = np.random.default_rng(7)

    # 1. Quiet singing (soft amp ~0.008) -> PASS
    quiet = _voiced(1.0, sr=SR, amp=0.008)
    a_q = _write_wav(tmp_path / "a_quiet.wav", quiet)
    b_q = _write_wav(tmp_path / "b_quiet.wav", quiet * 0.85)
    r_q = evaluate_candidate(b_q, duration=1.0, direct_a=a_q, start=0.0)
    assert r_q["ok"] is True

    # 2. Breathy soft singing (soft harmonic + air noise, RMS ~0.006) -> PASS
    breathy = _voiced(1.0, sr=SR, amp=0.004) + rng.normal(0.0, 0.004, SR).astype(np.float32)
    a_br = _write_wav(tmp_path / "a_breathy.wav", breathy)
    b_br = _write_wav(tmp_path / "b_breathy.wav", breathy * 0.9)
    r_br = evaluate_candidate(b_br, duration=1.0, direct_a=a_br, start=0.0)
    assert r_br["ok"] is True

    # 3. Very short phrase (0.18s = 3 frames < 6 frames): voiced passes, silent fails
    short_a = _write_wav(tmp_path / "a_short.wav", _voiced(0.18, sr=SR, amp=0.10))
    short_b_ok = _write_wav(tmp_path / "b_short_ok.wav", _voiced(0.18, sr=SR, amp=0.09))
    short_b_silent = _write_wav(tmp_path / "b_short_silent.wav", np.zeros(int(round(0.18 * SR)), dtype=np.float32))
    assert evaluate_candidate(short_b_ok, duration=0.18, direct_a=short_a, start=0.0)["ok"] is True
    r_short_bad = evaluate_candidate(short_b_silent, duration=0.18, direct_a=short_a, start=0.0)
    assert r_short_bad["ok"] is False
    assert r_short_bad["code"] == "silent_candidate"

    # 4. Corrupt WAV file -> rejected cleanly with structured code (no crash)
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"RIFF\x00\x00\x00\x00BROKEN_GARBAGE")
    r_corrupt = evaluate_candidate(corrupt, duration=1.0, direct_a=a_q, start=0.0)
    assert r_corrupt["ok"] is False
    assert r_corrupt["code"] == "corrupt_audio"
    assert r_corrupt["recovery_action"]

    # 5. Missing file -> resource_missing
    r_miss = evaluate_candidate(tmp_path / "does_not_exist.wav", duration=1.0, direct_a=a_q, start=0.0)
    assert r_miss["ok"] is False
    assert r_miss["code"] == "resource_missing"

    # 6. Direct A itself is silent/abnormal while B is valid -> flags a_needs_review=True
    a_silent = _write_wav(tmp_path / "a_silent.wav", np.zeros(SR, dtype=np.float32))
    b_valid = _write_wav(tmp_path / "b_valid.wav", _voiced(1.0, sr=SR, amp=0.12))
    r_a_abn = evaluate_candidate(b_valid, duration=1.0, direct_a=a_silent, start=0.0)
    assert r_a_abn["ok"] is True
    assert r_a_abn["a_needs_review"] is True
    assert r_a_abn["metrics"]["a_abnormal"] is True


def test_q03_guide_failure_skips_downstream_rvc_and_single_phrase_failure_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guide failure aborts before downstream RVC; one bad phrase in a batch never breaks sibling phrases."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")

    # Quick unit check on evaluate_guide_audio
    g_silent = evaluate_guide_audio(np.zeros(TARGET_SR, dtype=np.float32), TARGET_SR, expected_duration=1.0)
    assert g_silent["ok"] is False
    assert g_silent["first_fault"] == "pre_rvc_guide"

    # Build 2 phrases in the SAME resing_f0 batch:
    # phr_1 guide returns SILENT -> MUST skip downstream RVC!
    # phr_2 guide returns VALID voiced audio -> MUST still succeed in the SAME batch!
    lead_dry = _write_wav(tmp_path / "lead_dry.wav", _voiced(3.5, sr=TARGET_SR, amp=0.18), sr=TARGET_SR)
    direct_a = _write_wav(tmp_path / "direct_a.wav", _voiced(3.5, sr=TARGET_SR, amp=0.16), sr=TARGET_SR)

    p1 = align_lyrics_to_notes([{"start": 0.2, "end": 0.7, "midi": 60}, {"start": 0.7, "end": 1.2, "midi": 62}], "测试")[0]
    p1["id"] = "phr_1"
    p1["lyrics_source"] = "confirmed"
    p2 = align_lyrics_to_notes([{"start": 1.8, "end": 2.3, "midi": 64}, {"start": 2.3, "end": 2.8, "midi": 67}], "微风")[0]
    p2["id"] = "phr_2"
    p2["lyrics_source"] = "confirmed"

    # Inject silent guide for phr_1 and valid guide for phr_2
    def fake_f0_guide(phrase: dict[str, Any], *_args: Any, **_kwargs: Any) -> tuple[np.ndarray, str]:
        if phrase["id"] == "phr_1":
            return np.zeros(TARGET_SR, dtype=np.float32), "fake_silent_guide"
        return _voiced(1.0, sr=TARGET_SR, amp=0.22), "fake_ok_guide"

    monkeypatch.setattr("worker.pipelines.svs_render._synthesize_phrase_f0_guide_vocal", fake_f0_guide)

    # Track downstream pitch_shift / RVC calls: phr_1 MUST NOT reach downstream stage!
    rvc_ckpt_dummy = tmp_path / "fake.pth"
    rvc_ckpt_dummy.write_bytes(b"placeholder")
    rvc_seen_counts: list[int] = []

    def fake_rmvpe(audios: list[np.ndarray], *_a: Any, **_kw: Any):
        rvc_seen_counts.append(len(audios))
        return [np.full(100, 330.0, dtype=np.float32) for _ in audios], "fake_rmvpe"

    def fake_feats(audios: list[np.ndarray], *_a: Any, **_kw: Any):
        return [np.zeros((50, 768), dtype=np.float32) for _ in audios], "fake_hubert"

    monkeypatch.setattr("worker.pipelines.rvc_core.f0_rmvpe.extract_f0_rmvpe_batch", fake_rmvpe)
    monkeypatch.setattr("worker.pipelines.rvc_core.features.extract_768_features_batch", fake_feats)
    monkeypatch.setattr("torch.load", lambda *_a, **_kw: {})

    score = {
        "transpose_vocal_semitones": 0,
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 350},
        "phrases": [p1, p2],
    }
    diags = [
        {"phrase_id": "phr_1", "start": 0.2, "end": 1.2, "flagged": True, "suggested_action": "resing_f0"},
        {"phrase_id": "phr_2", "start": 1.8, "end": 2.8, "flagged": True, "suggested_action": "resing_f0"},
    ]

    res = run_v3_local_refine_pipeline(
        {
            "score": score,
            "diagnostics": diags,
            "reference_vocal_path": str(lead_dry),
            "direct_vocal_a_path": str(direct_a),
            "rvc_checkpoint_path": str(rvc_ckpt_dummy),
            "require_rvc": False,
            "candidates_dir": str(tmp_path / "cands"),
        }
    )

    # Downstream RMVPE/RVC MUST have received ONLY 1 audio (phr_2), skipping phr_1 completely!
    assert rvc_seen_counts == [1], f"Expected downstream RVC to skip silent guide phr_1, got counts={rvc_seen_counts}"
    assert "phr_1" not in res["candidate_manifest"]
    assert "phr_1" in res["skipped_reasons"]
    assert "phr_2" in res["candidate_manifest"]
    assert Path(res["candidate_manifest"]["phr_2"]["wav_path"]).is_file()
    # Trace for phr_1 MUST point to pre_rvc_guide!
    assert res["phrase_traces"]["phr_1"]["first_fault"] == "pre_rvc_guide"


def test_q03_lyric_edit_failure_reports_gaici_weiwancheng_and_keeps_a_playable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When lyric modification fails (reflow, alignment, or render), response MUST include '改词未完成' and keep A intact."""
    a_wav = _write_wav(tmp_path / "a.wav", _voiced(2.0, sr=SR, amp=0.15), sr=SR)
    a_bytes = a_wav.read_bytes()
    phrase = align_lyrics_to_notes([{"start": 0.5, "end": 1.0, "midi": 60}, {"start": 1.0, "end": 1.5, "midi": 62}], "旧词")[0]
    phrase["lyrics_source"] = "confirmed"
    pid = phrase["id"]

    # evaluate_lyrics structured check
    bad_l = evaluate_lyrics({"id": pid, "lyrics_source": "missing", "notes": [{"char": "", "type": "lyric"}]})
    assert bad_l["ok"] is False
    assert bad_l["code"] == "lyrics_unconfirmed"

    def runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(a_wav), "artifacts": {"lead_dry": str(a_wav)}}
        if stage == "base_convert":
            return {"output_path": str(a_wav), "artifacts": {"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)}}
        if stage == "phrase_check":
            return {
                "project_score": {"phrases": [phrase]},
                "diagnostics": [{"phrase_id": pid, "start": 0.5, "end": 1.5, "lyrics": "旧词", "flagged": True}],
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    orch = app.state.v3_orchestrator
    monkeypatch.setattr(orch, "_dispatch_worker_stage", lambda **_kw: {"skipped_reasons": {pid: "SoulX 合成失败"}})

    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert orch.wait_until_idle(timeout=5.0)

        # Case 1: Too many characters for 1.0s notes -> lyric reflow incomplete -> 422 with "改词未完成"
        r_over = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": pid, "action": "resing_midi", "new_lyrics": "一二三四五六七八九十十一十二"},
        )
        assert r_over.status_code == 422
        assert "改词未完成" in r_over.json()["detail"]

        # Case 2: Valid new lyrics, but worker synthesis fails -> 422 with "改词未完成"
        r_fail = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": pid, "action": "resing_midi", "new_lyrics": "新词"},
        )
        assert r_fail.status_code == 422
        assert "改词未完成" in r_fail.json()["detail"]

        # Invalid B cannot be adopted; original A remains playable and byte-identical
        assert client.post(f"/api/v3/covers/{cid}/decisions", json={"phrase_id": pid, "choice": "B"}).status_code == 422
        assert client.get(f"/api/v3/covers/{cid}/audio/direct_a").status_code == 200
        assert a_wav.read_bytes() == a_bytes


def test_q03_end_to_end_missing_lyrics_fill_b1_failed_b2_preview_adopt_undo_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full M0 workflow: missing lyrics -> user fills lyrics -> B1 -> failed B2 retry -> preview/adopt/undo/export."""
    a_wav = _write_wav(tmp_path / "direct_a.wav", _voiced(2.0, sr=SR, amp=0.16, freq=220.0), sr=SR)
    a_bytes_before = a_wav.read_bytes()
    phrase = align_lyrics_to_notes([{"start": 0.5, "end": 1.0, "midi": 60}, {"start": 1.0, "end": 1.5, "midi": 62}], "")[0]
    assert phrase["lyrics_source"] == "missing"
    pid = phrase["id"]

    def runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(a_wav), "artifacts": {"lead_dry": str(a_wav)}}
        if stage == "base_convert":
            return {"output_path": str(a_wav), "artifacts": {"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)}}
        if stage == "phrase_check":
            return {
                "project_score": {"phrases": [phrase]},
                "diagnostics": [{"phrase_id": pid, "start": 0.5, "end": 1.5, "lyrics": "", "flagged": True}],
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    orch = app.state.v3_orchestrator
    attempt_state = {"n": 0}

    def dispatch(**kwargs: Any) -> dict[str, Any]:
        attempt_state["n"] += 1
        data = kwargs["payload"]
        out = Path(data["cache_dir"]) / f"cand_{attempt_state['n']}.wav"
        if attempt_state["n"] == 1:
            _write_wav(out, _voiced(1.0, sr=SR, amp=0.18, freq=392.0), sr=SR)
        else:
            # B2 retry produces silent failure
            _write_wav(out, np.zeros(SR, dtype=np.float32), sr=SR)
        return {
            "candidate_manifest": {
                pid: {
                    "phrase_id": pid,
                    "action": data["phrase_actions"][pid],
                    "cache_key": f"ck_{attempt_state['n']}",
                    "wav_path": str(out),
                    "backend": "stub_soulx",
                    "start": 0.5,
                    "end": 1.5,
                }
            },
            "phrase_traces": {
                pid: {
                    "phrase_id": pid,
                    "action": data["phrase_actions"][pid],
                    "start": 0.5,
                    "end": 1.5,
                    "lyrics": {"source": "confirmed", "text": "晴空"},
                    "checkpoints": {},
                }
            },
        }

    monkeypatch.setattr(orch, "_dispatch_worker_stage", dispatch)
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert orch.wait_until_idle(timeout=5.0)
        cov0 = client.get(f"/api/v3/covers/{cid}").json()["cover"]

        # 1. Missing lyrics blocks resing without dispatching worker
        r_block = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": pid, "action": "resing_f0", "expected_version": cov0["version"]},
        )
        assert r_block.status_code == 422
        assert attempt_state["n"] == 0

        # 2. User fills lyrics -> generates B1
        r_b1 = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": pid, "action": "resing_f0", "new_lyrics": "晴空", "expected_version": cov0["version"]},
        )
        assert r_b1.status_code == 200, r_b1.text
        t_b1 = r_b1.json()["take_id"]
        b1_path = Path(r_b1.json()["candidate"]["wav_path"])
        cov1 = r_b1.json()["cover"]

        # 3. Retry B2 fails (silent) -> 422, B1 remains intact and previewable
        r_b2_fail = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": pid, "action": "resing_f0", "expected_version": cov1["version"]},
        )
        assert r_b2_fail.status_code == 422
        r_prev = client.get(f"/api/v3/covers/{cid}/audio/candidate", params={"phrase_id": pid, "take_id": t_b1})
        assert r_prev.status_code == 200
        assert r_prev.content == b1_path.read_bytes()

        # 4. Adopt B1 -> Export -> verify B1 audio + export_readback trace on same span [0.5, 1.5]
        r_adopt = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": pid, "choice": "B", "take_id": t_b1, "expected_version": cov1["version"]},
        )
        assert r_adopt.status_code == 200
        r_exp = client.post(f"/api/v3/covers/{cid}/export", json={"label": "e2e_b1"})
        assert r_exp.status_code == 200
        exp_cov = r_exp.json()["cover"]
        exp_trace = exp_cov["artifacts"]["phrase_traces"][pid]
        assert exp_trace["start"] == 0.5 and exp_trace["end"] == 1.5
        assert exp_trace["checkpoints"]["export_readback"]["status"] == "ok"

        # 5. Undo -> restores unselected state -> Export returns direct A
        r_undo = client.post(f"/api/v3/covers/{cid}/undo", json={"expected_version": exp_cov["version"]})
        assert r_undo.status_code == 200
        assert pid not in (r_undo.json()["cover"]["decisions"].get("phrases") or {})
        r_exp_a = client.post(f"/api/v3/covers/{cid}/export", json={"label": "e2e_after_undo"})
        assert r_exp_a.status_code == 200
        assert r_exp_a.json()["export"]["replaced_phrases"] == []
        assert a_wav.read_bytes() == a_bytes_before

