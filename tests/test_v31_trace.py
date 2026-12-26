"""Q01 regression tests: phrase-level tracing, default-off diagnostics switch,
5 fault-injection localizations, unlocalized fallback, and zero-copy when disabled.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from scripts.eval_m1_three_way import run_three_way_eval
from vca_trace import (
    build_audio_checkpoint,
    build_not_applicable_checkpoint,
    is_diagnostics_trace_enabled,
    localize_first_fault,
)
from worker.pipelines.auto_refine import run_v3_local_refine_pipeline
from worker.pipelines.svs_render import TARGET_SR, run_svs_render_pipeline
from worker.pipelines.transcribe_score import align_lyrics_to_notes

SR = 48000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _voiced_signal(dur: float, sr: int = SR, freq: float = 330.0, amp: float = 0.22) -> np.ndarray:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    return (
        amp * np.sin(2.0 * np.pi * freq * t)
        + 0.06 * np.sin(2.0 * np.pi * freq * 2.0 * t)
    ).astype(np.float32)


def _notes(start: float = 1.0, end: float = 2.0) -> list[dict[str, Any]]:
    mid = (start + end) / 2.0
    return [
        {"start": start, "end": mid, "midi": 64},
        {"start": mid, "end": end, "midi": 67},
    ]


def test_q01_diagnostics_switch_default_off_and_no_extra_audio_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default diagnostics switch MUST be off and produce zero extra audio copies."""
    monkeypatch.delenv("VCA_DIAGNOSTICS_TRACE", raising=False)
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")

    assert is_diagnostics_trace_enabled() is False
    assert is_diagnostics_trace_enabled(settings={"diagnostics_trace": False}) is False
    assert is_diagnostics_trace_enabled(settings={"diagnostics_trace": True}) is True

    # Build 3.0s audio with phrase at [1.0, 2.0]
    lead_dry = _write_wav(tmp_path / "lead_dry.wav", _voiced_signal(3.0, freq=330.0))
    direct_a = _write_wav(tmp_path / "direct_a.wav", _voiced_signal(3.0, freq=293.66))
    phrase = align_lyrics_to_notes(_notes(1.0, 2.0), "微风")[0]
    phrase["lyrics_source"] = "confirmed"

    score = {
        "transpose_vocal_semitones": 0,
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 300},
        "phrases": [phrase],
    }
    diag = [{"phrase_id": phrase["id"], "start": 1.0, "end": 2.0, "flagged": True, "suggested_action": "resing_f0"}]

    # Run with diagnostics OFF (default)
    cand_dir_off = tmp_path / "cand_off"
    trace_dir_off = tmp_path / "trace_off"
    res_off = run_v3_local_refine_pipeline(
        {
            "score": score,
            "diagnostics": diag,
            "reference_vocal_path": str(lead_dry),
            "direct_vocal_a_path": str(direct_a),
            "candidates_dir": str(cand_dir_off),
            "trace_dir": str(trace_dir_off),
            "require_rvc": False,
            "diagnostics_trace": False,
        }
    )
    assert phrase["id"] in res_off["candidate_manifest"]
    # Zero extra trace audio copies when diagnostics OFF
    assert not trace_dir_off.exists() or list(trace_dir_off.rglob("*.wav")) == []

    # Run with diagnostics ON: saves ONLY local phrase intermediate slice, NEVER full song copy
    cand_dir_on = tmp_path / "cand_on"
    trace_dir_on = tmp_path / "trace_on"
    res_on = run_v3_local_refine_pipeline(
        {
            "score": score,
            "diagnostics": diag,
            "reference_vocal_path": str(lead_dry),
            "direct_vocal_a_path": str(direct_a),
            "candidates_dir": str(cand_dir_on),
            "trace_dir": str(trace_dir_on),
            "require_rvc": False,
            "diagnostics_trace": True,
        }
    )
    traces = res_on.get("phrase_traces") or {}
    assert phrase["id"] in traces
    tr = traces[phrase["id"]]
    guide_cp = tr["checkpoints"]["pre_rvc_guide"]
    assert guide_cp["applicable"] is True
    assert guide_cp["sample_rate"] == TARGET_SR
    assert guide_cp["start_sample"] == 1 * TARGET_SR
    assert guide_cp["end_sample_exclusive"] == 2 * TARGET_SR
    assert guide_cp["digest"]
    assert guide_cp["active_frame_ratio"] is not None
    assert guide_cp["peak"] is not None
    assert guide_cp["elapsed_ms"] is not None
    assert guide_cp["backend"]
    assert guide_cp["slice_path"] and Path(guide_cp["slice_path"]).is_file()
    # Saved slice must be local phrase (~1.0s), NOT full song (3.0s)
    slice_info = sf.info(guide_cp["slice_path"])
    assert abs(slice_info.frames / slice_info.samplerate - 1.0) < 0.15


def test_q01_direct_path_marks_pre_rvc_guide_not_applicable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct paths (rvc_retry / clean_local / keep_direct) have no SVS guide -> mark pre_rvc_guide not applicable."""
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")
    lead_dry = _write_wav(tmp_path / "lead_dry.wav", _voiced_signal(2.5, freq=330.0))
    direct_a = _write_wav(tmp_path / "direct_a.wav", _voiced_signal(2.5, freq=293.66))
    phrase = align_lyrics_to_notes(_notes(0.5, 1.5), "清风")[0]
    phrase["lyrics_source"] = "confirmed"

    res = run_svs_render_pipeline(
        {
            "score": {"phrases": [phrase]},
            "phrase_ids": [phrase["id"]],
            "phrase_actions": {phrase["id"]: "rvc_retry"},
            "candidate_only": True,
            "cache_dir": str(tmp_path / "cand"),
            "output_vocal_path": str(direct_a),
            "reference_vocal_path": str(lead_dry),
            "diagnostics_trace": True,
            "trace_dir": str(tmp_path / "trace"),
        }
    )
    traces = res.get("phrase_traces") or {}
    assert phrase["id"] in traces
    guide_cp = traces[phrase["id"]]["checkpoints"]["pre_rvc_guide"]
    assert guide_cp["applicable"] is False
    assert guide_cp["status"] == "not_applicable"
    assert guide_cp["slice_path"] == ""


def test_q01_five_injected_faults_and_unlocalized_fallback(tmp_path: Path) -> None:
    """Inject all 5 faults + no-evidence case and verify first_fault localization."""
    lead_raw = _write_wav(tmp_path / "lead_raw.wav", _voiced_signal(3.0, freq=330.0))
    lead_dry = _write_wav(tmp_path / "lead_dry.wav", _voiced_signal(3.0, freq=330.0))
    direct_a = _write_wav(tmp_path / "direct_a.wav", _voiced_signal(3.0, freq=293.66))

    guide_good = _voiced_signal(1.0, freq=330.0)
    guide_silent = np.zeros(SR, dtype=np.float32)

    b_good_wav = _write_wav(tmp_path / "b_good.wav", _voiced_signal(1.0, freq=293.66))
    b_drop = _voiced_signal(1.0, freq=293.66)
    b_drop[int(0.2 * SR) : int(0.8 * SR)] = 0.0
    b_drop_wav = _write_wav(tmp_path / "b_drop.wav", b_drop)

    base_checkpoints = {
        "lead_raw": build_audio_checkpoint("lead_raw", wav_path=lead_raw, start_sec=1.0, end_sec=2.0, backend="sep_karaoke"),
        "lead_dry": build_audio_checkpoint("lead_dry", wav_path=lead_dry, start_sec=1.0, end_sec=2.0, backend="sep_dereverb"),
        "direct_a": build_audio_checkpoint("direct_a", wav_path=direct_a, start_sec=1.0, end_sec=2.0, backend="rvc_v2"),
        "pre_rvc_guide": build_audio_checkpoint(
            "pre_rvc_guide", samples=guide_good, sample_rate=SR, start_sec=1.0, end_sec=2.0, backend="soulx_singer_melody"
        ),
        "candidate_b": build_audio_checkpoint(
            "candidate_b", wav_path=b_good_wav, start_sec=1.0, end_sec=2.0, backend="rvc_v2", is_phrase_clip=True
        ),
        "export_readback": build_audio_checkpoint("export_readback", wav_path=direct_a, start_sec=1.0, end_sec=2.0, backend="splice_v3"),
    }

    # Verify required checkpoint fields on every measured checkpoint
    for cp in base_checkpoints.values():
        assert cp["sample_rate"] == SR
        assert cp["start_sample"] == SR
        assert cp["end_sample_exclusive"] == 2 * SR
        assert cp["digest"]
        assert cp["active_frame_ratio"] is not None and cp["active_frame_ratio"] > 0.8
        assert cp["peak"] is not None and cp["peak"] > 0.1
        assert cp["elapsed_ms"] is not None
        assert cp["backend"]

    # Fault 1: 无词 (missing / unconfirmed lyrics)
    f1 = localize_first_fault(
        {
            "phrase_id": "phr_001",
            "action": "resing_f0",
            "lyrics": {"source": "missing", "text": ""},
            "checkpoints": dict(base_checkpoints),
        }
    )
    assert f1["first_fault"] == "lyrics"
    assert f1["code"] == "lyrics_unconfirmed"

    # Fault 2: 导唱空白 (silent pre_rvc_guide)
    cp_f2 = dict(base_checkpoints)
    cp_f2["pre_rvc_guide"] = build_audio_checkpoint(
        "pre_rvc_guide", samples=guide_silent, sample_rate=SR, start_sec=1.0, end_sec=2.0, backend="soulx_singer_melody"
    )
    cp_f2["candidate_b"] = build_audio_checkpoint(
        "candidate_b", wav_path=b_drop_wav, start_sec=1.0, end_sec=2.0, backend="rvc_v2", is_phrase_clip=True
    )
    f2 = localize_first_fault(
        {
            "phrase_id": "phr_001",
            "action": "resing_f0",
            "lyrics": {"source": "confirmed", "text": "微风"},
            "checkpoints": cp_f2,
        }
    )
    assert f2["first_fault"] == "pre_rvc_guide"

    # Fault 3: B 断音 (A normal, guide normal, candidate_b drops out)
    cp_f3 = dict(base_checkpoints)
    cp_f3["candidate_b"] = build_audio_checkpoint(
        "candidate_b", wav_path=b_drop_wav, start_sec=1.0, end_sec=2.0, backend="rvc_v2", is_phrase_clip=True
    )
    f3 = localize_first_fault(
        {
            "phrase_id": "phr_001",
            "action": "resing_f0",
            "lyrics": {"source": "confirmed", "text": "微风"},
            "checkpoints": cp_f3,
            "candidate_check": {"ok": False, "code": "new_dropout", "message": "候选在原人声有声处出现明显断音"},
        }
    )
    assert f3["first_fault"] == "post_rvc"
    assert f3["code"] == "new_dropout"

    # Fault 4: 旧缓存 (stale cache / take mismatch)
    f4 = localize_first_fault(
        {
            "phrase_id": "phr_001",
            "action": "resing_f0",
            "lyrics": {"source": "confirmed", "text": "微风"},
            "checkpoints": dict(base_checkpoints),
            "cache_audit": {
                "expected_take_id": "take_new",
                "actual_take_id": "take_old",
                "stale_cache": True,
                "reason": "命中旧缓存 take_old 而非当前请求 take_new",
            },
        }
    )
    assert f4["first_fault"] == "stale_cache"
    assert f4["code"] == "stale_take"

    # Fault 5: 播放器 422 (A & B audio normal, client playback returned 422 & fell back to A)
    f5 = localize_first_fault(
        {
            "phrase_id": "phr_001",
            "action": "resing_f0",
            "lyrics": {"source": "confirmed", "text": "微风"},
            "checkpoints": dict(base_checkpoints),
            "client_playback": {
                "loaded_take_id": "take_b1",
                "http_status": 422,
                "media_error": "MEDIA_ERR_SRC_NOT_SUPPORTED",
                "fallback_to_a": True,
                "fallback_reason": "HTTP 422 候选音频校验未通过",
            },
        }
    )
    assert f5["first_fault"] == "client_playback"
    assert f5["code"] == "playback_error"

    # No-evidence case -> explicitly reports "未定位"
    f_none = localize_first_fault(
        {
            "phrase_id": "phr_001",
            "action": "resing_f0",
            "lyrics": {"source": "confirmed", "text": "微风"},
            "checkpoints": {
                "pre_rvc_guide": build_not_applicable_checkpoint("pre_rvc_guide", reason="no_evidence"),
            },
        }
    )
    assert f_none["first_fault"] == "unlocalized"
    assert f_none["first_fault_label"] == "未定位"


def test_q01_api_playback_trace_and_export_readback_checkpoint(tmp_path: Path) -> None:
    """API records client playback 422 fallback with loaded take_id and export readback checkpoint."""
    src = _write_wav(tmp_path / "src.wav", _voiced_signal(2.0, freq=330.0))
    direct_a = _write_wav(tmp_path / "direct_a.wav", _voiced_signal(2.0, freq=293.66))
    cand_b = _write_wav(tmp_path / "cand_b.wav", _voiced_signal(1.0, freq=440.0))
    phrase = align_lyrics_to_notes(_notes(0.5, 1.5), "测试")[0]
    phrase["lyrics_source"] = "confirmed"
    pid = phrase["id"]

    def runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(src), "artifacts": {"lead_dry": str(src)}}
        if stage == "base_convert":
            return {"output_path": str(direct_a), "artifacts": {"direct_vocal_a": str(direct_a), "active_export_path": str(direct_a)}}
        if stage == "phrase_check":
            return {
                "project_score": {"phrases": [phrase]},
                "diagnostics": [{"phrase_id": pid, "start": 0.5, "end": 1.5, "lyrics": "测试", "flagged": True}],
            }
        if stage == "local_refine":
            return {
                "output_path": str(cand_b),
                "artifacts": {
                    "candidate_manifest": {
                        pid: {
                            "phrase_id": pid,
                            "take_id": "take_q01_b1",
                            "action": "resing_f0",
                            "cache_key": "ck1",
                            "wav_path": str(cand_b),
                            "backend": "stub",
                            "start": 0.5,
                            "end": 1.5,
                        }
                    }
                },
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    with TestClient(app) as client:
        # Diagnostics switch defaults to False
        assert client.get("/api/v3/diagnostics_trace").json()["enabled"] is False
        assert client.put("/api/v3/diagnostics_trace", params={"enabled": "true"}).json()["enabled"] is True

        cid = client.post("/api/v3/covers", json={"source_audio_path": str(src), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

        # Record client playback 422 event
        r_pb = client.post(
            f"/api/v3/covers/{cid}/trace/playback",
            json={
                "phrase_id": pid,
                "loaded_take_id": "take_q01_b1",
                "http_status": 422,
                "media_error": "MEDIA_ERR_SRC_NOT_SUPPORTED",
                "fallback_to_a": True,
                "fallback_reason": "候选 B 返回 422，已切回 A",
            },
        )
        assert r_pb.status_code == 200
        trace_out = r_pb.json()["trace"]
        assert trace_out["client_playback"]["loaded_take_id"] == "take_q01_b1"
        assert trace_out["client_playback"]["fallback_to_a"] is True
        assert trace_out["first_fault"] == "client_playback"

        # Adopt B and export -> export_readback checkpoint recorded
        assert client.post(f"/api/v3/covers/{cid}/decisions", json={"phrase_id": pid, "choice": "B"}).status_code == 200
        r_exp = client.post(f"/api/v3/covers/{cid}/export", json={})
        assert r_exp.status_code == 200
        cov = r_exp.json()["cover"]
        exp_trace = (cov["artifacts"].get("phrase_traces") or {}).get(pid) or {}
        assert exp_trace["checkpoints"]["export_readback"]["sample_rate"] == SR
        assert exp_trace["checkpoints"]["export_readback"]["digest"]


def test_q01_eval_harness_trace_flag_default_off_and_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scripts/eval_m1_three_way.py supports opt-in --trace-diagnostics without altering default runs."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    vocal = _write_wav(tmp_path / "dry.wav", _voiced_signal(1.6, freq=330.0))

    out_default = tmp_path / "eval_default"
    s_default = run_three_way_eval(
        vocal_path=vocal,
        out_dir=out_default,
        lyrics_text="晚风吹过",
        seed=7,
        sample_label="q01_default",
        require_rvc=False,
    )
    assert s_default["ok"] is True
    assert not (out_default / "phrase_traces.json").exists()

    out_traced = tmp_path / "eval_traced"
    s_traced = run_three_way_eval(
        vocal_path=vocal,
        out_dir=out_traced,
        lyrics_text="晚风吹过",
        seed=7,
        sample_label="q01_traced",
        require_rvc=False,
        diagnostics_trace=True,
    )
    assert s_traced["ok"] is True
    assert (out_traced / "phrase_traces.json").is_file()
