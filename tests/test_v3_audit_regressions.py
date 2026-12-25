"""Audit regression & real-dispatch integration tests covering all 6 P0/P1 findings:

1. P0: Real LocalSubprocessDispatcher path from V3CoverOrchestrator._dispatch_worker_stage (no mock runner).
2. P0: scripts/eval_m1_three_way.py returns ok=False & non-zero exit code when variants fail.
3. P1: scripts/eval_m1_three_way.py purges stale raw/blind WAVs and never reuses failed-run audio.
4. P1: Clean separated lead + loud separated backing harmony is NOT misclassified as harmony_bleed.
5. P1: Shared local GPU execution lock serializes concurrent V2 / V3 / manual resing dispatches.
6. P1: Offline manifest verifies exact worker paths (hubert/contentvec/config.json, full SoulX runtime contract).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.dispatchers import local_runner
from app.dispatchers.local_runner import LocalSubprocessDispatcher
from app.server import create_app
from app.services.offline_manifest import inspect_offline_capabilities
from scripts import eval_m1_three_way
from worker.pipelines.phrase_diagnostics import diagnose_cover_phrases


def _write_wav(path: Path, wav: np.ndarray, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _sine(freq: float, dur: float, sr: int = 48000, amp: float = 0.28) -> np.ndarray:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_p0_real_v3_orchestrator_dispatch_to_local_subprocess_worker(tmp_path: Path) -> None:
    """Real integration test: V3CoverOrchestrator._dispatch_worker_stage invokes real LocalSubprocessDispatcher."""
    data_dir = tmp_path / "data"
    app = create_app(db_path=data_dir / "vca.sqlite3", data_dir=data_dir, v3_auto_recover=False)

    # 1. Echo job through real LocalSubprocessDispatcher -> python -m worker.cli run
    progress_events: list[tuple[str, float, str]] = []
    echo_out = app.state.v3_orchestrator._dispatch_worker_stage(
        job_type="echo",
        payload={"ping": "v3_real_dispatch"},
        work_dir=tmp_path / "work_echo",
        progress_cb=lambda s, p, m: progress_events.append((s, p, m)),
        cover_id="cov_real_test",
    )
    assert echo_out["echo"]["ping"] == "v3_real_dispatch"
    assert len(progress_events) >= 1

    # 2. Real v3_diagnose job through real subprocess worker
    sr = 48000
    lead = _write_wav(tmp_path / "lead.wav", _sine(330.0, 1.0, sr), sr)
    direct = _write_wav(tmp_path / "direct.wav", _sine(330.0, 1.0, sr), sr)
    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 100},
        "phrases": [
            {
                "id": "phr_001",
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "微风轻吹",
                "notes": [{"start": 0.0, "end": 1.0, "midi": 64, "char": "微", "type": "lyric"}],
            }
        ],
    }
    diag_out = app.state.v3_orchestrator._dispatch_worker_stage(
        job_type="v3_diagnose",
        payload={
            "score": score,
            "source_vocal_path": str(lead),
            "direct_vocal_path": str(direct),
        },
        work_dir=tmp_path / "work_diag",
        progress_cb=lambda _s, _p, _m: None,
        cover_id="cov_real_test",
    )
    assert diag_out["total_phrases"] == 1
    assert diag_out["flagged_count"] == 0


def test_p0_real_v3_cover_end_to_end_without_mock_stage_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real V3 cover queue runs _default_stage_runner + real LocalSubprocessDispatcher (no fake stage_runner)."""
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    data_dir = tmp_path / "data"
    dry_wav = _write_wav(tmp_path / "dry_real.wav", _sine(293.66, 1.2, 48000), 48000)

    app = create_app(db_path=data_dir / "vca.sqlite3", data_dir=data_dir, v3_auto_recover=False)
    with TestClient(app) as client:
        # No singer checkpoint needed when VCA_ALLOW_TEST_FALLBACK=1; test dry_vocal -> base_convert -> finalize
        res = client.post(
            "/api/v3/covers",
            json={
                "source_audio_path": str(dry_wav),
                "input_mode": "dry_vocal",
                "auto_refine": False,
                "name": "RealSubprocessCover",
            },
        )
        assert res.status_code == 200
        cover_id = res.json()["cover"]["id"]

        deadline = time.time() + 30.0
        cov: dict[str, Any] = {}
        while time.time() < deadline:
            cov = client.get(f"/api/v3/covers/{cover_id}").json()["cover"]
            if cov["status"] in ("completed", "completed_direct_only", "failed", "cancelled"):
                break
            time.sleep(0.1)

        assert cov["status"] == "completed", f"Unexpected status: {cov.get('status')} error={cov.get('error')}"
        assert Path(cov["artifacts"]["direct_vocal_a"]).is_file()
        assert Path(cov["artifacts"]["active_export_path"]).is_file()
        assert len(cov["artifacts"]["export_versions"]) >= 1

        # Also exercise all 5 real stages (prepare -> base_convert -> phrase_check -> local_refine -> finalize)
        res2 = client.post(
            "/api/v3/covers",
            json={
                "source_audio_path": str(dry_wav),
                "input_mode": "dry_vocal",
                "auto_refine": True,
                "lyrics_text": "微风吹过",
                "name": "RealSubprocessCoverRefine",
            },
        )
        assert res2.status_code == 200
        cid2 = res2.json()["cover"]["id"]
        deadline2 = time.time() + 45.0
        cov2: dict[str, Any] = {}
        while time.time() < deadline2:
            cov2 = client.get(f"/api/v3/covers/{cid2}").json()["cover"]
            if cov2["status"] in ("completed", "completed_direct_only", "needs_review", "failed", "cancelled"):
                break
            time.sleep(0.1)
        assert cov2["status"] in ("completed", "completed_direct_only", "needs_review"), (
            f"Unexpected status: {cov2.get('status')} error={cov2.get('error')}"
        )
        assert Path(cov2["artifacts"]["direct_vocal_a"]).is_file()


def test_p0_and_p1_eval_three_way_failure_exit_code_and_no_stale_wav_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When variants fail, eval_m1_three_way must return exit code 1, ok=False, and NEVER reuse stale WAVs."""
    sr = 48000
    vocal = _write_wav(tmp_path / "dry.wav", _sine(261.63, 1.0, sr), sr)
    out_dir = tmp_path / "eval_out"
    raw_dir = out_dir / "raw"
    blind_dir = out_dir / "blind"

    # Pre-seed stale WAVs from a previous run
    stale_direct = _write_wav(raw_dir / "direct.wav", _sine(220.0, 0.8, sr), sr)
    stale_f0 = _write_wav(raw_dir / "f0_melody.wav", _sine(220.0, 0.8, sr), sr)
    stale_midi = _write_wav(raw_dir / "midi_score.wav", _sine(220.0, 0.8, sr), sr)
    stale_blind = _write_wav(blind_dir / "stale_test_candidate_A.wav", _sine(220.0, 0.8, sr), sr)
    assert stale_direct.is_file() and stale_f0.is_file() and stale_midi.is_file() and stale_blind.is_file()

    # Case 1: ALL 3 variants fail -> must purge stale WAVs, ok=False, blind_key={}, CLI returns 1
    def _always_fail(_payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("simulated render failure")

    monkeypatch.setattr(eval_m1_three_way, "run_svs_render_pipeline", _always_fail)
    rc = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--lyrics", "测试", "--label", "stale_test", "--allow-no-rvc"]
    )
    assert rc == 1
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["ok"] is False
    assert summary["succeeded_variants"] == []
    assert set(summary["failed_variants"]) == {"direct", "f0_melody", "midi_score"}
    assert summary["blind_key"] == {}
    assert not stale_direct.exists()
    assert not stale_f0.exists()
    assert not stale_midi.exists()
    assert not stale_blind.exists()
    for v in summary["variants"].values():
        assert v["ok"] is False
        assert v["raw_path"] == ""

    # Case 2: Only direct succeeds while f0_melody & midi_score fail (even with pre-seeded stale f0_melody.wav)
    _write_wav(raw_dir / "f0_melody.wav", _sine(220.0, 0.8, sr), sr)

    def _only_direct_ok(payload: dict[str, Any]) -> dict[str, Any]:
        actions = payload.get("phrase_actions") or {}
        if "keep_direct" in actions.values():
            _write_wav(Path(payload["output_vocal_path"]), _sine(330.0, 1.0, sr), sr)
            return {"svs_backends": ["direct"], "rvc_applied": False, "rvc_backends": ["bypass_no_rvc"]}
        raise RuntimeError("SoulX missing")

    monkeypatch.setattr(eval_m1_three_way, "run_svs_render_pipeline", _only_direct_ok)
    # Default strict mode -> rc=1 because f0_melody & midi_score failed, AND stale f0_melody.wav is purged!
    rc_strict = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--lyrics", "测试", "--label", "stale_test", "--allow-no-rvc"]
    )
    assert rc_strict == 1
    s2 = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert s2["ok"] is False
    assert s2["succeeded_variants"] == ["direct"]
    assert s2["variants"]["f0_melody"]["ok"] is False
    assert s2["variants"]["f0_melody"]["raw_path"] == ""
    assert not (raw_dir / "f0_melody.wav").exists()
    assert len(s2["blind_key"]) == 1
    assert next(iter(s2["blind_key"].values()))["variant"] == "direct"


def test_p1_clean_lead_with_loud_separated_backing_is_not_flagged_as_harmony_bleed(tmp_path: Path) -> None:
    """A 100% cleanly separated lead vocal must NOT be flagged as harmony_bleed even when backing track is loud."""
    sr = 48000
    dur = 1.5
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # Rich harmonic clean lead vocal @ 261.63 Hz (C4) with gentle natural vibrato
    f_lead = 261.63
    vib_phase = 2.0 * np.pi * f_lead * t + 0.35 * np.sin(2.0 * np.pi * 5.2 * t)
    clean_lead = (
        0.24 * np.sin(vib_phase)
        + 0.10 * np.sin(2.0 * vib_phase)
        + 0.05 * np.sin(3.0 * vib_phase)
        + 0.04 * np.sin(2.0 * np.pi * 3100.0 * t)
    ).astype(np.float32)

    # Loud, completely separated backing harmony @ 392.0 Hz (G4) + 784 Hz — ZERO bleed in clean_lead!
    backing = (
        0.26 * np.sin(2.0 * np.pi * 392.0 * t)
        + 0.11 * np.sin(2.0 * np.pi * 784.0 * t)
    ).astype(np.float32)

    # Second contaminated lead: actually has 35% backing bleed mixed into lead_dry (with phase offset)
    phase_shifted_backing = (
        0.26 * np.sin(2.0 * np.pi * 392.0 * t + 1.1)
        + 0.11 * np.sin(2.0 * np.pi * 784.0 * t + 2.3)
    ).astype(np.float32)
    bleed_lead = (clean_lead + 0.42 * phase_shifted_backing).astype(np.float32)

    lead_clean_p = _write_wav(tmp_path / "lead_clean.wav", clean_lead, sr)
    lead_bleed_p = _write_wav(tmp_path / "lead_bleed.wav", bleed_lead, sr)
    backing_p = _write_wav(tmp_path / "backing.wav", backing, sr)

    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [f_lead] * 150},
        "phrases": [
            {
                "id": "phr_001",
                "start": 0.0,
                "end": dur,
                "orig_lyrics": "晚风轻吹过",
                "notes": [
                    {"start": i * 0.3, "end": (i + 1) * 0.3, "midi": 60, "char": ch, "type": "lyric"}
                    for i, ch in enumerate("晚风轻吹过")
                ],
            }
        ],
    }

    # 1. Clean separated lead + loud backing -> MUST NOT flag!
    diag_clean = diagnose_cover_phrases(
        score=score,
        source_vocal_path=str(lead_clean_p),
        direct_vocal_path=str(lead_clean_p),
        backing_harmonies_path=str(backing_p),
    )
    assert len(diag_clean) == 1
    assert diag_clean[0]["flagged"] is False
    assert diag_clean[0]["issue_type"] == "clean"
    assert diag_clean[0]["suggested_action"] == "keep_direct"
    assert diag_clean[0]["metrics"]["harmony_ratio"] > 0.70  # backing WAS loud!
    assert diag_clean[0]["metrics"]["bleed_corr"] < 0.15

    # 2. Lead with actual phase-shifted backing bleed -> MUST flag harmony_bleed + resing_f0!
    diag_bleed = diagnose_cover_phrases(
        score=score,
        source_vocal_path=str(lead_bleed_p),
        direct_vocal_path=str(lead_bleed_p),
        backing_harmonies_path=str(backing_p),
    )
    assert len(diag_bleed) == 1
    assert diag_bleed[0]["flagged"] is True
    assert diag_bleed[0]["issue_type"] == "harmony_bleed"
    assert diag_bleed[0]["suggested_action"] == "resing_f0"


def test_p1_local_gpu_lock_serializes_concurrent_v2_v3_and_manual_resing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two simultaneous LocalSubprocessDispatcher.submit calls must execute strictly serially (max concurrency = 1)."""
    active_count = 0
    max_active = 0
    counter_lock = threading.Lock()
    waiting_events: list[str] = []

    class _FakeProc:
        def __init__(self, job_id: str, result_path: Path) -> None:
            self.pid = 99999
            self._job_id = job_id
            self._result_path = result_path
            self.stdout = self._iter_lines()
            self._done = False

        def _iter_lines(self):
            nonlocal active_count, max_active
            with counter_lock:
                active_count += 1
                max_active = max(max_active, active_count)
            try:
                time.sleep(0.25)
                self._result_path.write_text(
                    json.dumps({"ok": True, "job_id": self._job_id, "status": "succeeded", "output": {"ran": True}}),
                    encoding="utf-8",
                )
                yield json.dumps({"type": "progress", "stage": "done", "progress": 100.0, "message": "ok"}) + "\n"
            finally:
                with counter_lock:
                    active_count -= 1
                self._done = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def poll(self) -> int | None:
            return 0 if self._done else None

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        res_idx = cmd.index("--result") + 1
        job_idx = cmd.index("--job") + 1
        job_data = json.loads(Path(cmd[job_idx]).read_text(encoding="utf-8"))
        return _FakeProc(job_data["job_id"], Path(cmd[res_idx]))

    monkeypatch.setattr(local_runner.subprocess, "Popen", _fake_popen)

    d_v2 = LocalSubprocessDispatcher({})
    d_v3 = LocalSubprocessDispatcher({})
    results: dict[str, dict[str, Any]] = {}

    def _run_job(disp: LocalSubprocessDispatcher, jid: str) -> None:
        results[jid] = disp.submit(
            {"job_id": jid, "job_type": "echo", "payload": {}, "work_dir": str(tmp_path / jid)},
            progress_cb=lambda s, _p, _m, _l: waiting_events.append(f"{jid}:{s}"),
        )

    t1 = threading.Thread(target=_run_job, args=(d_v2, "v2_job_1"))
    t2 = threading.Thread(target=_run_job, args=(d_v3, "v3_cover_1"))
    t1.start()
    time.sleep(0.05)  # ensure t1 acquires GPU lock first
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert max_active == 1, f"Expected strict serial local execution (max_active=1), got {max_active}"
    assert results["v2_job_1"]["ok"] is True
    assert results["v3_cover_1"]["ok"] is True
    assert any(evt == "v3_cover_1:waiting_gpu" for evt in waiting_events)
    assert local_runner.get_local_execution_owner() is None


def test_p1_offline_manifest_catches_incomplete_contentvec_and_soulx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline check must require hubert/contentvec/config.json and full SoulX runtime contract."""
    monkeypatch.delenv("VCA_DISABLE_SOULX", raising=False)
    monkeypatch.delenv("VCA_SOULX_REPO", raising=False)
    monkeypatch.delenv("VCA_SOULX_MODEL_DIR", raising=False)

    cache = tmp_path / "models_cache"
    (cache / "rmvpe").mkdir(parents=True)
    (cache / "rmvpe" / "rmvpe.pt").write_bytes(b"rmvpe")

    # 1. Incomplete ContentVec: pytorch_model.bin present, config.json MISSING -> direct_rvc MUST be False!
    cv_dir = cache / "hubert" / "contentvec"
    cv_dir.mkdir(parents=True)
    (cv_dir / "pytorch_model.bin").write_bytes(b"cv-weights")
    st1 = inspect_offline_capabilities(models_cache_dir=cache, offline_mode=True)
    assert st1["tiers"]["direct_rvc"]["ready"] is False
    assert "hubert/contentvec/config.json" in st1["tiers"]["direct_rvc"]["missing_files"]

    # Add config.json -> direct_rvc becomes True!
    (cv_dir / "config.json").write_text('{"model_type": "hubert"}', encoding="utf-8")
    st2 = inspect_offline_capabilities(models_cache_dir=cache, offline_mode=True)
    assert st2["tiers"]["direct_rvc"]["ready"] is True

    # 2. Incomplete SoulX: model.pt + cli/inference.py exist, but config.yaml / phone_set.json / zh_prompt missing!
    sx_repo = cache / "SoulX-Singer"
    (sx_repo / "cli").mkdir(parents=True)
    (sx_repo / "cli" / "inference.py").write_text("# stub", encoding="utf-8")
    sx_model = cache / "soulx_singer"
    sx_model.mkdir(parents=True)
    (sx_model / "model.pt").write_bytes(b"weights")

    st3 = inspect_offline_capabilities(models_cache_dir=cache, offline_mode=True)
    assert st3["tiers"]["auto_refine"]["ready"] is False
    missing_sx = st3["tiers"]["auto_refine"]["missing_files"]
    assert any("phone_set.json" in m for m in missing_sx)
    assert any("zh_prompt.json" in m for m in missing_sx)
    assert any("config.yaml" in m for m in missing_sx)

    # Complete all required SoulX runtime files -> auto_refine becomes True!
    (sx_repo / "soulxsinger" / "utils" / "phoneme").mkdir(parents=True)
    (sx_repo / "soulxsinger" / "utils" / "phoneme" / "phone_set.json").write_text("{}", encoding="utf-8")
    (sx_repo / "example" / "audio").mkdir(parents=True)
    (sx_repo / "example" / "audio" / "zh_prompt.wav").write_bytes(b"RIFF")
    (sx_repo / "example" / "audio" / "zh_prompt.json").write_text("{}", encoding="utf-8")
    (sx_model / "config.yaml").write_text("audio:\n  sample_rate: 24000\n", encoding="utf-8")

    st4 = inspect_offline_capabilities(models_cache_dir=cache, offline_mode=True)
    assert st4["tiers"]["auto_refine"]["ready"] is True
    assert st4["tiers"]["auto_refine"]["missing_files"] == []


def test_p0_local_runner_crash_on_retry_never_reuses_old_success_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0: Reusing work_dir across retries must isolate result files and verify both job_id and exit code."""
    shared_work = tmp_path / "shared_work"
    shared_work.mkdir(parents=True, exist_ok=True)
    # Seed a legacy stale result.json in the shared work_dir
    (shared_work / "result.json").write_text(
        json.dumps({"ok": True, "job_id": "job_old", "status": "succeeded", "output": {"stale": True}}),
        encoding="utf-8",
    )

    class _MockProc:
        def __init__(self, rc: int, write_payload: dict[str, Any] | None, result_path: Path) -> None:
            self.pid = 88888
            self._rc = rc
            self._payload = write_payload
            self._result_path = result_path
            self.stdout = iter([])

        def wait(self, timeout: float | None = None) -> int:
            if self._payload is not None:
                self._result_path.write_text(json.dumps(self._payload), encoding="utf-8")
            return self._rc

        def poll(self) -> int | None:
            return self._rc

    disp = LocalSubprocessDispatcher({})

    # Case 1: New job crashes (rc=1) without writing its own result file -> MUST fail (never read stale result.json)
    monkeypatch.setattr(
        local_runner.subprocess,
        "Popen",
        lambda cmd, **_kw: _MockProc(1, None, Path(cmd[cmd.index("--result") + 1])),
    )
    res1 = disp.submit({"job_id": "job_retry_1", "job_type": "echo", "payload": {}, "work_dir": str(shared_work)})
    assert res1["ok"] is False
    assert res1["status"] == "failed"
    assert res1["exit_code"] == 1

    # Case 2: Child writes ok=True BUT exits with non-zero exit code rc=2 -> MUST fail!
    monkeypatch.setattr(
        local_runner.subprocess,
        "Popen",
        lambda cmd, **_kw: _MockProc(
            2,
            {"ok": True, "job_id": "job_retry_2", "status": "succeeded", "output": {"bad": True}},
            Path(cmd[cmd.index("--result") + 1]),
        ),
    )
    res2 = disp.submit({"job_id": "job_retry_2", "job_type": "echo", "payload": {}, "work_dir": str(shared_work)})
    assert res2["ok"] is False
    assert res2["status"] == "failed"
    assert res2["exit_code"] == 2

    # Case 3: Result file has mismatched job_id -> MUST fail!
    monkeypatch.setattr(
        local_runner.subprocess,
        "Popen",
        lambda cmd, **_kw: _MockProc(
            0,
            {"ok": True, "job_id": "job_DIFFERENT", "status": "succeeded", "output": {}},
            Path(cmd[cmd.index("--result") + 1]),
        ),
    )
    res3 = disp.submit({"job_id": "job_retry_3", "job_type": "echo", "payload": {}, "work_dir": str(shared_work)})
    assert res3["ok"] is False
    assert "job_id mismatch" in res3["error"]


def test_p1_offline_manifest_matches_separate_default_models_strictly(tmp_path: Path) -> None:
    """P1: offline_manifest.py separation fallbacks must match worker/pipelines/separate.py DEFAULT_MODELS 100%."""
    from app.services.offline_manifest import RESOURCE_MANIFEST
    from worker.pipelines.separate import DEFAULT_MODELS

    by_id = {item["id"]: item for item in RESOURCE_MANIFEST}
    assert by_id["bs_roformer_main"]["rel_path"] == f"audio_separator/{DEFAULT_MODELS['main_vocal']}"
    assert by_id["bs_roformer_main"]["alt_rel_paths"] == [f"audio_separator/{DEFAULT_MODELS['main_vocal_fallback']}"]
    assert by_id["mel_roformer_karaoke"]["rel_path"] == f"audio_separator/{DEFAULT_MODELS['karaoke']}"
    assert by_id["mel_roformer_dereverb"]["rel_path"] == f"audio_separator/{DEFAULT_MODELS['dereverb']}"
    assert by_id["mel_roformer_dereverb"]["alt_rel_paths"] == [f"audio_separator/{DEFAULT_MODELS['dereverb_fallback']}"]

    # Case 1: Only UVR-MDX-NET-Inst_HQ_3.onnx present (not supported by separate.py!) -> MUST be False!
    c1 = tmp_path / "cache_wrong_fallback"
    sep1 = c1 / "audio_separator"
    sep1.mkdir(parents=True)
    (sep1 / "UVR-MDX-NET-Inst_HQ_3.onnx").write_bytes(b"wrong-fallback")
    (sep1 / DEFAULT_MODELS["karaoke"]).write_bytes(b"karaoke")
    (sep1 / DEFAULT_MODELS["dereverb"]).write_bytes(b"dereverb")
    (sep1 / "download_checks.json").write_text(json.dumps({
        "roformer_download_list": {"BS": {DEFAULT_MODELS["main_vocal"]: "model_bs_roformer_ep_317_sdr_12.9755.yaml"}}
    }))
    for name in ("config_mel_band_roformer_kim_ft_unwa.yaml",
                 "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
                 "dereverb_mel_band_roformer_anvuew.yaml"):
        (sep1 / name).write_text("model: {}")
    st1 = inspect_offline_capabilities(models_cache_dir=c1, offline_mode=True)
    assert st1["tiers"]["full_song_separation"]["ready"] is False

    # Case 2: Actual separate.py fallback mel_band_roformer_kim_ft_unwa.ckpt present -> MUST be True!
    (sep1 / DEFAULT_MODELS["main_vocal_fallback"]).write_bytes(b"kim-ft-unwa")
    st2 = inspect_offline_capabilities(models_cache_dir=c1, offline_mode=True)
    assert st2["tiers"]["full_song_separation"]["ready"] is True


def test_p1_eval_m1_enforces_rvc_checkpoint_and_records_actual_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1: eval_m1_three_way requires valid RVC .pth by default, rejects RVC bypass, and logs backends."""
    sr = 48000
    vocal = _write_wav(tmp_path / "dry.wav", _sine(261.63, 1.0, sr), sr)
    out_dir = tmp_path / "eval_rvc_check"

    # 1. Missing --rvc-ckpt without --allow-no-rvc -> must exit 1 immediately
    rc_missing = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--lyrics", "测试", "--label", "rvc_req"]
    )
    assert rc_missing == 1

    # 2. Fake .pth exists, but svs_render reports rvc_applied=False -> must fail & exit 1
    fake_pth = tmp_path / "singer.pth"
    fake_pth.write_bytes(b"fake-rvc-weights")

    def _bypass_rvc(payload: dict[str, Any]) -> dict[str, Any]:
        _write_wav(Path(payload["output_vocal_path"]), _sine(330.0, 1.0, sr), sr)
        return {
            "svs_backends": ["soulx_singer_melody"],
            "rvc_applied": False,
            "rvc_backends": ["bypass_no_rvc"],
            "f0_backends": [],
            "feature_backends": [],
        }

    monkeypatch.setattr(eval_m1_three_way, "run_svs_render_pipeline", _bypass_rvc)
    rc_bypass = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--rvc-ckpt", str(fake_pth), "--lyrics", "测试"]
    )
    assert rc_bypass == 1
    s_bypass = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert s_bypass["ok"] is False
    assert all(not v["ok"] for v in s_bypass["variants"].values())

    # 3. Real RVC + true per-route SVS backends reported -> succeeds and records device/precision/VRAM/backends
    def _real_rvc(payload: dict[str, Any]) -> dict[str, Any]:
        actions = payload.get("phrase_actions") or {}
        act = next(iter(actions.values()), "keep_direct")
        svs_b = (
            "orig_lead_dry_hybrid"
            if act == "keep_direct"
            else ("soulx_singer_melody" if act == "resing_f0" else "soulx_singer")
        )
        _write_wav(Path(payload["output_vocal_path"]), _sine(330.0, 1.0, sr), sr)
        return {
            "svs_backends": [svs_b],
            "rvc_applied": True,
            "rvc_backends": ["rvc_v2_nsf_hifigan_cuda_fp16"],
            "rvc_device": "cuda:0",
            "rvc_precision": "fp16",
            "peak_vram_gb": 2.415,
            "f0_backends": ["rmvpe_cuda"],
            "feature_backends": ["contentvec_cuda"],
        }

    monkeypatch.setattr(eval_m1_three_way, "run_svs_render_pipeline", _real_rvc)
    rc_ok = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--rvc-ckpt", str(fake_pth), "--lyrics", "测试"]
    )
    assert rc_ok == 0
    s_ok = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert s_ok["ok"] is True
    assert s_ok["mode"] == "three_way"
    assert s_ok["variants"]["f0_melody"]["rvc_applied"] is True
    assert s_ok["variants"]["f0_melody"]["rvc_backends"] == ["rvc_v2_nsf_hifigan_cuda_fp16"]
    assert s_ok["variants"]["f0_melody"]["rvc_device"] == "cuda:0"
    assert s_ok["variants"]["f0_melody"]["rvc_precision"] == "fp16"
    assert s_ok["variants"]["f0_melody"]["peak_vram_gb"] == pytest.approx(2.415, abs=1e-3)
    report_txt = (out_dir / "listening_report.md").read_text(encoding="utf-8")
    assert "rvc_v2_nsf_hifigan_cuda_fp16" in report_txt
    assert "cuda:0 / fp16" in report_txt
    assert "2.415" in report_txt
    assert "rmvpe_cuda" in report_txt


def test_p1_eval_m1_purges_stale_blind_on_early_transcribe_fail_and_verifies_lufs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1: Early transcribe failure still purges stale blind WAVs; loudness_match_wav re-measures disk LUFS."""
    sr = 48000
    vocal = _write_wav(tmp_path / "dry.wav", _sine(261.63, 1.2, sr, amp=0.12), sr)
    out_dir = tmp_path / "eval_early_fail"
    stale_blind = _write_wav(out_dir / "blind" / "early_clip_candidate_A.wav", _sine(220.0, 0.8, sr), sr)
    stale_raw = _write_wav(out_dir / "raw" / "direct.wav", _sine(220.0, 0.8, sr), sr)
    assert stale_blind.is_file() and stale_raw.is_file()

    def _boom_transcribe(_payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("early transcription crash")

    monkeypatch.setattr(eval_m1_three_way, "run_transcribe_score_pipeline", _boom_transcribe)
    rc = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--label", "early_clip", "--allow-no-rvc"]
    )
    assert rc == 1
    assert not stale_blind.exists(), "Stale blind WAV must be purged even when transcription crashes early"
    assert not stale_raw.exists(), "Stale raw WAV must be purged even when transcription crashes early"

    # Strict disk-verified EBU R128 LUFS test on a high-crest-factor signal that engages the peak limiter
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    spiky = (0.04 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    spiky[::6000] = 0.95  # sharp peaks that will hit the ceiling when boosted toward -16 LUFS
    spiky_in = _write_wav(tmp_path / "spiky.wav", spiky, sr)
    spiky_out = tmp_path / "spiky_matched.wav"

    lm = eval_m1_three_way.loudness_match_wav(spiky_in, spiky_out, target_lufs=-16.0)
    assert lm["method"] == "pyloudnorm_ebu_r128"
    assert lm["loudness_matched"] is True
    assert lm["limiter_engaged"] is True
    assert abs(lm["actual_lufs"] - (-16.0)) <= 0.5
    assert lm["peak_dbfs"] <= -0.95

    # Silent audio must raise RuntimeError (no silent RMS fallback)
    silent_in = _write_wav(tmp_path / "silent.wav", np.zeros(sr, dtype=np.float32), sr)
    with pytest.raises(RuntimeError):
        eval_m1_three_way.loudness_match_wav(silent_in, tmp_path / "silent_out.wav", target_lufs=-16.0)


def test_p2_architecture_doc_api_routes_match_real_v3_router(tmp_path: Path) -> None:
    """P2: Every /api/v3/* path documented in docs/VCA_V3_ARCHITECTURE.md must exist in real FastAPI routes."""
    import re

    data_dir = tmp_path / "data"
    app = create_app(db_path=data_dir / "vca.sqlite3", data_dir=data_dir, v3_auto_recover=False)
    real_http_paths = set(app.openapi()["paths"].keys())
    real_ws_paths = {getattr(r, "path", "") for r in app.routes}

    doc_text = (Path(__file__).resolve().parents[1] / "docs" / "VCA_V3_ARCHITECTURE.md").read_text(encoding="utf-8")
    doc_paths = set(re.findall(r"/api/v3/[A-Za-z0-9_/{}/-]+", doc_text))
    assert len(doc_paths) >= 15
    for p in sorted(doc_paths):
        clean_p = p.split("?")[0].rstrip(".,;:")
        assert clean_p in real_http_paths, (
            f"Documented V3 route {clean_p!r} not found in real FastAPI OpenAPI paths: {sorted(real_http_paths)}"
        )
    assert "/ws/v3/covers" in real_ws_paths


def test_p1_01_svs_render_separates_rvc_backend_name_from_peak_vram_gb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-01: _synthesize_with_rvc_v2_net returns (wav, sr, peak_vram_gb); svs_render must NOT log float VRAM as backend name."""
    import torch
    from worker.pipelines.rvc_core import infer as rvc_infer
    from worker.pipelines.svs_render import run_svs_render_pipeline

    assert rvc_infer.describe_rvc_backend("cuda:0", True) == {
        "device": "cuda:0",
        "precision": "fp16",
        "backend": "rvc_v2_nsf_hifigan_cuda_fp16",
    }
    assert rvc_infer.describe_rvc_backend("cpu", True) == {
        "device": "cpu",
        "precision": "fp32",
        "backend": "rvc_v2_nsf_hifigan_cpu_fp32",
    }

    sr = 48000
    ref_wav = _write_wav(tmp_path / "lead_dry.wav", _sine(330.0, 1.0, sr), sr)
    ckpt_path = tmp_path / "singer_v2.pth"
    torch.save({"weight": {"dummy": torch.zeros(1)}, "config": [48000]}, str(ckpt_path))

    # Stub ONLY _synthesize_with_rvc_v2_net with its REAL 3-tuple return type: (ndarray, int, float peak_vram_gb)
    def _fake_synth_net(_ckpt: Any, feats_100: np.ndarray, _f0_100: np.ndarray, **_kw: Any) -> tuple[np.ndarray, int, float]:
        n_samples = max(480, int(len(feats_100) * 480))
        return _sine(330.0, n_samples / float(sr), sr), 48000, 2.345

    monkeypatch.setattr(rvc_infer, "_synthesize_with_rvc_v2_net", _fake_synth_net)
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")  # only for RMVPE/ContentVec on CPU-only devbox without real weights

    score = {
        "transpose_vocal_semitones": 0,
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 100},
        "phrases": [
            {
                "id": "phr_001",
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "晚风轻吹",
                "new_lyrics": "晚风轻吹",
                "dirty": True,
                "notes": [{"start": 0.0, "end": 1.0, "midi": 64, "char": "晚", "type": "lyric"}],
            }
        ],
    }

    out_wav = tmp_path / "out_direct.wav"
    res = run_svs_render_pipeline(
        {
            "score": score,
            "phrase_actions": {"phr_001": "keep_direct"},
            "cache_dir": str(tmp_path / "cache"),
            "output_vocal_path": str(out_wav),
            "reference_vocal_path": str(ref_wav),
            "model_id": "singer_v2",
            "rvc_checkpoint_path": str(ckpt_path),
            "require_rvc": True,
            "device": "cpu",
        }
    )

    assert res["rvc_applied"] is True
    assert res["rvc_device"] == "cpu"
    assert res["rvc_precision"] == "fp32"
    assert res["rvc_backends"] == ["rvc_v2_nsf_hifigan_cpu_fp32"]
    assert "2.345" not in res["rvc_backends"]
    assert res["peak_vram_gb"] == pytest.approx(2.345, abs=1e-3)
    assert res["candidate_manifest"]["phr_001"]["rvc_backend"] == "rvc_v2_nsf_hifigan_cpu_fp32"
    assert res["candidate_manifest"]["phr_001"]["peak_vram_gb"] == pytest.approx(2.345, abs=1e-3)


def test_p1_02_four_way_ace_validation_strict_chain_and_random_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-02: Enforce 4-way ACE validation (missing/corrupt/duration mismatch), ban fallback SVS, and randomize seed by default."""
    sr = 48000
    vocal = _write_wav(tmp_path / "dry_2s.wav", _sine(261.63, 2.0, sr), sr)
    fake_pth = tmp_path / "singer.pth"
    fake_pth.write_bytes(b"weights")

    def _valid_four_way_render(payload: dict[str, Any]) -> dict[str, Any]:
        actions = payload.get("phrase_actions") or {}
        act = next(iter(actions.values()), "keep_direct")
        svs_b = (
            "orig_lead_dry_hybrid"
            if act == "keep_direct"
            else ("soulx_singer_melody" if act == "resing_f0" else "soulx_singer")
        )
        _write_wav(Path(payload["output_vocal_path"]), _sine(330.0, 2.0, sr), sr)
        return {
            "svs_backends": [svs_b],
            "rvc_applied": True,
            "rvc_backends": ["rvc_v2_nsf_hifigan_cuda_fp16"],
            "rvc_device": "cuda:0",
            "rvc_precision": "fp16",
            "peak_vram_gb": 2.1,
            "f0_backends": ["rmvpe_cuda"],
            "feature_backends": ["contentvec_cuda"],
        }

    monkeypatch.setattr(eval_m1_three_way, "run_svs_render_pipeline", _valid_four_way_render)

    # 1. Non-existent --ace-ref MUST fail with exit code 1
    rc_missing_ace = eval_m1_three_way.main(
        [
            "--vocal",
            str(vocal),
            "--out-dir",
            str(tmp_path / "out_missing_ace"),
            "--rvc-ckpt",
            str(fake_pth),
            "--ace-ref",
            str(tmp_path / "does_not_exist.wav"),
            "--lyrics",
            "晚风",
        ]
    )
    assert rc_missing_ace == 1

    # 2. Corrupted --ace-ref MUST fail with exit code 1
    corrupt_ace = tmp_path / "corrupt_ace.wav"
    corrupt_ace.write_bytes(b"not-a-valid-wav-file")
    rc_corrupt_ace = eval_m1_three_way.main(
        [
            "--vocal",
            str(vocal),
            "--out-dir",
            str(tmp_path / "out_corrupt_ace"),
            "--rvc-ckpt",
            str(fake_pth),
            "--ace-ref",
            str(corrupt_ace),
            "--lyrics",
            "晚风",
        ]
    )
    assert rc_corrupt_ace == 1

    # 3. Duration-mismatched --ace-ref (2.0s dry vs 6.0s ACE, analogous to 25s vs 65s) MUST fail with exit code 1
    long_ace = _write_wav(tmp_path / "long_ace_6s.wav", _sine(330.0, 6.0, sr), sr)
    rc_mismatch = eval_m1_three_way.main(
        [
            "--vocal",
            str(vocal),
            "--out-dir",
            str(tmp_path / "out_mismatch_ace"),
            "--rvc-ckpt",
            str(fake_pth),
            "--ace-ref",
            str(long_ace),
            "--lyrics",
            "晚风",
        ]
    )
    assert rc_mismatch == 1

    # 4. Valid matching-duration --ace-ref succeeds in 4-way mode; default seed is random, explicit --seed is reproducible
    good_ace = _write_wav(tmp_path / "good_ace_2s.wav", _sine(349.23, 2.05, sr), sr)
    out_r1 = tmp_path / "out_4way_r1"
    out_r2 = tmp_path / "out_4way_r2"
    assert (
        eval_m1_three_way.main(
            ["--vocal", str(vocal), "--out-dir", str(out_r1), "--rvc-ckpt", str(fake_pth), "--ace-ref", str(good_ace), "--lyrics", "晚风"]
        )
        == 0
    )
    assert (
        eval_m1_three_way.main(
            ["--vocal", str(vocal), "--out-dir", str(out_r2), "--rvc-ckpt", str(fake_pth), "--ace-ref", str(good_ace), "--lyrics", "晚风"]
        )
        == 0
    )
    s_r1 = json.loads((out_r1 / "eval_summary.json").read_text(encoding="utf-8"))
    s_r2 = json.loads((out_r2 / "eval_summary.json").read_text(encoding="utf-8"))
    assert s_r1["mode"] == "four_way"
    assert len(s_r1["blind_key"]) == 4
    assert set(s_r1["expected_variants"]) == {"direct", "f0_melody", "midi_score", "ace_ref"}
    assert s_r1["seed_mode"] == "random"
    assert s_r1["blind_seed"] != s_r2["blind_seed"]

    # Explicit --seed reproduces identical blind order
    out_s1 = tmp_path / "out_seed_1"
    out_s2 = tmp_path / "out_seed_2"
    assert (
        eval_m1_three_way.main(
            ["--vocal", str(vocal), "--out-dir", str(out_s1), "--rvc-ckpt", str(fake_pth), "--ace-ref", str(good_ace), "--lyrics", "晚风", "--seed", "777"]
        )
        == 0
    )
    assert (
        eval_m1_three_way.main(
            ["--vocal", str(vocal), "--out-dir", str(out_s2), "--rvc-ckpt", str(fake_pth), "--ace-ref", str(good_ace), "--lyrics", "晚风", "--seed", "777"]
        )
        == 0
    )
    j1 = json.loads((out_s1 / "eval_summary.json").read_text(encoding="utf-8"))
    j2 = json.loads((out_s2 / "eval_summary.json").read_text(encoding="utf-8"))
    assert j1["seed_mode"] == "explicit" and j1["blind_seed"] == 777
    assert [v["variant"] for v in j1["blind_key"].values()] == [v["variant"] for v in j2["blind_key"].values()]

    # 5. Test-fallback guide vocal through real RVC MUST be rejected for B/C in formal mode!
    def _fallback_svs_through_rvc(payload: dict[str, Any]) -> dict[str, Any]:
        actions = payload.get("phrase_actions") or {}
        act = next(iter(actions.values()), "keep_direct")
        svs_b = (
            "orig_lead_dry_hybrid"
            if act == "keep_direct"
            else ("f0_guide_fallback" if act == "resing_f0" else "formant_guide_synth")
        )
        _write_wav(Path(payload["output_vocal_path"]), _sine(330.0, 2.0, sr), sr)
        return {
            "svs_backends": [svs_b],
            "rvc_applied": True,
            "rvc_backends": ["rvc_v2_nsf_hifigan_cuda_fp16"],
            "rvc_device": "cuda:0",
            "rvc_precision": "fp16",
            "peak_vram_gb": 2.1,
            "f0_backends": ["rmvpe_cuda"],
            "feature_backends": ["contentvec_cuda"],
        }

    monkeypatch.setattr(eval_m1_three_way, "run_svs_render_pipeline", _fallback_svs_through_rvc)
    out_fb = tmp_path / "out_reject_fallback"
    rc_fb = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_fb), "--rvc-ckpt", str(fake_pth), "--lyrics", "晚风"]
    )
    assert rc_fb == 1
    s_fb = json.loads((out_fb / "eval_summary.json").read_text(encoding="utf-8"))
    assert s_fb["ok"] is False
    assert s_fb["succeeded_variants"] == ["direct"]
    assert set(s_fb["failed_variants"]) == {"f0_melody", "midi_score"}
    assert "禁止测试降级冒充" in s_fb["variants"]["f0_melody"]["error"]
    assert "禁止测试降级冒充" in s_fb["variants"]["midi_score"]["error"]


def test_p1_02_svs_render_require_real_svs_blocks_fallback_even_with_env_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-02: require_real_svs=True forbids SoulX synthetic fallback even if VCA_ALLOW_TEST_FALLBACK=1 is set."""
    from worker.pipelines.svs_render import run_svs_render_pipeline

    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "1")
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    sr = 48000
    ref_wav = _write_wav(tmp_path / "lead.wav", _sine(330.0, 1.0, sr), sr)
    score = {
        "transpose_vocal_semitones": 0,
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 100},
        "phrases": [
            {
                "id": "phr_001",
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "晚风",
                "new_lyrics": "晚风",
                "dirty": True,
                "notes": [{"start": 0.0, "end": 1.0, "midi": 64, "char": "晚", "type": "lyric"}],
            }
        ],
    }
    with pytest.raises(FileNotFoundError, match="SoulX-Singer"):
        run_svs_render_pipeline(
            {
                "score": score,
                "phrase_actions": {"phr_001": "resing_f0"},
                "cache_dir": str(tmp_path / "cache"),
                "output_vocal_path": str(tmp_path / "out.wav"),
                "reference_vocal_path": str(ref_wav),
                "require_real_svs": True,
            }
        )


def test_p2_01_loudness_match_enforces_peak_ceiling_when_input_already_at_target_lufs(tmp_path: Path) -> None:
    """P2-01: Even when input is ALREADY at -16.0 LUFS with -0.09 dBFS peaks, limiter MUST run and output MUST satisfy both LUFS and peak <= -1.0 dBFS."""
    import pyloudnorm as pyln

    sr = 48000
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    base = (0.20 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

    # First calibrate base to exactly -16.0 LUFS, then inject sharp -0.09 dBFS transients that barely move integrated LUFS
    meter = pyln.Meter(sr)
    cur_lufs = float(meter.integrated_loudness(base.astype(np.float64)))
    sig = (base * float(10.0 ** ((-16.0 - cur_lufs) / 20.0))).astype(np.float32)
    sig[sr // 4] = 0.9897  # -0.09 dBFS transient spike!
    sig[sr] = -0.9897
    # Fine-check input integrated LUFS is already within ±0.05 dB of -16.0 LUFS
    in_lufs = float(meter.integrated_loudness(sig.astype(np.float64)))
    assert abs(in_lufs - (-16.0)) <= 0.06
    in_peak_dbfs = float(20.0 * np.log10(np.max(np.abs(sig))))
    assert in_peak_dbfs > -0.2  # ~ -0.09 dBFS, well above -1.0 dBFS ceiling!

    in_path = _write_wav(tmp_path / "already_16lufs_hot_peak.wav", sig, sr)
    out_path = tmp_path / "calibrated_out.wav"

    lm = eval_m1_three_way.loudness_match_wav(in_path, out_path, target_lufs=-16.0, peak_ceiling_dbfs=-1.0)
    assert lm["limiter_engaged"] is True
    assert lm["lufs_ok"] is True
    assert lm["peak_ok"] is True
    assert lm["loudness_matched"] is True
    assert abs(lm["actual_lufs"] - (-16.0)) <= 0.5
    assert lm["peak_dbfs"] <= -1.0

    # Independent disk verification of PCM_16 output
    written, w_sr = sf.read(str(out_path), dtype="float32")
    disk_peak_dbfs = float(20.0 * np.log10(np.max(np.abs(written)) + 1e-12))
    disk_lufs = float(pyln.Meter(w_sr).integrated_loudness(written.astype(np.float64)))
    assert disk_peak_dbfs <= -1.0
    assert abs(disk_lufs - (-16.0)) <= 0.5

    # Impossible constraint (ceiling -20 dBFS cannot achieve -16 LUFS) MUST delete output and raise RuntimeError
    impossible_out = tmp_path / "impossible_out.wav"
    with pytest.raises(RuntimeError):
        eval_m1_three_way.loudness_match_wav(in_path, impossible_out, target_lufs=-16.0, peak_ceiling_dbfs=-20.0)
    assert not impossible_out.exists()
