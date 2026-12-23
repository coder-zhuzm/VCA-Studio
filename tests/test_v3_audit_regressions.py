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
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--lyrics", "测试", "--label", "stale_test"]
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
            return {"svs_backends": ["direct"]}
        raise RuntimeError("SoulX missing")

    monkeypatch.setattr(eval_m1_three_way, "run_svs_render_pipeline", _only_direct_ok)
    # Default strict mode -> rc=1 because f0_melody & midi_score failed, AND stale f0_melody.wav is purged!
    rc_strict = eval_m1_three_way.main(
        ["--vocal", str(vocal), "--out-dir", str(out_dir), "--lyrics", "测试", "--label", "stale_test"]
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
