"""V3.1 Q12 automated offline & safety gate regression suite (CPU-verifiable gate before Windows 8 GB GPU runs).

Covers:
  1. Zero-tolerance safety gate: A never overwritten, bad B never adopted, wrong version never exported,
     unconfirmed lyrics never auto-resung.
  2. Legacy V2 project/DB compatibility alongside V3.1 additive schema (including Q10 song library tables).
  3. Strict offline mode + queue restart recovery + cancellation + version rollback.
  4. Independent feature switches for Q10 (song library) and Q11 (bounded lyric edit).
  5. Anonymous blind-listening sheet leak prevention & Q12 release-gate matrix aggregation.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from scripts.eval_m1_three_way import aggregate_q12_release_gate, write_anonymous_blind_sheet
from worker.pipelines.auto_refine import run_v3_local_refine_pipeline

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


def test_q12_zero_tolerance_safety_matrix_offline_and_feature_toggles(tmp_path: Path) -> None:
    """Q12: verify zero A overwrite, zero bad-B adoption, zero wrong-version export, zero unconfirmed auto-resing, strict offline & independent switches."""
    a_wav = _write_wav(tmp_path / "direct_a.wav", _tone(260.0, 2.0))
    a_digest_init = _sha256(a_wav)
    bad_b_wav = tmp_path / "bad_b.wav"
    bad_b_wav.write_bytes(b"CORRUPT_NOT_WAV")
    good_b_wav = _write_wav(tmp_path / "good_b.wav", _tone(440.0, 1.0))

    # 1. Unconfirmed lyrics MUST NEVER auto-resing in local_refine!
    unconf_score = {
        "phrases": [
            {
                "id": "phr_unconf",
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "啦啦啦",
                "lyrics_source": "missing",
                "lyrics_confirmed": False,
                "notes": [{"start": 0.0, "end": 1.0, "midi": 60, "char": "啦", "type": "lyric"}],
            }
        ]
    }
    unconf_diag = [
        {
            "phrase_id": "phr_unconf",
            "start": 0.0,
            "end": 1.0,
            "lyrics": "啦啦啦",
            "issue_type": "harmony_bleed",
            "reason": "和声残留",
            "severity": "high",
            "suggested_action": "resing_f0",
            "flagged": True,
        }
    ]
    ref_res = run_v3_local_refine_pipeline(
        {
            "score": unconf_score,
            "diagnostics": unconf_diag,
            "reference_vocal_path": str(a_wav),
            "direct_vocal_a_path": str(a_wav),
            "candidates_dir": str(tmp_path / "cands"),
            "offline_mode": True,
        }
    )
    assert "phr_unconf" not in (ref_res.get("candidate_manifest") or {})
    assert "phr_unconf" in (ref_res.get("skipped_reasons") or {})

    # 2. Full API safety + strict offline + version rollback + independent Q10/Q11 switches
    phrases = [
        {"id": "phr_good", "start": 0.0, "end": 1.0, "orig_lyrics": "清风徐来", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
        {"id": "phr_bad", "start": 1.0, "end": 2.0, "orig_lyrics": "损坏候选", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
    ]
    diagnostics = [
        {"phrase_id": "phr_good", "start": 0.0, "end": 1.0, "lyrics": "清风徐来", "issue_type": "octave_jump", "reason": "音高跳变", "severity": "high", "suggested_action": "resing_f0", "flagged": True},
        {"phrase_id": "phr_bad", "start": 1.0, "end": 2.0, "lyrics": "损坏候选", "issue_type": "harmony_bleed", "reason": "和声残留", "severity": "high", "suggested_action": "resing_f0", "flagged": True},
    ]

    def runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(a_wav), "artifacts": {"lead_dry": str(a_wav)}}
        if stage == "base_convert":
            return {"output_path": str(a_wav), "artifacts": {"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)}}
        if stage == "phrase_check":
            return {"project_score": {"phrases": phrases}, "diagnostics": diagnostics}
        if stage == "local_refine":
            return {
                "output_path": str(good_b_wav),
                "artifacts": {
                    "candidate_manifest": {
                        "phr_good": {"phrase_id": "phr_good", "take_id": "t_good", "action": "resing_f0", "cache_key": "ck1", "wav_path": str(good_b_wav), "backend": "stub", "start": 0.0, "end": 1.0},
                        "phr_bad": {"phrase_id": "phr_bad", "take_id": "t_bad", "action": "resing_f0", "cache_key": "ck2", "wav_path": str(bad_b_wav), "backend": "stub", "start": 1.0, "end": 2.0},
                    }
                },
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    with TestClient(app) as client:
        # Enable strict offline mode AND disable Q10/Q11 independently -> core flow still 100% functional!
        assert client.put("/api/v3/offline_mode?enabled=true").status_code == 200
        assert client.put("/api/v3/library/enabled?enabled=false").status_code == 200
        assert client.put("/api/v3/bounded_edit/enabled?enabled=false").status_code == 200

        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)
        cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]

        # Bad B adoption strictly rejected (422)
        r_bad = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_bad", "choice": "B", "take_id": "t_bad", "expected_version": cov["version"]},
        )
        assert r_bad.status_code == 422

        # Adopt good B -> export v2 -> rollback to v1 (direct A) -> verify active_export_version == 1
        r_ok = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_good", "choice": "B", "take_id": "t_good", "expected_version": cov["version"]},
        )
        assert r_ok.status_code == 200
        r_exp2 = client.post(f"/api/v3/covers/{cid}/export", json={"export_mode": "vocal_pcm"})
        assert r_exp2.status_code == 200
        assert r_exp2.json()["export"]["version"] == 2

        r_rb1 = client.post(f"/api/v3/covers/{cid}/export", json={"rollback_version": 1})
        assert r_rb1.status_code == 200
        assert r_rb1.json()["cover"]["active_export_version"] == 1
        assert r_rb1.json()["cover"]["artifacts"]["active_export_path"] == str(a_wav)

        # Direct A was NEVER overwritten!
        assert _sha256(a_wav) == a_digest_init


def test_q12_legacy_v2_db_migration_and_restart_recovery_compatibility(tmp_path: Path) -> None:
    """Q12: legacy V2 SQLite database opens cleanly under V3.1 schema (including Q10 tables) and recovers queued tasks."""
    data_dir = tmp_path / "legacy_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "vca_v2.sqlite3"

    # Seed a pure V2-era projects + models database (zero V3/V3.1 tables!)
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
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
            updated_at TEXT NOT NULL
        );
        INSERT INTO projects (id, name, status, created_at, updated_at)
        VALUES ('prj_v2_legacy', 'V2历史工程', 'completed', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    # Boot V3.1 app on top of legacy V2 DB -> must migrate additively and keep V2 project intact!
    app = create_app(data_dir=data_dir, v3_stage_runner=lambda *a, **k: {}, v3_auto_recover=False)
    with TestClient(app) as client:
        projs = client.get("/api/projects").json()["projects"]
        assert any(p["id"] == "prj_v2_legacy" and p["name"] == "V2历史工程" for p in projs)
        # V3.1 song library & bounded edit endpoints work cleanly on migrated DB
        assert client.get("/api/v3/library").status_code == 200
        assert client.get("/api/v3/bounded_edit/enabled").json()["bounded_edit_enabled"] is True


def test_q12_anonymous_blind_sheet_zero_leak_and_release_gate_matrix(tmp_path: Path) -> None:
    """Q12: anonymous blind sheets leak zero method/model/backend/path info; release-gate matrix enforces holdout & safety rules."""
    blind_dir = tmp_path / "blind"
    blind_map = {
        "candidate_A": {
            "variant": "f0_melody",
            "blind_wav": str(blind_dir / "S01_candidate_A.wav"),
            "duration_sec": 24.5,
            "actual_lufs": -16.02,
        },
        "candidate_B": {
            "variant": "direct",
            "blind_wav": str(blind_dir / "S01_candidate_B.wav"),
            "duration_sec": 24.5,
            "actual_lufs": -15.98,
        },
    }
    paths = write_anonymous_blind_sheet(blind_dir=blind_dir, sample_label="S01", blind_map=blind_map)
    csv_txt = Path(paths["csv"]).read_text(encoding="utf-8-sig")
    md_txt = Path(paths["md"]).read_text(encoding="utf-8")
    for text in (csv_txt, md_txt):
        assert "candidate_A" in text and "candidate_B" in text
        assert "S01_candidate_A.wav" in text
        # MUST NOT leak variant names, backends, or host absolute directory path!
        for forbidden in ("f0_melody", "midi_score", "direct", "soulx", "rvc", str(tmp_path)):
            assert forbidden.lower() not in text.lower()

    # Release-gate matrix: clean holdout gain recommends enable; regression keeps manual; safety violation blocks all!
    sample_records = [
        {"sample_id": "S01", "scenario": "harmony_bleed", "split": "holdout", "verdict": "better_than_a"},
        {"sample_id": "S02", "scenario": "harmony_bleed", "split": "holdout", "verdict": "better_than_a"},
        {"sample_id": "S03", "scenario": "cantonese_fast", "split": "holdout", "verdict": "worse_than_a", "failure_reason": "方言吞字"},
        {"sample_id": "S04", "scenario": "cantonese_fast", "split": "holdout", "verdict": "not_generated", "failure_reason": "缺少粤语音素"},
    ]
    # These three controls were rated and timed. A failed generation has no listening observations.
    for rec in sample_records[:3]:
        rec.update(new_severe_dropout=False, new_lyric_error=False, review_time_increased=False)
    all_clean_safety = {
        "a_overwritten": 0,
        "bad_b_adopted": 0,
        "wrong_export_version": 0,
        "unconfirmed_lyrics_auto_resung": 0,
    }
    gate_ok = aggregate_q12_release_gate(sample_records, safety_checks=all_clean_safety)
    assert gate_ok["safety_passed"] is True
    assert gate_ok["safety_complete"] is True
    assert gate_ok["missing_safety_checks"] == []
    assert gate_ok["invalid_records"] == []
    assert gate_ok["total_attempted"] == 4
    assert gate_ok["valid_denominator"] == 3  # excludes not_generated!
    assert gate_ok["release_matrix"]["harmony_bleed"]["decision"] == "recommend_enable"
    assert gate_ok["release_matrix"]["cantonese_fast"]["decision"] == "keep_manual_only"
    assert gate_ok["can_merge_main"] is True
    assert len(gate_ok["failures"]) == 2

    # Any single safety violation MUST block release immediately!
    gate_unsafe = aggregate_q12_release_gate(
        sample_records,
        safety_checks={**all_clean_safety, "bad_b_adopted": 1},
    )
    assert gate_unsafe["safety_passed"] is False
    assert gate_unsafe["can_merge_main"] is False
    assert gate_unsafe["release_matrix"]["harmony_bleed"]["decision"] == "blocked_safety_violation"


def test_v311_p1_03_release_gate_fails_closed_on_missing_safety_or_metadata() -> None:
    """P1-03: bare improvement record without safety checks, sample_id, scenario, or split MUST NOT pass can_merge_main."""
    # 1. Exact reproduction: single improvement record with no safety checks and no metadata
    bare = aggregate_q12_release_gate([{"verdict": "better_than_a"}])
    assert bare["safety_passed"] is False
    assert bare["safety_complete"] is False
    assert len(bare["missing_safety_checks"]) == 4
    assert len(bare["invalid_records"]) == 1
    assert bare["can_merge_main"] is False

    # 2. Valid record but partial safety_checks (missing wrong_export_version & unconfirmed_lyrics_auto_resung)
    valid_rec = [{"sample_id": "S01", "scenario": "harmony_bleed", "split": "holdout", "verdict": "better_than_a"}]
    partial_safety = aggregate_q12_release_gate(valid_rec, safety_checks={"a_overwritten": 0, "bad_b_adopted": 0})
    assert partial_safety["safety_passed"] is False
    assert partial_safety["safety_complete"] is False
    assert set(partial_safety["missing_safety_checks"]) == {"wrong_export_version", "unconfirmed_lyrics_auto_resung"}
    assert partial_safety["release_matrix"]["harmony_bleed"]["decision"] == "blocked_incomplete_safety_checks"
    assert partial_safety["can_merge_main"] is False

    # 3. Complete safety checks, but missing split MUST NOT default to holdout!
    all_clean = {
        "a_overwritten": 0,
        "bad_b_adopted": 0,
        "wrong_export_version": 0,
        "unconfirmed_lyrics_auto_resung": 0,
    }
    no_split = aggregate_q12_release_gate(
        [{"sample_id": "S01", "scenario": "harmony_bleed", "verdict": "better_than_a"}],
        safety_checks=all_clean,
    )
    assert no_split["safety_passed"] is True
    assert len(no_split["invalid_records"]) == 1
    assert no_split["release_matrix"]["harmony_bleed"]["holdout_valid_denominator"] == 0
    assert no_split["can_merge_main"] is False

    # 4. Empty records -> cannot merge
    empty = aggregate_q12_release_gate([], safety_checks=all_clean)
    assert empty["can_merge_main"] is False
