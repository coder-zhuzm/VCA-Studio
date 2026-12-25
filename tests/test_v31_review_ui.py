"""V3.1 Q09 regression tests: phrase review bucket classification (needs_lyrics / pending_listen / kept_a / adopted),
rejection reason surfacing, monitoring-only A/B loudness matching, unplayable B adoption guard, two-window 409 concurrency,
ready_a early audition, and UI-to-export consistency across page refresh.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app

SR = 16000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _tone(freq: float, dur: float, sr: int = SR, amp: float = 0.20) -> np.ndarray:
    t = np.linspace(0.0, dur, int(round(sr * dur)), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_q09_phrase_buckets_rejection_reason_and_monitor_only_loudness_match(tmp_path: Path) -> None:
    """Q09: classify phrases into needs_lyrics / pending_listen / kept_a / adopted, expose rejection reason, and compute monitor-only gain without modifying audio."""
    # Direct A: 5 seconds, amp 0.20
    a_wav = _write_wav(tmp_path / "direct_a.wav", _tone(260.0, 5.0, amp=0.20))
    # Candidate B for phr_ready_b: 1.0s, amp 0.40 (+6 dB louder -> monitor_gain_b ~ 0.5)
    b_ready_wav = _write_wav(tmp_path / "b_ready.wav", _tone(330.0, 1.0, amp=0.40))
    # Candidate B for phr_adopted: 1.0s, amp 0.20
    b_adopted_wav = _write_wav(tmp_path / "b_adopted.wav", _tone(392.0, 1.0, amp=0.20))

    a_hash_before = _sha256(a_wav)
    b_hash_before = _sha256(b_ready_wav)

    phrases = [
        {"id": "phr_clean", "start": 0.0, "end": 1.0, "orig_lyrics": "干净正常句", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
        {"id": "phr_missing_lyr", "start": 1.0, "end": 2.0, "orig_lyrics": "", "lyrics_source": "missing", "lyrics_confirmed": False, "notes": []},
        {"id": "phr_ready_b", "start": 2.0, "end": 3.0, "orig_lyrics": "待试听候选", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
        {"id": "phr_rejected", "start": 3.0, "end": 4.0, "orig_lyrics": "被门槛拒收", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
        {"id": "phr_adopted", "start": 4.0, "end": 5.0, "orig_lyrics": "已采用精修", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
    ]
    diagnostics = [
        {"phrase_id": "phr_clean", "start": 0.0, "end": 1.0, "lyrics": "干净正常句", "issue_type": "clean", "reason": "稳定", "severity": "low", "suggested_action": "keep_direct", "flagged": False},
        {"phrase_id": "phr_missing_lyr", "start": 1.0, "end": 2.0, "lyrics": "", "issue_type": "harmony_bleed", "reason": "和声残留", "severity": "high", "suggested_action": "resing_f0", "flagged": True},
        {"phrase_id": "phr_ready_b", "start": 2.0, "end": 3.0, "lyrics": "待试听候选", "issue_type": "octave_jump", "reason": "音高跳变", "severity": "high", "suggested_action": "resing_f0", "flagged": True},
        {"phrase_id": "phr_rejected", "start": 3.0, "end": 4.0, "lyrics": "被门槛拒收", "issue_type": "rvc_mumble", "reason": "换声吞字", "severity": "medium", "suggested_action": "rvc_retry", "flagged": True},
        {"phrase_id": "phr_adopted", "start": 4.0, "end": 5.0, "lyrics": "已采用精修", "issue_type": "harmony_bleed", "reason": "和声残留", "severity": "high", "suggested_action": "resing_f0", "flagged": True},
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
                "output_path": str(b_ready_wav),
                "artifacts": {
                    "candidate_manifest": {
                        "phr_ready_b": {
                            "phrase_id": "phr_ready_b",
                            "take_id": "take_ready",
                            "action": "resing_f0",
                            "cache_key": "ck_ready",
                            "wav_path": str(b_ready_wav),
                            "backend": "stub",
                            "start": 2.0,
                            "end": 3.0,
                        },
                        "phr_adopted": {
                            "phrase_id": "phr_adopted",
                            "take_id": "take_adopted",
                            "action": "resing_f0",
                            "cache_key": "ck_adopted",
                            "wav_path": str(b_adopted_wav),
                            "backend": "stub",
                            "start": 4.0,
                            "end": 5.0,
                        },
                    },
                    "refine_skipped_reasons": {
                        "phr_missing_lyr": "缺少可信歌词，请补词后再生成候选 B。",
                    },
                    "auto_attempt_history": [
                        {
                            "phrase_id": "phr_rejected",
                            "method": "rvc_retry",
                            "accepted": False,
                            "rejection_reason": "候选音频质量门禁未通过（齿音增益异常），已自动保留直出 A。",
                        }
                    ],
                },
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

        # Adopt phr_adopted as B
        cov0 = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        r_adopt = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_adopted", "choice": "B", "take_id": "take_adopted", "expected_version": cov0["version"]},
        )
        assert r_adopt.status_code == 200

        cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        buckets = cov["review_buckets"]
        counts = cov["review_bucket_counts"]
        meta = cov["phrase_review_meta"]

        assert buckets["needs_lyrics"] == ["phr_missing_lyr"]
        assert set(buckets["pending_listen"]) == {"phr_ready_b", "phr_rejected"}
        assert buckets["kept_a"] == ["phr_clean"]
        assert buckets["adopted"] == ["phr_adopted"]
        assert counts == {"needs_lyrics": 1, "pending_listen": 2, "kept_a": 1, "adopted": 1}
        # Only phrases needing user judgment (needs_lyrics + pending_listen) count as pending!
        assert cov["pending_review_count"] == 3

        # Rejection reason surfaced from both refine_skipped_reasons and auto_attempt_history
        assert "缺少可信歌词" in meta["phr_missing_lyr"]["rejection_reason"]
        assert "质量门禁未通过" in meta["phr_rejected"]["rejection_reason"]
        assert meta["phr_ready_b"]["candidate_playable"] is True

        # Monitoring-only loudness matching gain (~0.5 for +6 dB louder B) WITHOUT altering WAV files!
        gain_b = meta["phr_ready_b"]["monitor_gain_b"]
        assert 0.45 <= gain_b <= 0.56
        assert _sha256(a_wav) == a_hash_before
        assert _sha256(b_ready_wav) == b_hash_before


def test_q09_unplayable_b_rejected_two_window_409_and_refresh_matches_export(tmp_path: Path) -> None:
    """Q09: broken/missing B cannot be adopted (404/422); two-window stale version gets 409; refresh matches active export."""
    a_wav = _write_wav(tmp_path / "direct_a.wav", _tone(220.0, 2.0, amp=0.20))
    b_good_wav = _write_wav(tmp_path / "b_good.wav", _tone(440.0, 1.0, amp=0.20))
    b_broken_wav = tmp_path / "b_broken.wav"
    b_broken_wav.write_bytes(b"NOT_A_VALID_WAV_HEADER")

    phrases = [
        {"id": "phr_good", "start": 0.0, "end": 1.0, "orig_lyrics": "正常候选", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
        {"id": "phr_broken", "start": 1.0, "end": 2.0, "orig_lyrics": "损坏候选", "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []},
    ]
    diagnostics = [
        {"phrase_id": "phr_good", "start": 0.0, "end": 1.0, "lyrics": "正常候选", "issue_type": "octave_jump", "reason": "音高跳变", "severity": "high", "suggested_action": "resing_f0", "flagged": True},
        {"phrase_id": "phr_broken", "start": 1.0, "end": 2.0, "lyrics": "损坏候选", "issue_type": "harmony_bleed", "reason": "和声残留", "severity": "high", "suggested_action": "resing_f0", "flagged": True},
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
                "output_path": str(b_good_wav),
                "artifacts": {
                    "candidate_manifest": {
                        "phr_good": {
                            "phrase_id": "phr_good",
                            "take_id": "take_good",
                            "action": "resing_f0",
                            "cache_key": "ck_good",
                            "wav_path": str(b_good_wav),
                            "backend": "stub",
                            "start": 0.0,
                            "end": 1.0,
                        },
                        "phr_broken": {
                            "phrase_id": "phr_broken",
                            "take_id": "take_broken",
                            "action": "resing_f0",
                            "cache_key": "ck_broken",
                            "wav_path": str(b_broken_wav),
                            "backend": "stub",
                            "start": 1.0,
                            "end": 2.0,
                        },
                    }
                },
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

        cov_w1 = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        cov_w2 = client.get(f"/api/v3/covers/{cid}").json()["cover"]

        # Unplayable/corrupt B MUST be rejected with 422 and never adopted!
        r_bad = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_broken", "choice": "B", "take_id": "take_broken", "expected_version": cov_w1["version"]},
        )
        assert r_bad.status_code == 422
        assert cov_w1["phrase_review_meta"]["phr_broken"]["candidate_playable"] is False

        # Window 1 adopts phr_good -> succeeds and bumps version
        r_ok = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_good", "choice": "B", "take_id": "take_good", "expected_version": cov_w1["version"]},
        )
        assert r_ok.status_code == 200

        # Window 2 sends stale version -> MUST fail with 409 Conflict!
        r_conflict = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_good", "choice": "A", "expected_version": cov_w2["version"]},
        )
        assert r_conflict.status_code == 409

        # Export & simulate browser refresh -> active export version matches UI state & disk WAV
        r_exp = client.post(f"/api/v3/covers/{cid}/export", json={})
        assert r_exp.status_code == 200
        exp_ver = r_exp.json()["export"]["version"]

        refreshed = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        assert refreshed["active_export_version"] == exp_ver
        assert refreshed["review_buckets"]["adopted"] == ["phr_good"]
        assert refreshed["decisions"]["phrases"]["phr_good"]["take_id"] == "take_good"
        assert Path(refreshed["artifacts"]["active_export_path"]).is_file()


def test_q09_ready_a_audition_available_before_refine_finishes(tmp_path: Path) -> None:
    """Q09: Queue/Review lets user play direct A immediately as soon as status is ready_a."""
    a_wav = _write_wav(tmp_path / "direct_a.wav", _tone(260.0, 1.5, amp=0.22))
    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=lambda *a, **k: {}, v3_auto_recover=False)
    repo = app.state.repo
    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": False}).json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)
        repo.update_v3_cover(
            cid,
            status="ready_a",
            current_stage="phrase_check",
            artifacts={"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)},
        )
        res = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        assert res["status"] == "ready_a"
        assert res["playable_a"] is True

        audio_res = client.get(f"/api/v3/covers/{cid}/audio/direct_a", headers={"Range": "bytes=0-1023"})
        assert audio_res.status_code == 206
