"""M3-01 & M3-02 regression tests: explainable phrase diagnostics, false-positive guards, local refine, and exact splicing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from app.services.v3_audio_splice import splice_candidates_onto_direct_a
from worker.pipelines.auto_refine import run_v3_local_refine_pipeline
from worker.pipelines.phrase_diagnostics import diagnose_cover_phrases


def _write_wav(path: Path, wav: np.ndarray, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _sine(freq: float, dur: float, sr: int = 48000, amp: float = 0.3) -> np.ndarray:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_m3_01_clean_harmony_octave_rvc_mumble_and_fp_guards(tmp_path: Path) -> None:
    """Verify clean phrases pass untouched, real issues flag with reasons, vibrato/rap/soft-onset guarded, no similarity score."""
    sr = 48000
    # Build 6-second vocal with 4 distinct 1.2s phrases:
    # phr_1 [0.0, 1.2]: clean stable singing + gentle natural vibrato
    # phr_2 [1.5, 2.7]: heavy backing harmony bleed
    # phr_3 [3.0, 4.2]: octave jump in F0
    # phr_4 [4.5, 5.7]: source clear (with crisp high-freq consonant energy) vs direct A degraded/muffled
    total_n = sr * 6
    src = np.zeros(total_n, dtype=np.float32)
    direct = np.zeros(total_n, dtype=np.float32)
    harm = np.zeros(total_n, dtype=np.float32)

    p_len = int(sr * 1.2)
    t_p = np.linspace(0.0, 1.2, p_len, endpoint=False, dtype=np.float32)

    # phr_1: clean singing (same in src & direct)
    clean_seg = 0.28 * np.sin(2.0 * np.pi * 330.0 * t_p) + 0.08 * np.sin(2.0 * np.pi * 3200.0 * t_p)
    src[0:p_len] = clean_seg
    direct[0:p_len] = clean_seg

    # phr_2: strong actual harmony bleed leaked into lead_dry (35% backing mixed into lead)
    s2 = int(sr * 1.5)
    backing_p2 = 0.26 * np.sin(2.0 * np.pi * 415.0 * t_p)
    src[s2 : s2 + p_len] = clean_seg + 0.40 * backing_p2
    direct[s2 : s2 + p_len] = clean_seg + 0.40 * backing_p2
    harm[s2 : s2 + p_len] = backing_p2

    # phr_3: clean waveform, but F0 has repeated octave jumps
    s3 = int(sr * 3.0)
    src[s3 : s3 + p_len] = clean_seg
    direct[s3 : s3 + p_len] = clean_seg

    # phr_4: source crisp with high-frequency consonant energy, direct A swallowed/attenuated
    s4 = int(sr * 4.5)
    src[s4 : s4 + p_len] = 0.25 * np.sin(2.0 * np.pi * 300.0 * t_p) + 0.18 * np.sin(2.0 * np.pi * 4200.0 * t_p)
    direct[s4 : s4 + p_len] = 0.25 * np.sin(2.0 * np.pi * 300.0 * t_p)  # high-freq consonants completely lost!

    src_p = _write_wav(tmp_path / "lead_dry.wav", src, sr)
    dir_p = _write_wav(tmp_path / "direct_a.wav", direct, sr)
    harm_p = _write_wav(tmp_path / "backing_harmonies.wav", harm, sr)

    # Build 600 frames @ 10ms F0
    f0 = np.full(600, 330.0, dtype=np.float32)
    # phr_1 [0..120]: natural 5.5 Hz vibrato (±0.6 semitones) -> MUST NOT trigger octave_jump!
    t_f0 = np.arange(120, dtype=np.float32) * 0.01
    f0[0:120] = 330.0 * (2.0 ** (0.6 * np.sin(2.0 * np.pi * 5.5 * t_f0) / 12.0))
    # phr_3 [300..420]: sharp octave jumps (330 -> 660 -> 330 -> 660)
    f0[320:330] = 660.0
    f0[350:360] = 660.0

    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": f0.tolist()},
        "phrases": [
            {
                "id": "phr_1",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "晚风轻吹",
                "notes": [{"start": 0.0 + i * 0.3, "end": 0.3 + i * 0.3, "midi": 64, "char": ch, "type": "lyric"} for i, ch in enumerate("晚风轻吹")],
            },
            {
                "id": "phr_2",
                "start": 1.5,
                "end": 2.7,
                "orig_lyrics": "和声叠加",
                "notes": [{"start": 1.5 + i * 0.3, "end": 1.8 + i * 0.3, "midi": 65, "char": ch, "type": "lyric"} for i, ch in enumerate("和声叠加")],
            },
            {
                "id": "phr_3",
                "start": 3.0,
                "end": 4.2,
                "orig_lyrics": "音高断裂",
                "notes": [{"start": 3.0 + i * 0.3, "end": 3.3 + i * 0.3, "midi": 67, "char": ch, "type": "lyric"} for i, ch in enumerate("音高断裂")],
            },
            {
                "id": "phr_4",
                "start": 4.5,
                "end": 5.7,
                "orig_lyrics": "换声吞字",
                "notes": [{"start": 4.5 + i * 0.3, "end": 4.8 + i * 0.3, "midi": 62, "char": ch, "type": "lyric"} for i, ch in enumerate("换声吞字")],
            },
        ],
    }

    diags = diagnose_cover_phrases(
        score=score,
        source_vocal_path=str(src_p),
        direct_vocal_path=str(dir_p),
        backing_harmonies_path=str(harm_p),
    )
    by_id = {d["phrase_id"]: d for d in diags}

    # 1. Clean vibrato phrase MUST NOT be flagged, and vibrato is recorded in false_positive_risks
    assert by_id["phr_1"]["flagged"] is False
    assert by_id["phr_1"]["suggested_action"] == "keep_direct"
    assert "vibrato" in by_id["phr_1"]["false_positive_risks"]

    # 2. Harmony bleed detected
    assert by_id["phr_2"]["flagged"] is True
    assert by_id["phr_2"]["issue_type"] == "harmony_bleed"
    assert by_id["phr_2"]["suggested_action"] in ("resing_f0", "resing_midi")

    # 3. Octave jump detected -> MIDI resing suggested
    assert by_id["phr_3"]["flagged"] is True
    assert by_id["phr_3"]["issue_type"] == "octave_jump"
    assert by_id["phr_3"]["suggested_action"] == "resing_midi"

    # 4. Post-RVC swallowing detected -> rvc_retry suggested (NOT blind resing!)
    assert by_id["phr_4"]["flagged"] is True
    assert by_id["phr_4"]["issue_type"] == "rvc_mumble"
    assert by_id["phr_4"]["suggested_action"] == "rvc_retry"

    # 5. No similarity score emitted when no singer reference sample is provided
    for d in diags:
        assert "similarity" not in d
        assert "similarity_score" not in d.get("metrics", {})


def test_m3_02_local_refine_only_flagged_and_exact_splice_preserves_outside_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only flagged phrases generate candidates; splicing leaves samples outside [start, end] bit-identical to A."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    sr = 48000
    ref_wav = _write_wav(tmp_path / "lead_dry.wav", _sine(330.0, 3.0, sr), sr)
    direct_a = _write_wav(tmp_path / "direct_a.wav", _sine(261.63, 3.0, sr), sr)
    orig_a_bytes = direct_a.read_bytes()

    score = {
        "transpose_vocal_semitones": 0,
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 300},
        "phrases": [
            {
                "id": "phr_clean",
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "正常句",
                "notes": [{"start": 0.0, "end": 0.5, "midi": 60, "char": "正", "type": "lyric"}, {"start": 0.5, "end": 1.0, "midi": 62, "char": "常", "type": "lyric"}],
            },
            {
                "id": "phr_bad",
                "start": 1.5,
                "end": 2.5,
                "orig_lyrics": "问题句",
                "notes": [{"start": 1.5, "end": 2.0, "midi": 67, "char": "问", "type": "lyric"}, {"start": 2.0, "end": 2.5, "midi": 69, "char": "题", "type": "lyric"}],
            },
        ],
    }
    diagnostics = [
        {"phrase_id": "phr_clean", "start": 0.0, "end": 1.0, "flagged": False, "suggested_action": "keep_direct"},
        {"phrase_id": "phr_bad", "start": 1.5, "end": 2.5, "flagged": True, "suggested_action": "resing_f0"},
    ]

    res = run_v3_local_refine_pipeline(
        {
            "score": score,
            "diagnostics": diagnostics,
            "reference_vocal_path": str(ref_wav),
            "direct_vocal_a_path": str(direct_a),
            "candidates_dir": str(tmp_path / "candidates"),
            "model_id": "mdl_m3",
            "require_rvc": False,
            "preset": {"index_rate": 0.7, "protect": 0.33, "rms_mix_rate": 0.8},
        }
    )

    # Only phr_bad was synthesized; phr_clean untouched; direct_a byte-for-byte untouched!
    assert list(res["candidate_manifest"].keys()) == ["phr_bad"]
    assert direct_a.read_bytes() == orig_a_bytes

    # Splice phr_bad candidate onto direct_a into a NEW export file
    export_v2 = tmp_path / "export_v2.wav"
    cand_info = res["candidate_manifest"]["phr_bad"]
    splice_info = splice_candidates_onto_direct_a(
        direct_vocal_a_path=direct_a,
        replacements=[
            {
                "phrase_id": "phr_bad",
                "start": 1.5,
                "end": 2.5,
                "wav_path": cand_info["wav_path"],
                "action": "resing_f0",
            }
        ],
        output_path=export_v2,
    )
    assert splice_info["replaced_count"] == 1
    assert export_v2.is_file()
    assert direct_a.read_bytes() == orig_a_bytes

    a_arr, _ = sf.read(str(direct_a), dtype="float32")
    v2_arr, _ = sf.read(str(export_v2), dtype="float32")
    # Outside [1.5s, 2.5s] MUST be bit-identical to A!
    assert np.array_equal(v2_arr[: int(1.5 * sr)], a_arr[: int(1.5 * sr)])
    assert np.array_equal(v2_arr[int(2.5 * sr) :], a_arr[int(2.5 * sr) :])
    # Inside [1.5s, 2.5s] was replaced with candidate B
    assert not np.array_equal(v2_arr[int(1.6 * sr) : int(2.4 * sr)], a_arr[int(1.6 * sr) : int(2.4 * sr)])


def test_m3_03_api_decisions_version_conflict_undo_and_export_rollback(tmp_path: Path) -> None:
    """Verify optimistic concurrency (409), undo stack, versioned export, and rollback keep A immutable."""
    sr = 48000
    src = _write_wav(tmp_path / "src.wav", _sine(330.0, 2.0, sr), sr)
    direct_a = _write_wav(tmp_path / "direct_a.wav", _sine(261.63, 2.0, sr), sr)
    cand_b = _write_wav(tmp_path / "cand_b.wav", _sine(440.0, 1.0, sr), sr)

    def runner(stage: str, cov: dict, _cb) -> dict:
        if stage == "prepare":
            return {"output_path": str(src), "artifacts": {"lead_dry": str(src)}}
        if stage == "base_convert":
            return {"output_path": str(direct_a), "artifacts": {"direct_vocal_a": str(direct_a), "active_export_path": str(direct_a)}}
        if stage == "phrase_check":
            return {
                "output_path": "",
                "diagnostics": [{"phrase_id": "phr_1", "start": 0.5, "end": 1.5, "lyrics": "测试句", "flagged": True, "suggested_action": "resing_f0", "candidate_ready": True}],
            }
        if stage == "local_refine":
            return {
                "output_path": str(cand_b),
                "artifacts": {
                    "candidate_manifest": {
                        "phr_1": {"phrase_id": "phr_1", "action": "resing_f0", "cache_key": "abc", "wav_path": str(cand_b), "backend": "stub", "start": 0.5, "end": 1.5}
                    }
                },
            }
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    client = TestClient(app)

    r_create = client.post("/api/v3/covers", json={"source_audio_path": str(src), "auto_refine": True}).json()
    cid = r_create["cover"]["id"]
    assert app.state.v3_orchestrator.wait_until_idle(timeout=5.0)

    cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]
    assert cov["status"] == "needs_review"
    v1 = cov["version"]

    # Choose B with current version -> succeeds and bumps version
    r_dec = client.post(f"/api/v3/covers/{cid}/decisions", json={"phrase_id": "phr_1", "choice": "B", "expected_version": v1})
    assert r_dec.status_code == 200
    v2 = r_dec.json()["cover"]["version"]
    assert v2 == v1 + 1

    # Stale page trying to overwrite with old version v1 -> HTTP 409 Conflict!
    r_stale = client.post(f"/api/v3/covers/{cid}/decisions", json={"phrase_id": "phr_1", "choice": "A", "expected_version": v1})
    assert r_stale.status_code == 409

    # Export v2 with B adopted
    r_exp = client.post(f"/api/v3/covers/{cid}/export", json={"label": "采用B版"}).json()
    assert r_exp["export"]["version"] == 2
    assert r_exp["export"]["replaced_phrases"] == ["phr_1"]

    # Undo decision -> restores unselected state
    r_undo = client.post(f"/api/v3/covers/{cid}/undo", json={}).json()
    assert r_undo["undone"] is True
    assert "phr_1" not in (r_undo["cover"]["decisions"].get("phrases") or {})

    # Rollback active export to v1 (original read-only direct A)
    r_rb = client.post(f"/api/v3/covers/{cid}/export", json={"rollback_version": 1}).json()
    assert r_rb["export"]["version"] == 1
    assert r_rb["cover"]["artifacts"]["active_export_path"] == str(direct_a)
