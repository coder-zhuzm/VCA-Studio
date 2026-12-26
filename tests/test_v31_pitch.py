"""V3.1 Q05 regression tests: pitch error detection, secondary verification, singing-style guards, single transposition, 40k/48k alignment, and improvement gating."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vca_candidate import (
    compute_pitch_metrics,
    evaluate_candidate_improvement,
    retry_params,
)
from worker.pipelines.phrase_diagnostics import (
    diagnose_cover_phrases,
    select_pitch_reference,
)
from worker.pipelines.rvc_core.f0_rmvpe import (
    estimate_f0_secondary_offline,
)
from worker.pipelines.rvc_core.infer import align_resampled_phrase_length
from worker.pipelines.svs_render import compute_net_transpose_plan


def _write_wav(path: Path, wav: np.ndarray, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _synth_pitch_contour(f0_hz: np.ndarray, sr: int = 48000, hop_sec: float = 0.01, amp: float = 0.25) -> np.ndarray:
    """Synthesize a clean harmonic vocal-like tone following a 10ms F0 contour (0 Hz -> silence/unvoiced)."""
    hop_n = int(round(sr * hop_sec))
    total_n = len(f0_hz) * hop_n
    inst_freq = np.repeat(np.asarray(f0_hz, dtype=np.float64), hop_n)[:total_n]
    voiced = inst_freq > 40.0
    phase = np.cumsum(2.0 * np.pi * np.where(voiced, inst_freq, 0.0) / float(sr))
    wav = np.where(
        voiced,
        amp * (0.70 * np.sin(phase) + 0.22 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)),
        0.0,
    )
    return wav.astype(np.float32)


def test_q05_single_transposition_accounting_zero_pos_neg_and_cross_octave() -> None:
    """Q05: 0, +k, -k, and cross-octave (+12/-12) cases NEVER double-transpose."""
    for is_direct in (True, False):
        for transpose_vocal in (0, 4, -4, 12, -12):
            for oct_shift in (0, 12, -12):
                eff_oct = 0 if is_direct else oct_shift
                plan = compute_net_transpose_plan(
                    is_direct_path=is_direct,
                    transpose_vocal=transpose_vocal,
                    octave_shift=eff_oct,
                )
                assert plan["guide_shift_semitones"] + plan["rvc_shift_semitones"] == pytest.approx(
                    float(transpose_vocal), abs=1e-6
                )
                assert plan["net_shift_semitones"] == pytest.approx(float(transpose_vocal), abs=1e-6)
                assert plan["double_transpose_detected"] is False


def test_q05_40k_and_48k_phrase_head_tail_sample_alignment() -> None:
    """Q05: 40 kHz and 48 kHz outputs align to exact phrase head/tail sample boundaries."""
    start_sec, end_sec = 1.25, 2.75  # 1.50s phrase
    for model_sr in (40000, 48000):
        raw_len = int(round((end_sec - start_sec) * model_sr)) + 37  # simulate slight vocoder pad
        t = np.linspace(0.0, raw_len / model_sr, raw_len, endpoint=False, dtype=np.float32)
        synth = 0.25 * np.sin(2.0 * np.pi * 330.0 * t)
        aligned, span = align_resampled_phrase_length(
            synth,
            src_sr=model_sr,
            target_sr=48000,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        expected_s0 = int(round(start_sec * 48000))
        expected_s1 = int(round(end_sec * 48000))
        assert len(aligned) == expected_s1 - expected_s0
        assert span["sr"] == 48000
        assert span["start_sample"] == expected_s0
        assert span["end_sample_exclusive"] == expected_s1


def test_q05_unvoiced_frames_excluded_from_cent_deviation_and_reference_priority() -> None:
    """Q05: unvoiced frames never enter cent stats; confirmed F0 > score notes > dry vocal F0."""
    # Ref has 50 voiced frames at 220Hz and 50 unvoiced frames (0Hz); Est matches 220Hz on voiced and has 0Hz on unvoiced
    ref = np.array([220.0] * 50 + [0.0] * 50, dtype=np.float32)
    est = np.array([220.0 * (2.0 ** (50.0 / 1200.0))] * 50 + [0.0] * 50, dtype=np.float32)
    m = compute_pitch_metrics(est, ref, hop_sec=0.01)
    assert m["voiced_compared_frames"] == 50
    assert m["cent_error_median"] == pytest.approx(50.0, abs=1.0)
    assert m["voiced_miss_rate"] == 0.0

    # All-unvoiced -> cent stats MUST be None (never 0.0!)
    m_unv = compute_pitch_metrics(np.zeros(40, dtype=np.float32), np.zeros(40, dtype=np.float32), hop_sec=0.01)
    assert m_unv["voiced_compared_frames"] == 0
    assert m_unv["cent_error_median"] is None
    assert m_unv["cent_error_p90"] is None

    # Reference priority: confirmed manual F0 > score notes > dry vocal F0
    phrase = {
        "id": "p1",
        "start": 0.0,
        "end": 1.0,
        "confirmed_f0": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [440.0] * 100},
        "notes": [{"start": 0.0, "end": 1.0, "midi": 60, "char": "测", "type": "lyric"}],
    }
    dry_ref = {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [330.0] * 100}
    r1 = select_pitch_reference(phrase, score_f0_ref=dry_ref)
    assert r1["source"] == "confirmed_f0"
    assert float(np.median(r1["hz"])) == pytest.approx(440.0, abs=1.0)

    phrase_no_cf0 = {k: v for k, v in phrase.items() if k != "confirmed_f0"}
    phrase_no_cf0["pitch_confirmed"] = True
    r2 = select_pitch_reference(phrase_no_cf0, score_f0_ref=dry_ref)
    assert r2["source"] == "score_notes"
    assert float(np.median(r2["hz"])) == pytest.approx(261.63, abs=1.0)

    phrase_dry = {"id": "p1", "start": 0.0, "end": 1.0, "notes": []}
    r3 = select_pitch_reference(phrase_dry, score_f0_ref=dry_ref)
    assert r3["source"] == "dry_vocal_f0"
    assert float(np.median(r3["hz"])) == pytest.approx(330.0, abs=1.0)


def test_q05_protects_glide_vibrato_breath_and_intentional_octave_leap(tmp_path: Path) -> None:
    """Q05: natural portamento/glide, vibrato, breaths, and intentional octave leaps are NOT falsely flagged."""
    sr = 48000
    n_frames = 120  # 1.2s per phrase
    t_f = np.arange(n_frames, dtype=np.float64) * 0.01

    # 1. Smooth glide (portamento) from 220Hz -> 330Hz over 0.6s
    f0_glide = np.full(n_frames, 220.0, dtype=np.float64)
    f0_glide[20:80] = 220.0 * (2.0 ** (np.linspace(0.0, 7.0, 60) / 12.0))
    f0_glide[80:] = 220.0 * (2.0 ** (7.0 / 12.0))

    # 2. Vibrato (5.5Hz, ±0.65 semitones around 330Hz)
    f0_vib = 330.0 * (2.0 ** (0.65 * np.sin(2.0 * np.pi * 5.5 * t_f) / 12.0))

    # 3. Natural breath pause (0.18s unvoiced gap in the middle of the phrase)
    f0_breath = np.full(n_frames, 293.66, dtype=np.float64)
    f0_breath[50:68] = 0.0

    # 4. Intentional octave leap matching score notes (MIDI 60 -> MIDI 72 at 0.6s!)
    f0_leap = np.full(n_frames, 261.63, dtype=np.float64)
    f0_leap[60:] = 523.25

    gap = np.zeros(30, dtype=np.float64)  # 0.3s inter-phrase gap
    full_f0 = np.concatenate([f0_glide, gap, f0_vib, gap, f0_breath, gap, f0_leap])
    wav = _synth_pitch_contour(full_f0, sr=sr, hop_sec=0.01)
    src_p = _write_wav(tmp_path / "src.wav", wav, sr)
    dir_p = _write_wav(tmp_path / "dir.wav", wav, sr)

    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": full_f0.tolist()},
        "phrases": [
            {
                "id": "phr_glide",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "滑音测试",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [
                    {"start": 0.0, "end": 0.6, "midi": 57, "char": "滑", "type": "lyric"},
                    {"start": 0.6, "end": 1.2, "midi": 64, "char": "音", "type": "lyric"},
                ],
            },
            {
                "id": "phr_vib",
                "start": 1.5,
                "end": 2.7,
                "orig_lyrics": "颤音测试",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [
                    {"start": 1.5, "end": 2.1, "midi": 64, "char": "颤", "type": "lyric"},
                    {"start": 2.1, "end": 2.7, "midi": 64, "char": "音", "type": "lyric"},
                ],
            },
            {
                "id": "phr_breath",
                "start": 3.0,
                "end": 4.2,
                "orig_lyrics": "换气测试",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [
                    {"start": 3.0, "end": 3.5, "midi": 62, "char": "换", "type": "lyric"},
                    {"start": 3.7, "end": 4.2, "midi": 62, "char": "气", "type": "lyric"},
                ],
            },
            {
                "id": "phr_leap",
                "start": 4.5,
                "end": 5.7,
                "orig_lyrics": "八度跳进",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [
                    {"start": 4.5, "end": 5.1, "midi": 60, "char": "八", "type": "lyric"},
                    {"start": 5.1, "end": 5.7, "midi": 72, "char": "度", "type": "lyric"},
                ],
            },
        ],
    }

    diags = diagnose_cover_phrases(score=score, source_vocal_path=str(src_p), direct_vocal_path=str(dir_p))
    by_id = {d["phrase_id"]: d for d in diags}

    for pid in ("phr_glide", "phr_vib", "phr_breath", "phr_leap"):
        assert by_id[pid]["flagged"] is False, f"{pid} was falsely flagged: {by_id[pid]}"
        assert by_id[pid]["suggested_action"] == "keep_direct"

    assert "portamento" in by_id["phr_glide"]["false_positive_risks"]
    assert "vibrato" in by_id["phr_vib"]["false_positive_risks"]
    assert "breath" in by_id["phr_breath"]["false_positive_risks"]
    assert "intentional_octave_leap" in by_id["phr_leap"]["false_positive_risks"]


def test_q05_secondary_estimator_only_on_suspected_error_and_downgrades_without_second_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q05: offline secondary estimator runs ONLY on suspected errors; missing second evidence -> hint-only."""
    sr = 48000
    f0_clean = np.full(120, 330.0, dtype=np.float64)
    wav = _synth_pitch_contour(f0_clean, sr=sr, hop_sec=0.01)
    src_p = _write_wav(tmp_path / "clean.wav", wav, sr)

    # Direct verification that offline secondary estimator tracks 330Hz accurately without external weights
    sec_f0 = estimate_f0_secondary_offline(wav, sr, hop_sec=0.01)
    voiced_sec = sec_f0[sec_f0 > 40.0]
    assert voiced_sec.size > 50
    assert float(np.median(voiced_sec)) == pytest.approx(330.0, rel=0.04)

    calls = {"count": 0}
    real_est = estimate_f0_secondary_offline

    def counting_est(*args, **kwargs):
        calls["count"] += 1
        return real_est(*args, **kwargs)

    monkeypatch.setattr("worker.pipelines.phrase_diagnostics.estimate_f0_secondary_offline", counting_est)

    # Clean phrase -> secondary estimator MUST NOT be called!
    score_clean = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": f0_clean.tolist()},
        "phrases": [
            {
                "id": "phr_ok",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "正常唱",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [{"start": 0.0, "end": 1.2, "midi": 64, "char": "正", "type": "lyric"}],
            }
        ],
    }
    diagnose_cover_phrases(score=score_clean, source_vocal_path=str(src_p), direct_vocal_path=str(src_p))
    assert calls["count"] == 0

    # Suspected octave jump, but secondary estimator returns empty (no second evidence) -> hint-only (keep_direct)!
    monkeypatch.setattr(
        "worker.pipelines.phrase_diagnostics.estimate_f0_secondary_offline",
        lambda *a, **kw: np.zeros(120, dtype=np.float32),
    )
    f0_bad = f0_clean.copy()
    f0_bad[20:30] = 660.0
    f0_bad[50:60] = 660.0
    score_bad = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": f0_bad.tolist()},
        "phrases": [
            {
                "id": "phr_suspect",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "疑似跳",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [{"start": 0.0, "end": 1.2, "midi": 64, "char": "疑", "type": "lyric"}],
            }
        ],
    }
    diags = diagnose_cover_phrases(score=score_bad, source_vocal_path=str(src_p), direct_vocal_path=str(src_p))
    assert diags[0]["suggested_action"] == "keep_direct"
    assert diags[0]["metrics"]["pitch_second_evidence"] == "missing"


def test_q05_zero_index_stays_zero_and_rejects_no_improvement_or_melody_flattening() -> None:
    """Q05: zero index_rate stays zero; no switch without genuine improvement; melody flattening != improvement."""
    # Zero retrieval stays strictly zero
    assert retry_params({"index_rate": 0.0, "protect": 0.33})["index_rate"] == 0.0
    assert retry_params({"index_rate": 0, "protect": 0.33})["index_rate"] == 0.0

    # 1. Melody flattening (vibrato/expressive contour flattened to dead straight line) MUST NOT count as improvement
    t_f = np.arange(100, dtype=np.float64) * 0.01
    ref_vib = 330.0 * (2.0 ** (0.65 * np.sin(2.0 * np.pi * 5.5 * t_f) / 12.0))
    a_natural = ref_vib * (2.0 ** (12.0 / 1200.0))  # natural singing, 12 cents tiny offset
    b_flat = np.full(100, 330.0, dtype=np.float64)  # robotically flattened melody!

    res_flat = evaluate_candidate_improvement(
        issue_type="pitch_error",
        ref_f0_hz=ref_vib,
        a_f0_hz=a_natural,
        b_f0_hz=b_flat,
    )
    assert res_flat["improved"] is False
    assert res_flat["melody_flattened"] is True
    assert res_flat["should_switch"] is False

    # 2. Identical / unimproved candidate -> no switch
    res_same = evaluate_candidate_improvement(
        issue_type="rvc_mumble",
        src_hf_ratio=0.25,
        a_hf_ratio=0.05,
        b_hf_ratio=0.05,
        src_va_ratio=0.80,
        a_va_ratio=0.40,
        b_va_ratio=0.40,
    )
    assert res_same["improved"] is False
    assert res_same["should_switch"] is False

    # 3. Genuine post-RVC swallowing recovery -> counts as improvement
    res_good = evaluate_candidate_improvement(
        issue_type="rvc_mumble",
        src_hf_ratio=0.25,
        a_hf_ratio=0.05,
        b_hf_ratio=0.20,
        src_va_ratio=0.80,
        a_va_ratio=0.40,
        b_va_ratio=0.75,
    )
    assert res_good["improved"] is True
    assert res_good["should_switch"] is True


def test_q05_auto_refine_rvc_retry_preserves_zero_index_and_rejects_unimproved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q05: rvc_retry keeps index_rate=0 strictly at 0 and refuses to switch when B did not improve over A."""
    from worker.pipelines.auto_refine import run_v3_local_refine_pipeline

    sr = 48000
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    src = 0.25 * np.sin(2.0 * np.pi * 300.0 * t) + 0.18 * np.sin(2.0 * np.pi * 4200.0 * t)
    muffled = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    src_p = _write_wav(tmp_path / "src.wav", src, sr)
    dir_p = _write_wav(tmp_path / "dir_a.wav", muffled, sr)

    seen_overrides: list[dict] = []

    def fake_svs(payload: dict) -> dict:
        phr = payload["score"]["phrases"][0]
        seen_overrides.append(dict(phr.get("rvc_params_override") or {}))
        out = Path(payload["cache_dir"]) / "cand_muffled.wav"
        _write_wav(out, muffled, sr)  # still muffled (no improvement!)
        return {
            "candidate_manifest": {
                "phr_1": {
                    "phrase_id": "phr_1",
                    "action": "rvc_retry",
                    "cache_key": "k1",
                    "wav_path": str(out),
                    "backend": "stub",
                    "start": 0.0,
                    "end": 1.2,
                }
            }
        }

    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline", fake_svs)
    res = run_v3_local_refine_pipeline(
        {
            "score": {
                "phrases": [
                    {
                        "id": "phr_1",
                        "start": 0.0,
                        "end": 1.2,
                        "orig_lyrics": "换声吞字",
                        "lyrics_source": "confirmed",
                        "lyrics_confirmed": True,
                        "notes": [{"start": 0.0, "end": 1.2, "midi": 62, "char": "换", "type": "lyric"}],
                    }
                ]
            },
            "diagnostics": [
                {
                    "phrase_id": "phr_1",
                    "start": 0.0,
                    "end": 1.2,
                    "issue_type": "rvc_mumble",
                    "flagged": True,
                    "suggested_action": "rvc_retry",
                }
            ],
            "reference_vocal_path": str(src_p),
            "direct_vocal_a_path": str(dir_p),
            "candidates_dir": str(tmp_path / "cands"),
            "require_rvc": False,
            "preset": {"index_rate": 0.0, "protect": 0.33, "rms_mix_rate": 0.8},
        }
    )
    assert len(seen_overrides) == 1
    assert seen_overrides[0]["index_rate"] == 0.0
    assert seen_overrides[0]["protect"] == 0.21
    assert "phr_1" not in res["candidate_manifest"]
    assert "phr_1" in res["skipped_reasons"]

