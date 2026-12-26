"""V3.1 Q06 regression tests: dereverb damage detection, delay/level-aligned per-phrase source comparison, and all 6 required cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.services.v3_cover_orchestrator import resolve_local_dry_vocal
from worker.pipelines.auto_refine import run_v3_local_refine_pipeline
from worker.pipelines.phrase_diagnostics import (
    compare_lead_sources_for_phrase,
    diagnose_cover_phrases,
)
from worker.pipelines.separate import run_separate_pipeline
from worker.pipelines.svs_render import compute_phrase_cache_key

SR = 48000


def _write_wav(path: Path, wav: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), sr, subtype="PCM_16")
    return path


def _make_vocal_phrase(dur: float = 1.2, sr: int = SR) -> np.ndarray:
    """Create a realistic phrase with crisp consonant onset (0..0.18s), harmonic body (0.18..0.95s), and tail (0.95..1.2s)."""
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(7)
    # Harmonic vocal core
    core = 0.24 * np.sin(2.0 * np.pi * 320.0 * t) + 0.08 * np.sin(2.0 * np.pi * 640.0 * t)
    # Crisp consonant onset (first 180ms) + consonant tail (last 220ms)
    n_head = int(sr * 0.18)
    n_tail = int(sr * 0.22)
    head_cons = 0.22 * np.sin(2.0 * np.pi * 3800.0 * t[:n_head]) + 0.08 * rng.normal(0, 1, n_head).astype(np.float32)
    tail_cons = 0.18 * np.sin(2.0 * np.pi * 3400.0 * t[:n_tail]) + 0.06 * rng.normal(0, 1, n_tail).astype(np.float32)
    wav = core.copy()
    wav[:n_head] = 0.5 * wav[:n_head] + head_cons
    wav[-n_tail:] = 0.6 * wav[-n_tail:] + tail_cons
    return np.clip(wav, -0.95, 0.95).astype(np.float32)


def test_q06_case1_dereverb_damage_routes_alt_source_only_to_damaged_phrase_and_changes_cache_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 1 (去混响损伤): lead_raw preserves onset/tail lost in lead_dry -> routes ONLY damaged phrase to lead_raw; A untouched; cache key changes."""
    p1_raw = _make_vocal_phrase(1.2)
    p2_raw = _make_vocal_phrase(1.2)
    gap = np.zeros(int(SR * 0.3), dtype=np.float32)

    # Phrase 1 is clean in both lead_raw and lead_dry;
    # Phrase 2 lost its consonant onset (0..0.18s) and tail (last 0.22s) during dereverb!
    p2_dry = p2_raw.copy()
    p2_dry[: int(SR * 0.18)] *= 0.05
    p2_dry[-int(SR * 0.22) :] *= 0.05

    lead_raw = np.concatenate([p1_raw, gap, p2_raw])
    lead_dry = np.concatenate([p1_raw, gap, p2_dry])

    raw_p = _write_wav(tmp_path / "lead_raw.wav", lead_raw)
    dry_p = _write_wav(tmp_path / "lead_dry.wav", lead_dry)
    direct_a_p = _write_wav(tmp_path / "direct_vocal_a.wav", lead_dry)
    orig_a_bytes = direct_a_p.read_bytes()

    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [320.0] * 270},
        "phrases": [
            {
                "id": "phr_1",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "完好乐句",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [{"start": 0.0, "end": 1.2, "midi": 63, "char": "完", "type": "lyric"}],
            },
            {
                "id": "phr_2",
                "start": 1.5,
                "end": 2.7,
                "orig_lyrics": "去混受损",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [{"start": 1.5, "end": 2.7, "midi": 63, "char": "去", "type": "lyric"}],
            },
        ],
    }

    diags = diagnose_cover_phrases(
        score=score,
        source_vocal_path=str(dry_p),
        direct_vocal_path=str(direct_a_p),
        raw_lead_path=str(raw_p),
    )
    by_id = {d["phrase_id"]: d for d in diags}
    assert by_id["phr_1"]["flagged"] is False
    assert by_id["phr_1"].get("preferred_source", "lead_dry") == "lead_dry"
    assert by_id["phr_2"]["flagged"] is True
    assert by_id["phr_2"]["issue_type"] == "dereverb_damage"
    assert by_id["phr_2"]["preferred_source"] == "lead_raw"

    # Switching source from lead_dry -> lead_raw MUST change the cache key!
    params = {"index_rate": 0.7, "protect": 0.33, "rms_mix_rate": 0.8}
    k_dry = compute_phrase_cache_key(
        score["phrases"][1],
        model_id="m1",
        transpose_vocal_semitones=0,
        params=params,
        source_mode="orig",
        phrase_action="rvc_retry",
        reference_vocal_path=str(dry_p),
        guide_ver="v4",
    )
    k_raw = compute_phrase_cache_key(
        score["phrases"][1],
        model_id="m1",
        transpose_vocal_semitones=0,
        params=params,
        source_mode="orig",
        phrase_action="rvc_retry",
        reference_vocal_path=str(raw_p),
        guide_ver="v4",
    )
    assert k_raw != k_dry

    # Run auto_refine: ONLY phr_2 gets lead_raw override; direct_vocal_a remains byte-identical!
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    res = run_v3_local_refine_pipeline(
        {
            "score": score,
            "diagnostics": diags,
            "lead_raw_path": str(raw_p),
            "reference_vocal_path": str(dry_p),
            "direct_vocal_a_path": str(direct_a_p),
            "candidates_dir": str(tmp_path / "cands"),
            "model_id": "m1",
            "require_rvc": False,
            "preset": params,
        }
    )
    assert list(res["candidate_manifest"].keys()) == ["phr_2"]
    assert res["candidate_manifest"]["phr_2"].get("source_tag") == "lead_raw"
    assert direct_a_p.read_bytes() == orig_a_bytes


def test_q06_case2_harmony_bleed_in_lead_raw_blocks_alt_source_fallback() -> None:
    """Case 2 (和声回流): if lead_raw carries heavy backing bleed, reject lead_raw and keep lead_dry."""
    raw_clean = _make_vocal_phrase(1.2)
    t = np.linspace(0.0, 1.2, len(raw_clean), endpoint=False, dtype=np.float32)
    backing = 0.28 * np.sin(2.0 * np.pi * 440.0 * t)
    # lead_raw has heavy backing harmony bleed
    lead_raw = np.clip(raw_clean + 0.55 * backing, -0.95, 0.95).astype(np.float32)
    lead_dry = raw_clean.copy()
    lead_dry[: int(SR * 0.18)] *= 0.05  # onset lost in dereverb

    cmp_res = compare_lead_sources_for_phrase(
        lead_dry_seg=lead_dry,
        lead_raw_seg=lead_raw,
        sr=SR,
        backing_harm_seg=backing,
    )
    assert cmp_res["use_alt_source"] is False
    assert cmp_res["preferred_source"] == "lead_dry"
    assert cmp_res["rejected_reason"] == "harmony_bleed"


def test_q06_case3_intentional_singer_pause_not_misclassified_as_dereverb_damage() -> None:
    """Case 3 (原唱刻意停顿): a pause present in BOTH lead_raw and lead_dry is NOT dereverb damage."""
    seg = _make_vocal_phrase(1.2)
    # Intentional singer silence at beginning and end present in BOTH raw and dry
    seg[: int(SR * 0.20)] = 0.0
    seg[-int(SR * 0.25) :] = 0.0
    cmp_res = compare_lead_sources_for_phrase(
        lead_dry_seg=seg,
        lead_raw_seg=seg.copy(),
        sr=SR,
    )
    assert cmp_res["dereverb_damage_detected"] is False
    assert cmp_res["use_alt_source"] is False
    assert cmp_res["preferred_source"] == "lead_dry"


def test_q06_case4_delay_and_level_offset_aligned_and_uncertain_alignment_falls_back() -> None:
    """Case 4 (两轨偏移): +12ms delay and +6dB gain offset aligned accurately; uncorrelated track falls back safely."""
    raw_base = _make_vocal_phrase(1.2)
    dry_damaged = raw_base.copy()
    dry_damaged[: int(SR * 0.18)] *= 0.05  # onset damaged after dereverb

    # Shift lead_raw by +12ms (576 samples) and boost by +6dB (~2x amplitude, clipped safely)
    lag_samples = int(round(0.012 * SR))
    raw_shifted = np.zeros_like(raw_base)
    raw_shifted[lag_samples:] = raw_base[:-lag_samples]
    raw_shifted = np.clip(raw_shifted * 1.8, -0.95, 0.95).astype(np.float32)

    cmp_ok = compare_lead_sources_for_phrase(
        lead_dry_seg=dry_damaged,
        lead_raw_seg=raw_shifted,
        sr=SR,
    )
    assert cmp_ok["alignment_confident"] is True
    assert abs(cmp_ok["lag_ms"] - 12.0) <= 2.5
    assert cmp_ok["dereverb_damage_detected"] is True
    assert cmp_ok["use_alt_source"] is True
    assert cmp_ok["preferred_source"] == "lead_raw"

    # Uncorrelated / misaligned noise -> alignment uncertain -> MUST fall back to lead_dry!
    rng = np.random.default_rng(123)
    uncorr_raw = rng.normal(0.0, 0.12, len(dry_damaged)).astype(np.float32)
    cmp_uncertain = compare_lead_sources_for_phrase(
        lead_dry_seg=dry_damaged,
        lead_raw_seg=uncorr_raw,
        sr=SR,
    )
    assert cmp_uncertain["alignment_confident"] is False
    assert cmp_uncertain["use_alt_source"] is False
    assert cmp_uncertain["preferred_source"] == "lead_dry"


def test_q06_case5_missing_raw_and_never_substitute_full_mix_as_local_dry(tmp_path: Path) -> None:
    """Case 5 (缺前级文件 + 禁全曲混音替干声): missing lead_raw skips gracefully; full_mix NEVER used as local dry."""
    dry_seg = _make_vocal_phrase(1.2)
    dry_p = _write_wav(tmp_path / "lead_dry.wav", dry_seg)
    full_mix_p = _write_wav(tmp_path / "full_mix.wav", dry_seg)

    score = {
        "f0_reference": {"hop_sec": 0.01, "start_offset_sec": 0.0, "hz": [320.0] * 120},
        "phrases": [
            {
                "id": "phr_1",
                "start": 0.0,
                "end": 1.2,
                "orig_lyrics": "缺前级",
                "lyrics_source": "confirmed",
                "lyrics_confirmed": True,
                "notes": [{"start": 0.0, "end": 1.2, "midi": 63, "char": "缺", "type": "lyric"}],
            }
        ],
    }

    # Missing lead_raw -> graceful skip, no crash
    diags_missing = diagnose_cover_phrases(
        score=score,
        source_vocal_path=str(dry_p),
        direct_vocal_path=str(dry_p),
        raw_lead_path=str(tmp_path / "nonexistent_raw.wav"),
    )
    assert len(diags_missing) == 1
    assert diags_missing[0].get("preferred_source", "lead_dry") == "lead_dry"

    # Full mix passed as raw_lead_path -> rejected strictly!
    diags_mix = diagnose_cover_phrases(
        score=score,
        source_vocal_path=str(dry_p),
        direct_vocal_path=str(dry_p),
        raw_lead_path=str(full_mix_p),
        full_mix_path=str(full_mix_p),
    )
    assert diags_mix[0].get("preferred_source", "lead_dry") == "lead_dry"
    assert diags_mix[0].get("source_comparison", {}).get("status") == "rejected_full_mix"

    # Orchestrator helper MUST NEVER fall back to source_audio_path when effective_input_mode == "full_song"!
    cov_full = {
        "input_mode": "full_song",
        "detected_input_mode": "full_song",
        "source_audio_path": str(full_mix_p),
        "artifacts": {"effective_input_mode": "full_song"},
    }
    assert resolve_local_dry_vocal(cov_full, cov_full["artifacts"], None) == ""

    cov_dry = {
        "input_mode": "dry_vocal",
        "detected_input_mode": "dry_vocal",
        "source_audio_path": str(dry_p),
        "artifacts": {"effective_input_mode": "dry_vocal"},
    }
    assert resolve_local_dry_vocal(cov_dry, cov_dry["artifacts"], None) == str(dry_p)


def test_q06_case6_dry_vocal_and_verified_guide_skip_separation(tmp_path: Path) -> None:
    """Case 6 (干声直传 / 已校对导唱): pure dry vocals and verified guides skip separation cleanly."""
    dry_p = _write_wav(tmp_path / "pure_dry.wav", _make_vocal_phrase(1.0))

    def fail_if_called(**_kwargs):
        raise AssertionError("Separator must NOT be invoked for dry_vocal or verified_guide!")

    for mode_payload in (
        {"input_mode": "dry_vocal"},
        {"input_mode": "verified_guide"},
        {"verified_guide": True},
    ):
        res = run_separate_pipeline(
            {
                "input_path": str(dry_p),
                "output_dir": str(tmp_path / f"out_{next(iter(mode_payload.values()))}"),
                **mode_payload,
            },
            separator_factory=fail_if_called,
        )
        assert res["skipped_separation"] is True
        assert Path(res["lead_dry"]).is_file()
        assert res["models_used"] == {}
