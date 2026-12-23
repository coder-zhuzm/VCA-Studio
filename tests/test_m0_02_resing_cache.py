"""M0-02 regression tests: explicit phrase processing modes, same-lyric resing, and cache isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from worker.pipelines.svs_render import (
    compute_phrase_cache_key,
    run_svs_render_pipeline,
)


def _make_tone(path: Path, freq_hz: float, dur_sec: float = 3.0, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    wav = (0.28 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def _make_legacy_score() -> dict:
    """Legacy V2 score without explicit action/mode fields."""
    return {
        "version": 1,
        "bpm": 120.0,
        "transpose_vocal_semitones": 0,
        "transpose_inst_semitones": 0,
        "phrases": [
            {
                "id": "phr_001",
                "index": 0,
                "start": 0.0,
                "end": 1.0,
                "orig_lyrics": "晚风轻掠",
                "new_lyrics": "晚风轻掠",
                "lyric_modified": False,
                "pitch_modified": False,
                "dirty": True,
                "rendered_wav": "",
                "notes": [
                    {"id": "n1", "start": 0.0, "end": 0.5, "midi": 64, "char": "晚", "pinyin": "wan", "type": "lyric"},
                    {"id": "n2", "start": 0.5, "end": 1.0, "midi": 67, "char": "风", "pinyin": "feng", "type": "lyric"},
                ],
            },
            {
                "id": "phr_002",
                "index": 1,
                "start": 1.5,
                "end": 2.5,
                "orig_lyrics": "车站灯火",
                "new_lyrics": "车站灯火",
                "lyric_modified": False,
                "pitch_modified": False,
                "dirty": False,
                "rendered_wav": "",
                "notes": [
                    {"id": "n3", "start": 1.5, "end": 2.0, "midi": 69, "char": "车", "pinyin": "che", "type": "lyric"},
                    {"id": "n4", "start": 2.0, "end": 2.5, "midi": 71, "char": "站", "pinyin": "zhan", "type": "lyric"},
                ],
            },
        ],
    }


def test_m0_02_same_lyric_force_resing_routes_to_svs_while_legacy_defaults_to_direct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy unmodified phrase uses orig_lead_dry; explicit resing_midi forces SVS even with identical lyrics/pitch."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    ref_wav = _make_tone(tmp_path / "lead_dry.wav", 330.0)

    # 1. Legacy project default: unmodified phrase stays on orig_lead_dry
    res_legacy = run_svs_render_pipeline(
        {
            "score": _make_legacy_score(),
            "cache_dir": str(tmp_path / "cache"),
            "output_vocal_path": str(tmp_path / "master_a.wav"),
            "reference_vocal_path": str(ref_wav),
            "model_id": "mdl_1",
        }
    )
    assert res_legacy["svs_backends"] == ["orig_lead_dry_hybrid"]

    # 2. Explicit force resing on phr_001 with UNCHANGED lyrics & pitch -> must take SVS branch
    score_force = _make_legacy_score()
    score_force["phrases"][0]["action"] = "resing_midi"
    res_force = run_svs_render_pipeline(
        {
            "score": score_force,
            "phrase_ids": ["phr_001"],
            "candidate_only": True,
            "cache_dir": str(tmp_path / "cache"),
            "output_vocal_path": str(tmp_path / "master_a.wav"),
            "reference_vocal_path": str(ref_wav),
            "model_id": "mdl_1",
        }
    )
    assert res_force["is_partial_preview"] is True
    assert "orig_lead_dry_hybrid" not in res_force["svs_backends"]
    assert res_force["candidate_manifest"]["phr_001"]["action"] == "resing_midi"
    assert Path(res_force["candidate_manifest"]["phr_001"]["wav_path"]).is_file()


def test_m0_02_unwired_f0_mode_is_explicitly_rejected_not_faked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before M1 wires melody F0 inference, resing_f0 must NOT silently fake score mode."""
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    ref_wav = _make_tone(tmp_path / "lead_dry.wav", 330.0)
    score = _make_legacy_score()
    score["phrases"][0]["action"] = "resing_f0"

    with pytest.raises((NotImplementedError, ValueError), match="resing_f0|melody|F0"):
        run_svs_render_pipeline(
            {
                "score": score,
                "phrase_ids": ["phr_001"],
                "candidate_only": True,
                "cache_dir": str(tmp_path / "cache"),
                "output_vocal_path": str(tmp_path / "master_a.wav"),
                "reference_vocal_path": str(ref_wav),
                "model_id": "mdl_1",
            }
        )


def test_m0_02_cache_isolation_across_source_weights_mode_preset_and_f0(tmp_path: Path) -> None:
    """Cache key MUST change on source audio content swap, same-name weight swap, mode switch, preset, interval, F0."""
    src_path = _make_tone(tmp_path / "lead_dry.wav", 330.0, dur_sec=1.0)
    ckpt_path = tmp_path / "singer.pth"
    ckpt_path.write_bytes(b"weight-v1-content")
    prompt_path = tmp_path / "prompt.wav"
    prompt_path.write_bytes(b"prompt-v1")

    phrase = _make_legacy_score()["phrases"][0]
    base_params = {"index_rate": 0.70, "protect": 0.33, "rms_mix_rate": 0.80}

    k_base = compute_phrase_cache_key(
        phrase,
        model_id="mdl_1",
        transpose_vocal_semitones=0,
        params=base_params,
        source_mode="keep_direct",
        reference_vocal_path=str(src_path),
        rvc_checkpoint_path=str(ckpt_path),
        prompt_sample_path=str(prompt_path),
        f0_values=[0.0, 220.0, 225.0],
    )

    # Swap source audio content at the SAME path
    _make_tone(src_path, 550.0, dur_sec=1.0)
    k_src_changed = compute_phrase_cache_key(
        phrase,
        model_id="mdl_1",
        transpose_vocal_semitones=0,
        params=base_params,
        source_mode="keep_direct",
        reference_vocal_path=str(src_path),
        rvc_checkpoint_path=str(ckpt_path),
        prompt_sample_path=str(prompt_path),
        f0_values=[0.0, 220.0, 225.0],
    )
    assert k_src_changed != k_base

    # Swap weight content at the SAME filename
    ckpt_path.write_bytes(b"weight-v2-retrained-content")
    k_weight_changed = compute_phrase_cache_key(
        phrase,
        model_id="mdl_1",
        transpose_vocal_semitones=0,
        params=base_params,
        source_mode="keep_direct",
        reference_vocal_path=str(src_path),
        rvc_checkpoint_path=str(ckpt_path),
        prompt_sample_path=str(prompt_path),
        f0_values=[0.0, 220.0, 225.0],
    )
    assert k_weight_changed != k_src_changed

    # Switch mode
    k_mode_changed = compute_phrase_cache_key(
        phrase,
        model_id="mdl_1",
        transpose_vocal_semitones=0,
        params=base_params,
        source_mode="resing_midi",
        reference_vocal_path=str(src_path),
        rvc_checkpoint_path=str(ckpt_path),
        prompt_sample_path=str(prompt_path),
        f0_values=[0.0, 220.0, 225.0],
    )
    assert k_mode_changed != k_weight_changed

    # Switch prompt sample content
    prompt_path.write_bytes(b"prompt-v2-different")
    k_prompt_changed = compute_phrase_cache_key(
        phrase,
        model_id="mdl_1",
        transpose_vocal_semitones=0,
        params=base_params,
        source_mode="resing_midi",
        reference_vocal_path=str(src_path),
        rvc_checkpoint_path=str(ckpt_path),
        prompt_sample_path=str(prompt_path),
        f0_values=[0.0, 220.0, 225.0],
    )
    assert k_prompt_changed != k_mode_changed

    # Switch F0 contour
    k_f0_changed = compute_phrase_cache_key(
        phrase,
        model_id="mdl_1",
        transpose_vocal_semitones=0,
        params=base_params,
        source_mode="resing_midi",
        reference_vocal_path=str(src_path),
        rvc_checkpoint_path=str(ckpt_path),
        prompt_sample_path=str(prompt_path),
        f0_values=[0.0, 220.0, 310.0],
    )
    assert k_f0_changed != k_prompt_changed


def test_m0_02_preview_and_failure_never_overwrite_master_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Candidate audition AND failed render must leave master direct vocal A byte-for-byte untouched."""
    master_a = _make_tone(tmp_path / "master_a.wav", 440.0, dur_sec=1.0)
    master_bytes = master_a.read_bytes()
    ref_wav = _make_tone(tmp_path / "lead_dry.wav", 330.0, dur_sec=3.0)

    # 1. Single-phrase candidate render with candidate_only=True even when ALL phrases are selected
    monkeypatch.setenv("VCA_DISABLE_SOULX", "1")
    res = run_svs_render_pipeline(
        {
            "score": _make_legacy_score(),
            "phrase_ids": ["phr_001", "phr_002"],
            "phrase_actions": {"phr_001": "resing_midi"},
            "candidate_only": True,
            "cache_dir": str(tmp_path / "cache"),
            "output_vocal_path": str(master_a),
            "reference_vocal_path": str(ref_wav),
            "model_id": "mdl_1",
        }
    )
    assert res["output_vocal_path"] == ""
    assert master_a.read_bytes() == master_bytes

    # 2. Failed render (SoulX missing with fallback disabled) leaves master A untouched
    monkeypatch.delenv("VCA_ALLOW_TEST_FALLBACK", raising=False)
    with pytest.raises(FileNotFoundError):
        run_svs_render_pipeline(
            {
                "score": _make_legacy_score(),
                "phrase_actions": {"phr_001": "resing_midi"},
                "cache_dir": str(tmp_path / "cache"),
                "output_vocal_path": str(master_a),
                "reference_vocal_path": str(ref_wav),
                "models_cache_dir": str(tmp_path / "empty_models"),
                "model_id": "mdl_1",
            }
        )
    assert master_a.read_bytes() == master_bytes


def test_m0_02_api_render_phrases_accepts_explicit_actions_and_candidate_only(tmp_path: Path) -> None:
    """FastAPI /api/projects/{id}/render_phrases passes phrase_actions, force_resing, and candidate_only."""
    app = create_app(data_dir=tmp_path / "data")
    client = TestClient(app)
    p_res = client.post("/api/projects", json={"name": "m0_test"}).json()
    pid = p_res["project"]["id"]
    app.state.repo.update_project(pid, score=_make_legacy_score())

    # Validate schema acceptance (request succeeds and enqueues job with expected payload fields)
    r = client.post(
        f"/api/projects/{pid}/render_phrases",
        json={
            "phrase_ids": ["phr_001"],
            "phrase_actions": {"phr_001": "resing_midi"},
            "force_resing": True,
            "candidate_only": True,
        },
    )
    assert r.status_code == 200
    job = r.json()["job"]
    assert job["payload"]["phrase_actions"] == {"phr_001": "resing_midi"}
    assert job["payload"]["candidate_only"] is True
