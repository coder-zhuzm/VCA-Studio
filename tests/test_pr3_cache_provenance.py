"""Exercise the actual render/cache/stitch path. Only model inference is stubbed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from worker.pipelines.rvc_core import f0_rmvpe, features, infer
from worker.pipelines.svs_render import TARGET_SR, run_svs_render_pipeline


@pytest.fixture
def render_case(tmp_path, monkeypatch):
    import torch

    dry = tmp_path / "dry.wav"
    rng = np.random.default_rng(43)
    sf.write(dry, 0.1 * rng.standard_normal(TARGET_SR // 2), TARGET_SR)
    ckpt = tmp_path / "singer.pth"
    torch.save({"weight": {"dummy": torch.zeros(1)}}, ckpt)
    calls = []
    source = {"f0": "rmvpe_cpu", "features": "contentvec_cpu"}

    def extract_f0(batch, *args, **kwargs):
        return [np.full(25, 200.0, dtype=np.float32) for _ in batch], source["f0"]

    def extract_features(batch, *args, **kwargs):
        return [np.zeros((13, 768), dtype=np.float32) for _ in batch], source["features"]

    def synth(*args, **kwargs):
        calls.append("synth")
        audio = rng.normal(0, 0.1, TARGET_SR // 4).astype(np.float32)
        return audio, TARGET_SR, 0.0

    monkeypatch.setattr(f0_rmvpe, "extract_f0_rmvpe_batch", extract_f0)
    monkeypatch.setattr(features, "extract_768_features_batch", extract_features)
    monkeypatch.setattr(infer, "_synthesize_with_rvc_v2_net", synth)
    payload = {
        "cache_dir": str(tmp_path / "cache"), "output_vocal_path": str(tmp_path / "result.wav"),
        "reference_vocal_path": str(dry), "rvc_checkpoint_path": str(ckpt),
        "device": "cpu", "require_rvc": True,
        "score": {"phrases": [{"id": "one", "start": 0.0, "end": 0.25, "dirty": False}]},
    }
    return payload, calls, source


def test_cached_test_bypass_never_becomes_real(render_case, monkeypatch):
    import torch

    payload, calls, _ = render_case
    torch.save({"not_an_rvc_model": True}, payload["rvc_checkpoint_path"])
    payload["require_rvc"] = False
    first = run_svs_render_pipeline(payload)
    assert first["candidate_manifest"]["one"]["rvc_backend"] == "test_fallback_bypass"
    # Same directory, score and weight bytes. A cache hit in test mode is honest.
    reused = run_svs_render_pipeline(payload)
    assert reused["cache_hits"] == 1 and not reused["rvc_applied"]
    assert reused["rvc_backends"] == ["test_fallback_bypass"]
    payload["require_rvc"] = True
    for test_mode in ("1", "0"):
        monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", test_mode)
        with pytest.raises(ValueError, match="无效的 RVC"):
            run_svs_render_pipeline(payload)
    # A label edit alone cannot make the legitimate bypass audio a real artifact.
    record = next(Path(payload["cache_dir"]).glob("*.origin.json"))
    meta = json.loads(record.read_text(encoding="utf-8"))
    meta["rvc"] = "rvc_v2_nsf_hifigan_cpu_fp32"
    record.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="无效的 RVC"):
        run_svs_render_pipeline(payload)
    assert not calls


def test_verified_real_cache_reuses_actual_origin(render_case, monkeypatch):
    payload, calls, _ = render_case
    first = run_svs_render_pipeline(payload)
    assert len(calls) == 1
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "0")
    cached = run_svs_render_pipeline(payload)
    assert len(calls) == 1 and cached["cache_hits"] == 1 and cached["rendered_phrases"] == 0
    assert cached["rvc_applied"] and first["rvc_applied"]
    for key in ("svs_backends", "rvc_backends", "f0_backends", "feature_backends", "rvc_device", "rvc_precision"):
        assert cached[key] == first[key]
    cand = cached["candidate_manifest"]["one"]
    assert cand["rvc_backend"] == "rvc_v2_nsf_hifigan_cpu_fp32"
    assert cand["wav_path"] == first["candidate_manifest"]["one"]["wav_path"]


@pytest.mark.parametrize("damage", ["legacy", "malformed", "key", "checkpoint", "unknown_backend", "audio"])
def test_unverified_cache_regenerates(render_case, damage):
    payload, calls, _ = render_case
    first = run_svs_render_pipeline(payload)
    cand = first["candidate_manifest"]["one"]
    wav = Path(cand["wav_path"])
    legacy = wav.parent / f"one_{cand['cache_key']}.wav"
    index = legacy.with_suffix(".origin.json")
    if damage == "legacy":
        index.unlink()
        legacy.write_bytes(wav.read_bytes())
    elif damage == "malformed":
        index.write_text("{}", encoding="utf-8")
    elif damage == "audio":
        with wav.open("ab") as fh:
            fh.write(b"stale or replaced")
    else:
        meta = json.loads(index.read_text(encoding="utf-8"))
        meta[{"key": "key", "checkpoint": "checkpoint", "unknown_backend": "rvc"}[damage]] = "unrecognized"
        index.write_text(json.dumps(meta), encoding="utf-8")
    result = run_svs_render_pipeline(payload)
    assert len(calls) == 2
    assert result["rvc_applied"] and result["cache_hits"] == 0 and result["rendered_phrases"] == 1
    assert Path(result["candidate_manifest"]["one"]["wav_path"]).read_bytes() != wav.read_bytes()


def test_production_cache_rejects_test_frontend_even_with_real_vocoder(render_case, monkeypatch):
    payload, calls, source = render_case
    source["f0"] = "yin_fallback"
    run_svs_render_pipeline(payload)
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", "0")
    source["f0"] = "rmvpe_cpu"
    result = run_svs_render_pipeline(payload)
    assert len(calls) == 2 and result["cache_hits"] == 0
    assert result["f0_backends"] == ["rmvpe_cpu"]


def test_strict_partial_selection_cannot_stitch_unverified_non_target(render_case):
    payload, _, _ = render_case
    stale = run_svs_render_pipeline(payload)
    dirty = stale["score"]["phrases"][0]
    for record in Path(payload["cache_dir"]).glob("*.origin.json"):
        record.unlink()
    payload["score"]["phrases"] = [dirty, {"id": "two", "start": 0.25, "end": 0.50}]
    payload["phrase_ids"] = ["two"]
    with pytest.raises(ValueError, match="one.*来源未通过验证"):
        run_svs_render_pipeline(payload)
    payload["candidate_only"] = True
    result = run_svs_render_pipeline(payload)
    assert result["cache_hits"] == 0 and result["is_partial_preview"]
    assert result["output_vocal_path"] == ""
    assert list(result["candidate_manifest"]) == ["two"]

@pytest.mark.parametrize("require_real_svs,test_mode", [(True, "1"), (False, "0")])
def test_cached_synthetic_guide_is_rejected_by_production_svs_policy(
    render_case, monkeypatch, require_real_svs, test_mode,
):
    from worker.pipelines import svs_render

    payload, calls, _ = render_case
    payload["phrase_actions"] = {"one": "resing_midi"}
    monkeypatch.setattr(svs_render, "_has_soulx_backend", lambda *a: False)
    monkeypatch.setattr(svs_render, "_synthesize_phrase_guide_vocal", lambda *a, **k: (
        np.full(TARGET_SR // 4, 0.1, dtype=np.float32), "harmonic_guide_fallback"
    ))
    first = run_svs_render_pipeline(payload)
    assert calls == ["synth"] and first["rvc_applied"]
    assert first["svs_backends"] == ["harmonic_guide_fallback"]
    payload["require_real_svs"] = require_real_svs
    monkeypatch.setenv("VCA_ALLOW_TEST_FALLBACK", test_mode)
    with pytest.raises(FileNotFoundError, match="SoulX-Singer"):
        run_svs_render_pipeline(payload)
