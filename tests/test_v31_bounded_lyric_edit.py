"""V3.1 Q11 regression tests: bounded in-phrase lyric editing, explicit crossfade-inclusive edit boundaries,
F0 vs MIDI recommendation rules, strict density rejection (no truncation, no crossing next phrase, no zero padding),
24-bit & stereo outside-edit-region bit-exact PCM verification, lossless working copy for non-PCM inputs,
adjacent edits, undo, and independent feature toggle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from app.services.score_reflow import plan_bounded_lyric_edit, reflow_bounded_phrase_selection
from app.services.v3_audio_splice import (
    prepare_lossless_pcm_working_copy,
    splice_candidates_onto_direct_a,
    verify_outside_pcm_equal,
)

SR = 48000


def _make_phrase() -> dict[str, Any]:
    return {
        "id": "phr_1",
        "start": 1.0,
        "end": 3.0,
        "orig_lyrics": "风吹过山谷",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [
            {"id": "phr_1_n001", "start": 1.0, "end": 1.4, "midi": 60, "char": "风", "pinyin": "feng", "type": "lyric"},
            {"id": "phr_1_n002", "start": 1.4, "end": 1.8, "midi": 62, "char": "吹", "pinyin": "chui", "type": "lyric"},
            {"id": "phr_1_n003", "start": 1.8, "end": 2.2, "midi": 64, "char": "过", "pinyin": "guo", "type": "lyric"},
            {"id": "phr_1_n004", "start": 2.2, "end": 2.6, "midi": 65, "char": "山", "pinyin": "shan", "type": "lyric"},
            {"id": "phr_1_n005", "start": 2.6, "end": 3.0, "midi": 67, "char": "谷", "pinyin": "gu", "type": "lyric"},
        ],
    }


def test_q11_same_add_remove_melisma_short_note_and_density_rejection() -> None:
    """Q11: same count compares F0/MIDI, add/remove prioritizes MIDI, melisma preserved, extreme density rejected (never truncates or crosses next phrase)."""
    phr = _make_phrase()

    # 1. Same char count inside sub-selection [1.4, 2.2] ("吹过" -> "拂晓") -> compare F0 & MIDI, untouched prefix/suffix
    plan_same = plan_bounded_lyric_edit(phr, "拂晓", edit_start=1.4, edit_end=2.2, next_phrase_start=3.1)
    assert plan_same["ok"] is True
    assert plan_same["recommended_mode"] == "compare_f0_midi"
    assert plan_same["candidate_methods"] == ["resing_f0", "resing_midi"]
    assert plan_same["effective_boundary"]["edit_start_sec"] == 1.4
    assert plan_same["effective_boundary"]["edit_end_sec"] == 2.2
    assert plan_same["effective_boundary"]["crossfade_included"] is True

    ref_same, _ = reflow_bounded_phrase_selection(phr, "拂晓", edit_start=1.4, edit_end=2.2, next_phrase_start=3.1)
    chars_same = [n["char"] for n in ref_same["notes"] if n["type"] == "lyric"]
    assert chars_same == ["风", "拂", "晓", "山", "谷"]
    # Prefix & suffix note timings completely untouched
    assert ref_same["notes"][0]["start"] == 1.0 and ref_same["notes"][0]["end"] == 1.4
    assert ref_same["notes"][-1]["start"] == 2.6 and ref_same["notes"][-1]["end"] == 3.0

    # 2. Add chars inside [1.4, 2.2] (2 -> 4 chars: "轻轻拂晓") -> prioritizes MIDI duration allocation
    plan_add = plan_bounded_lyric_edit(phr, "轻轻拂晓", edit_start=1.4, edit_end=2.2, next_phrase_start=3.1)
    assert plan_add["ok"] is True
    assert plan_add["recommended_mode"] == "midi_priority"
    assert plan_add["candidate_methods"][0] == "resing_midi"
    ref_add, _ = reflow_bounded_phrase_selection(phr, "轻轻拂晓", edit_start=1.4, edit_end=2.2, next_phrase_start=3.1)
    assert "".join(n["char"] for n in ref_add["notes"] if n["type"] == "lyric") == "风轻轻拂晓山谷"
    assert max(float(n["end"]) for n in ref_add["notes"]) <= 3.0 + 1e-6

    # 3. Remove chars inside [1.4, 2.2] (2 -> 1 char: "拂") -> prioritizes MIDI, converts surplus to slur (no zero-padding!)
    plan_del = plan_bounded_lyric_edit(phr, "拂", edit_start=1.4, edit_end=2.2, next_phrase_start=3.1)
    assert plan_del["ok"] is True
    assert plan_del["recommended_mode"] == "midi_priority"
    ref_del, _ = reflow_bounded_phrase_selection(phr, "拂", edit_start=1.4, edit_end=2.2, next_phrase_start=3.1)
    assert "".join(n["char"] for n in ref_del["notes"] if n["type"] == "lyric") == "风拂山谷"
    assert any(n["type"] == "slur" for n in ref_del["notes"])

    # 4. Melisma / slur (拖腔): adding char promotes slur note before splitting
    phr_melisma = copy_with_slur(phr)
    ref_mel, _ = reflow_bounded_phrase_selection(phr_melisma, "轻轻", edit_start=1.4, edit_end=2.2, next_phrase_start=3.1)
    assert "".join(n["char"] for n in ref_mel["notes"] if n["type"] == "lyric") == "风轻轻山谷"

    # 5. Extreme short note + unreasonable density -> MUST REJECT explicitly (no truncation, no crossing next phrase!)
    short_phr = {
        "id": "phr_short",
        "start": 1.0,
        "end": 1.28,
        "orig_lyrics": "微风",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [
            {"id": "s1", "start": 1.0, "end": 1.14, "midi": 60, "char": "微", "type": "lyric"},
            {"id": "s2", "start": 1.14, "end": 1.28, "midi": 62, "char": "风", "type": "lyric"},
        ],
    }
    plan_dense = plan_bounded_lyric_edit(short_phr, "一夜春风吹满城", edit_start=1.0, edit_end=1.28, next_phrase_start=1.30)
    assert plan_dense["ok"] is False
    assert plan_dense["code"] == "density_exceeded"
    with pytest.raises(ValueError):
        reflow_bounded_phrase_selection(short_phr, "一夜春风吹满城", edit_start=1.0, edit_end=1.28, next_phrase_start=1.30)


def copy_with_slur(phr: dict[str, Any]) -> dict[str, Any]:
    import copy

    p = copy.deepcopy(phr)
    p["notes"][2]["type"] = "slur"
    p["notes"][2]["char"] = "-"
    p["notes"][2]["pinyin"] = "-"
    return p


def test_q11_pcm_24bit_stereo_adjacent_edits_outside_samples_bit_identical_and_lossless_working_copy(
    tmp_path: Path,
) -> None:
    """Q11: 24-bit stereo WAV with two adjacent bounded edits -> outside decoded samples are bit-for-bit identical,
    samplerate/frames/channels/subtype match, edited region never claims lossless; non-PCM creates explicit PCM_24 working copy.
    """
    dur = 4.0
    n = SR * 4
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
    # Distinct stereo L/R channels
    left = 0.25 * np.sin(2.0 * np.pi * 261.63 * t) + 0.05 * np.sin(2.0 * np.pi * 784.0 * t)
    right = 0.22 * np.sin(2.0 * np.pi * 329.63 * t) + 0.04 * np.sin(2.0 * np.pi * 659.25 * t)
    stereo_24 = np.stack([left, right], axis=1)

    src_24_path = tmp_path / "direct_a_24bit_stereo.wav"
    sf.write(str(src_24_path), stereo_24, SR, subtype="PCM_24")
    src_info = sf.info(str(src_24_path))
    assert src_info.subtype == "PCM_24"
    assert src_info.channels == 2

    # Prepare lossless check on PCM_24 WAV -> no extra copy needed
    wc_pcm = prepare_lossless_pcm_working_copy(src_24_path, tmp_path / "wc_unused.wav")
    assert wc_pcm["created_working_copy"] is False
    assert wc_pcm["working_subtype"] == "PCM_24"

    # Non-PCM input (OGG Vorbis or FLAC) -> creates explicit lossless PCM_24 working copy!
    flac_path = tmp_path / "source.flac"
    sf.write(str(flac_path), stereo_24.astype(np.float32), SR, format="FLAC", subtype="PCM_24")
    wc_non_wav = prepare_lossless_pcm_working_copy(flac_path, tmp_path / "working_copy.wav")
    assert wc_non_wav["created_working_copy"] is True
    assert wc_non_wav["working_subtype"] == "PCM_24"
    assert Path(wc_non_wav["working_path"]).is_file()

    # Create two adjacent candidate clips: [1.0, 1.5] and [1.5, 2.1]
    clip1 = (0.20 * np.sin(2.0 * np.pi * 440.0 * t[: int(SR * 0.5)])).astype(np.float32)
    clip2 = (0.20 * np.sin(2.0 * np.pi * 523.25 * t[: int(SR * 0.6)])).astype(np.float32)
    c1_p = tmp_path / "clip1.wav"
    c2_p = tmp_path / "clip2.wav"
    sf.write(str(c1_p), clip1, SR, subtype="PCM_24")
    sf.write(str(c2_p), clip2, SR, subtype="PCM_24")

    out_path = tmp_path / "edited_24bit_stereo.wav"
    res = splice_candidates_onto_direct_a(
        direct_vocal_a_path=src_24_path,
        replacements=[
            {"phrase_id": "phr_1_part1", "start": 1.0, "end": 1.5, "wav_path": str(c1_p)},
            {"phrase_id": "phr_1_part2", "start": 1.5, "end": 2.1, "wav_path": str(c2_p)},
        ],
        output_path=out_path,
        crossfade_ms=15.0,
    )
    assert res["preserved_subtype"] == "PCM_24"
    assert res["channels"] == 2
    assert res["edited_region_lossless_claimed"] is False

    # Verify exact outside-edit-region PCM equality!
    spans = [(int(tr["modified_start_sample"]), int(tr["modified_end_sample_exclusive"])) for tr in res["trace"]]
    verify = verify_outside_pcm_equal(src_24_path, out_path, spans)
    assert verify["ok"] is True
    assert verify["samplerate_match"] is True
    assert verify["frames_match"] is True
    assert verify["channels_match"] is True
    assert verify["subtype_match"] is True
    assert verify["outside_samples_exact_equal"] is True
    assert verify["edited_region_lossless_claimed"] is False


def test_q11_bounded_edit_api_undo_and_independent_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q11: API bounded preflight + resing + adopt + undo + export + independent feature toggle."""
    t = np.linspace(0.0, 3.0, 16000 * 3, endpoint=False, dtype=np.float32)
    a_wav = tmp_path / "a_24.wav"
    sf.write(str(a_wav), (0.20 * np.sin(2.0 * np.pi * 240.0 * t)), 16000, subtype="PCM_24")
    phr = {
        "id": "phr_1",
        "start": 0.5,
        "end": 2.5,
        "orig_lyrics": "春风吹过",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [
            {"id": "n1", "start": 0.5, "end": 1.0, "midi": 60, "char": "春", "type": "lyric"},
            {"id": "n2", "start": 1.0, "end": 1.5, "midi": 62, "char": "风", "type": "lyric"},
            {"id": "n3", "start": 1.5, "end": 2.0, "midi": 64, "char": "吹", "type": "lyric"},
            {"id": "n4", "start": 2.0, "end": 2.5, "midi": 65, "char": "过", "type": "lyric"},
        ],
    }

    def runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(a_wav), "artifacts": {"lead_dry": str(a_wav)}}
        if stage == "base_convert":
            return {"output_path": str(a_wav), "artifacts": {"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)}}
        if stage == "phrase_check":
            return {"project_score": {"phrases": [phr]}, "diagnostics": [{"phrase_id": "phr_1", "start": 0.5, "end": 2.5, "lyrics": "春风吹过", "flagged": True}]}
        return {}

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    orch = app.state.v3_orchestrator

    def dispatch(**kwargs: Any) -> dict[str, Any]:
        data = kwargs["payload"]
        out = Path(data["cache_dir"]) / "bounded_clip.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        # 1.0s clip for sub-range [1.0, 2.0]
        tt = np.linspace(0.0, 1.0, 16000, endpoint=False, dtype=np.float32)
        sf.write(str(out), (0.20 * np.sin(2.0 * np.pi * 440.0 * tt)), 16000, subtype="PCM_24")
        return {
            "candidate_manifest": {
                "phr_1": {
                    "phrase_id": "phr_1",
                    "action": data["phrase_actions"]["phr_1"],
                    "cache_key": "ck_bounded",
                    "wav_path": str(out),
                    "backend": "stub_bounded",
                    "start": 1.0,
                    "end": 2.0,
                }
            }
        }

    monkeypatch.setattr(orch, "_dispatch_worker_stage", dispatch)

    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert orch.wait_until_idle(timeout=5.0)

        # Preflight bounded edit [1.0, 2.0] ("风吹" -> "微风")
        pf = client.post(
            f"/api/v3/covers/{cid}/lyrics_preflight",
            json={"phrase_id": "phr_1", "new_lyrics": "微风", "edit_start": 1.0, "edit_end": 2.0},
        )
        assert pf.status_code == 200
        assert pf.json()["ok"] is True
        assert pf.json()["recommended_mode"] == "compare_f0_midi"

        # Resing ONLY bounded range [1.0, 2.0]
        cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        r_res = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={"phrase_id": "phr_1", "action": "resing_midi", "new_lyrics": "微风", "edit_start": 1.0, "edit_end": 2.0, "expected_version": cov["version"]},
        )
        assert r_res.status_code == 200, r_res.text
        take_id = r_res.json()["take_id"]
        cov2 = r_res.json()["cover"]

        # Adopt B -> Export -> verify outside [1.0, 2.0] is bit-identical in PCM_24!
        r_ad = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_1", "choice": "B", "take_id": take_id, "expected_version": cov2["version"]},
        )
        assert r_ad.status_code == 200
        r_exp = client.post(f"/api/v3/covers/{cid}/export", json={"export_mode": "vocal_pcm"})
        assert r_exp.status_code == 200
        exp_path = Path(r_exp.json()["export"]["path"])
        verify = verify_outside_pcm_equal(a_wav, exp_path, [(16000, 32000)])
        assert verify["ok"] is True
        assert verify["outside_samples_exact_equal"] is True
        assert verify["subtype_match"] is True

        # Undo restores decision cleanly!
        cov3 = r_exp.json()["cover"]
        r_undo = client.post(f"/api/v3/covers/{cid}/undo", json={"expected_version": cov3["version"]})
        assert r_undo.status_code == 200
        assert r_undo.json()["undone"] is True

        # Independent toggle can disable bounded edit without breaking normal full-phrase flow
        r_off = client.put("/api/v3/bounded_edit/enabled?enabled=false")
        assert r_off.status_code == 200
        assert r_off.json()["bounded_edit_enabled"] is False
        r_blocked = client.post(
            f"/api/v3/covers/{cid}/lyrics_preflight",
            json={"phrase_id": "phr_1", "new_lyrics": "微风", "edit_start": 1.0, "edit_end": 2.0},
        )
        assert r_blocked.status_code == 503
        # Full-phrase preflight still works when bounded edit switch is off
        r_full = client.post(
            f"/api/v3/covers/{cid}/lyrics_preflight",
            json={"phrase_id": "phr_1", "new_lyrics": "春风吹过"},
        )
        assert r_full.status_code == 200


def test_v311_p0_02_real_svs_render_bounded_edit_and_p0_01_bypass_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-02 + P0-01: real API -> real run_svs_render_pipeline (model inference mocked) renders exact 1.0s for [1.0, 2.0] inside [0.5, 2.5],
    keeps outside PCM bit-identical, and blocks bypass_no_rvc candidates on preview, adopt, and export.
    """
    from worker.pipelines.svs_render import TARGET_SR, run_svs_render_pipeline

    sr = TARGET_SR
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    a_wav = tmp_path / "direct_a_48k.wav"
    sf.write(str(a_wav), (0.20 * np.sin(2.0 * np.pi * 240.0 * t)), sr, subtype="PCM_24")
    rvc_ckpt = tmp_path / "model.pth"
    rvc_ckpt.write_bytes(b"fake_ckpt")

    phr = {
        "id": "phr_1",
        "start": 0.5,
        "end": 2.5,
        "orig_lyrics": "春风吹过",
        "lyrics_source": "confirmed",
        "lyrics_confirmed": True,
        "notes": [
            {"id": "n1", "start": 0.5, "end": 1.0, "midi": 60, "char": "春", "type": "lyric"},
            {"id": "n2", "start": 1.0, "end": 1.5, "midi": 62, "char": "风", "type": "lyric"},
            {"id": "n3", "start": 1.5, "end": 2.0, "midi": 64, "char": "吹", "type": "lyric"},
            {"id": "n4", "start": 2.0, "end": 2.5, "midi": 65, "char": "过", "type": "lyric"},
        ],
    }
    seen_soulx_durs: list[float] = []

    def fake_soulx(items: list[tuple[int, dict[str, Any]]], **kwargs: Any) -> dict[int, tuple[np.ndarray, int]]:
        out_map: dict[int, tuple[np.ndarray, int]] = {}
        for idx, p in items:
            dur = float(p["end"]) - float(p["start"])
            seen_soulx_durs.append(round(dur, 4))
            tt = np.linspace(0.0, dur, int(round(dur * sr)), endpoint=False, dtype=np.float32)
            out_map[idx] = ((0.22 * np.sin(2.0 * np.pi * 440.0 * tt)).astype(np.float32), 0)
        return out_map

    monkeypatch.setattr("worker.pipelines.svs_render._has_soulx_backend", lambda *a, **kw: True)
    monkeypatch.setattr("worker.pipelines.soulx_bridge.run_soulx_batch_subprocess", fake_soulx)
    monkeypatch.setattr(
        "worker.pipelines.rvc_core.f0_rmvpe.extract_f0_rmvpe_batch",
        lambda audios, *_a, **_kw: ([np.full(max(10, int(len(a) / sr * 100)), 440.0, dtype=np.float32) for a in audios], "fake_rmvpe"),
    )
    monkeypatch.setattr(
        "worker.pipelines.rvc_core.features.extract_768_features_batch",
        lambda audios, *_a, **_kw: ([np.zeros((max(5, int(len(a) / sr * 50)), 768), dtype=np.float32) for a in audios], "fake_hubert"),
    )
    monkeypatch.setattr("torch.load", lambda *_a, **_kw: {"weight": {}})
    monkeypatch.setattr(
        "worker.pipelines.rvc_core.infer._synthesize_with_rvc_v2_net",
        lambda _ckpt, _feats, f0, **_kw: (
            (0.24 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0.0, len(f0) / 100.0, int(round(len(f0) / 100.0 * sr)), endpoint=False))).astype(np.float32),
            sr,
            0.1,
        ),
    )

    def runner(stage: str, _cov: dict, _cb: Any) -> dict[str, Any]:
        if stage == "prepare":
            return {"output_path": str(a_wav), "artifacts": {"lead_dry": str(a_wav)}}
        if stage == "base_convert":
            return {"output_path": str(a_wav), "artifacts": {"direct_vocal_a": str(a_wav), "active_export_path": str(a_wav)}}
        if stage == "phrase_check":
            return {"project_score": {"phrases": [phr]}, "diagnostics": [{"phrase_id": "phr_1", "start": 0.5, "end": 2.5, "lyrics": "春风吹过", "flagged": True}]}
        return {}

    app = create_app(data_dir=tmp_path / "data_real", v3_stage_runner=runner, v3_auto_recover=False)
    orch = app.state.v3_orchestrator

    def real_worker_dispatch(**kwargs: Any) -> dict[str, Any]:
        payload = dict(kwargs["payload"])
        payload["rvc_checkpoint_path"] = str(rvc_ckpt)
        return run_svs_render_pipeline(payload)

    monkeypatch.setattr(orch, "_dispatch_worker_stage", real_worker_dispatch)

    with TestClient(app) as client:
        cid = client.post("/api/v3/covers", json={"source_audio_path": str(a_wav), "auto_refine": True}).json()["cover"]["id"]
        assert orch.wait_until_idle(timeout=5.0)
        cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]

        r_res = client.post(
            f"/api/v3/covers/{cid}/resing_phrase",
            json={
                "phrase_id": "phr_1",
                "action": "resing_midi",
                "new_lyrics": "微风",
                "edit_start": 1.0,
                "edit_end": 2.0,
                "expected_version": cov["version"],
            },
        )
        assert r_res.status_code == 200, r_res.text
        assert seen_soulx_durs == [1.0]
        cand = r_res.json()["candidate"]
        assert cand["bounded_edit"] is True
        assert cand["start"] == 1.0 and cand["end"] == 2.0
        wav_info = sf.info(cand["wav_path"])
        assert abs(wav_info.frames / wav_info.samplerate - 1.0) < 0.02

        take_id = r_res.json()["take_id"]
        cov2 = r_res.json()["cover"]
        r_ad = client.post(
            f"/api/v3/covers/{cid}/decisions",
            json={"phrase_id": "phr_1", "choice": "B", "take_id": take_id, "expected_version": cov2["version"]},
        )
        assert r_ad.status_code == 200
        r_exp = client.post(f"/api/v3/covers/{cid}/export", json={"export_mode": "vocal_pcm"})
        assert r_exp.status_code == 200
        exp_path = Path(r_exp.json()["export"]["path"])
        verify = verify_outside_pcm_equal(a_wav, exp_path, [(sr * 1, sr * 2)])
        assert verify["ok"] is True
        assert verify["outside_samples_exact_equal"] is True

        # P0-01 API guard: inject a bypassed candidate take directly into DB -> preview, adopt & export MUST reject with 422!
        cur_cov = app.state.repo.get_v3_cover(cid)
        assert cur_cov is not None
        arts = dict(cur_cov["artifacts"])
        bypass_tid = "take_bypass_01"
        bypass_rec = {
            **cand,
            "take_id": bypass_tid,
            "rvc_backend": "bypass_no_rvc",
        }
        arts["candidate_takes"]["phr_1"][bypass_tid] = bypass_rec
        arts["candidate_manifest"]["phr_1"] = bypass_rec
        decs = dict(cur_cov["decisions"])
        decs["phrases"]["phr_1"] = {**decs["phrases"]["phr_1"], "take_id": bypass_tid}
        app.state.repo.update_v3_cover(cid, artifacts=arts, decisions=decs)

        assert client.get(f"/api/v3/covers/{cid}/audio/candidate", params={"phrase_id": "phr_1", "take_id": bypass_tid}).status_code == 422
        assert client.post(f"/api/v3/covers/{cid}/decisions", json={"phrase_id": "phr_1", "choice": "B", "take_id": bypass_tid}).status_code == 422
        assert client.post(f"/api/v3/covers/{cid}/export", json={"export_mode": "vocal_pcm"}).status_code == 422
