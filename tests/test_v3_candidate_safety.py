"""Safety regressions for re-singing. No GPU, external songs or model weights."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app
from vca_candidate import check_candidate, lyric_error, retry_params
from worker.pipelines.auto_refine import run_v3_local_refine_pipeline
from worker.pipelines.soulx_bridge import build_soulx_segment_meta
from worker.pipelines.transcribe_score import align_lyrics_to_notes

SR = 16000


def fixture_wav(path, data):
    sf.write(path, data, SR)
    return str(path)


def notes():
    return [{"start": 0.5, "end": 1., "midi": 60}, {"start": 1., "end": 1.5, "midi": 62}]


def test_empty_text_preserves_notes_but_never_supplies_placeholder(tmp_path, monkeypatch):
    phrase = align_lyrics_to_notes(notes(), "")[0]
    assert not phrase["new_lyrics"] and phrase["lyrics_source"] == "missing"
    assert all(not n["char"] and n["type"] == "lyric" for n in phrase["notes"])
    assert not lyric_error(align_lyrics_to_notes(notes(), "啦啦")[0])
    quick = align_lyrics_to_notes(notes(), "一二三四")[0]
    assert "".join(n["char"] for n in quick["notes"]) == "一二三四"
    assert quick["end"] == 1.5
    monkeypatch.setattr("worker.pipelines.auto_refine.run_svs_render_pipeline",
                        lambda *_: pytest.fail("Unconfirmed lyrics reached SoulX"))
    for mode in ("resing_f0", "resing_midi"):
        result = run_v3_local_refine_pipeline({
            "score": {"phrases": [phrase]}, "candidates_dir": str(tmp_path),
            "require_rvc": False,
            "diagnostics": [{"phrase_id": phrase["id"], "flagged": True, "suggested_action": mode}],
        })
        assert not result["candidate_manifest"]
        assert "歌词" in result["skipped_reasons"][phrase["id"]]


def test_unsupported_phones_and_consonant_protection():
    phrase = align_lyrics_to_notes(notes(), "测试")[0]
    assert build_soulx_segment_meta(phrase, {"<SP>", "<UNK>", "zh_ce4"}) is None
    assert retry_params({"index_rate": 0})["index_rate"] == 0
    assert retry_params({"protect": 0.33})["protect"] == 0.21


def test_quality_compares_same_interval_and_preserves_shared_rests(tmp_path):
    x = np.random.default_rng(21).normal(0, 0.04, SR)
    a = fixture_wav(tmp_path / "a.wav", np.r_[np.zeros(SR), x])
    y = x.copy()
    y[3000:11000] = 0
    b = Path(fixture_wav(tmp_path / "b.wav", y))
    assert not check_candidate(b, 1, a, 1)[0]
    assert check_candidate(b, 1, b, 0)[0]
    assert not check_candidate(b, 1.5)[0]
    assert not check_candidate(tmp_path / "nonexistent.wav", 1)[0]


def test_old_project_retry_failure_success_and_export(tmp_path, monkeypatch):
    x = np.random.default_rng(42).normal(0, 0.05, 2 * SR)
    a = fixture_wav(tmp_path / "a.wav", x)
    before = Path(a).read_bytes()
    old = fixture_wav(tmp_path / "old.wav", x[:SR])
    phrase = align_lyrics_to_notes(notes(), "啦啦")[0]
    phrase.pop("lyrics_source")  # Legacy placeholder with no provenance
    pid = phrase["id"]
    info = {"phrase_id": pid, "start": .5, "end": 1.5, "action": "resing_f0", "wav_path": old}

    def runner(stage, cov, cb):
        return {
            "prepare": {"output_path": a, "artifacts": {"lead_dry": a}},
            "base_convert": {"output_path": a, "artifacts": {"direct_vocal_a": a}},
            "phrase_check": {"project_score": {"phrases": [phrase]}, "diagnostics": [
                {"phrase_id": pid, "start": .5, "end": 1.5, "flagged": True}]},
            "local_refine": {"output_path": old, "artifacts": {"candidate_manifest": {pid: info}}},
        }.get(stage, {})

    app = create_app(data_dir=tmp_path / "data", v3_stage_runner=runner, v3_auto_recover=False)
    worker = app.state.v3_orchestrator
    calls = []
    mode = "skip"

    def dispatch(**kwargs):
        data = kwargs["payload"]
        calls.append(data)
        assert data["require_rvc"] and data["require_real_svs"]
        if mode == "skip":
            return {"skipped_reasons": {pid: "合成失败"}}
        out = Path(data["cache_dir"]) / "same-key.wav"
        assert not out.exists()
        fixture_wav(out, np.zeros(SR) if mode == "silent" else x[:SR])
        return {"candidate_manifest": {pid: {**info, "wav_path": str(out),
                                              "action": data["phrase_actions"][pid]}}}

    with TestClient(app) as client:
        record = client.post("/api/v3/covers", json={"source_audio_path": a, "auto_refine": True}).json()
        url = "/api/v3/covers/" + record["cover"]["id"]
        assert worker.wait_until_idle(timeout=5)
        monkeypatch.setattr(worker, "_dispatch_worker_stage", dispatch)
        retry = url + "/resing_phrase"
        request = {"phrase_id": pid, "action": "resing_f0"}
        assert client.post(retry, json=request).status_code == 422
        assert not calls
        assert client.get(url + "/audio/candidate", params={"phrase_id": pid}).status_code == 422
        request["new_lyrics"] = "测试"
        for mode in ("skip", "silent"):
            assert client.post(retry, json=request).status_code == 422
            current = client.get(url).json()["cover"]
            assert current["score"]["phrases"][0]["new_lyrics"] == "啦啦"
            assert current["artifacts"]["candidate_manifest"][pid]["wav_path"] == old
        mode = "ok"
        accepted = client.post(retry, json=request)
        assert accepted.status_code == 200, accepted.text
        good = Path(accepted.json()["candidate"]["wav_path"])
        assert accepted.json()["cover"]["score"]["phrases"][0]["lyrics_source"] == "confirmed"
        choose = {"phrase_id": pid, "choice": "B"}
        assert client.post(url + "/decisions", json=choose).status_code == 200
        mode = "silent"
        assert client.post(retry, json=request).status_code == 422
        assert check_candidate(good, 1)[0]
        fixture_wav(good, np.zeros(SR))
        assert client.post(url + "/decisions", json=choose).status_code == 422
        assert client.post(url + "/export", json={}).status_code == 422
        assert client.post(url + "/decisions", json={**choose, "choice": "A"}).status_code == 200
        assert client.post(url + "/export", json={}).status_code == 200
        assert Path(a).read_bytes() == before
