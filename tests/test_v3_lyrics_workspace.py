"""Local-only V3 lyrics workspace API: synthetic audio and synthetic text, no external services."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import create_app

def _wave(path: Path, freq: float = 150.0) -> Path:
    # A simple test signal, not music or real provider content.
    sf.write(str(path), 0.07 * np.sin(2 * np.pi * freq * np.arange(64000) / 16000),
             16000, subtype="PCM_16")
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _phrase(pid: str, start: float, end: float, words: str = "", *, source="missing", pitch=61) -> dict:
    confirmed = source in ("provided", "confirmed")
    half = (start + end) / 2
    notes = [
        {"id": pid + "_n0", "start": start, "end": half, "midi": pitch, "char": words[:1] or "",
         "pinyin": "", "tone": 0, "type": "lyric"},
        {"id": pid + "_n1", "start": half, "end": end, "midi": pitch + 2,
         "char": words[1:2] or "", "pinyin": "", "tone": 0, "type": "lyric"},
    ]
    return {"id": pid, "index": int(start), "start": start, "end": end, "orig_lyrics": words,
            "new_lyrics": words, "lyrics_source": source, "lyrics_confirmed": confirmed,
            "lyrics_language": "zh", "pronunciation_verified": confirmed, "lyrics_revision": 0,
            "notes": notes, "lyric_modified": False, "pitch_modified": False, "dirty": False,
            "lyric_alignment": {"status": "aligned" if confirmed else "needs_review",
                                "source": source, "level": "line", "confidence": "high" if confirmed else "low",
                                "reason": "synthetic alignment fixture"}}


def _score(*phrases: dict) -> dict:
    return {"phrases": list(phrases), "f0_reference": {"hz": [200.0] * 400, "hop_sec": 0.01, "start_offset_sec": 0},
            "lyric_alignment": {"schema": 1, "status": "aligned", "source": "provided",
                                "offset_sec": 0.0, "anchor_count": 3, "reason": "synthetic"}}


def _pitch_identity(phrase: dict) -> list[tuple]:
    return [(n["start"], n["end"], n["midi"]) for n in phrase["notes"]]


def _seed(app, tmp_path, score=None, *, status="completed", have_dry=True, decisions=None, extra_artifacts=None):
    repo = app.state.repo
    src = _wave(tmp_path / "source.wav")
    a = _wave(tmp_path / "direct_a.wav", 260.0)
    d = _wave(tmp_path / "dry.wav", 320.0) if have_dry else None
    project_dir = tmp_path / "project"
    project_dir.mkdir(exist_ok=True)
    proj = repo.create_project(name="合成对齐测试", source_audio_path=str(src), project_dir=str(project_dir))
    repo.update_project(proj["id"], score=score or {}, stems={"lead_dry": str(d)} if d else {})
    cov, _ = repo.create_v3_cover(project_id=proj["id"], title="合成对齐测试", input_mode="full_song",
                                  source_audio_path=str(src), auto_refine=False)
    art = {"direct_vocal_a": str(a), "active_export_path": str(a), "effective_input_mode": "full_song",
           "export_versions": [{"version": 1, "path": str(a), "label": "A", "replaced_phrases": []}]}
    if d:
        art["lead_dry"] = str(d)
    art.update(extra_artifacts or {})
    cov = repo.update_v3_cover(cov["id"], status=status, current_stage="finalize", progress=100.0,
                               artifacts=art, decisions=decisions or {})
    return SimpleNamespace(cover=cov, pid=proj["id"], a=a, dry=d, src=src)


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    app = create_app(data_dir=tmp_path / "data", v3_auto_recover=False)
    repo = app.state.repo
    repo.set_setting("offline_mode", True)

    def deny_network(*_, **__):
        pytest.fail("Local lyrics alignment unexpectedly contacted remote lyrics service")

    monkeypatch.setattr("app.services.lyric_lookup.search_songs", deny_network)
    monkeypatch.setattr("app.services.lyric_lookup.fetch_lrc", deny_network)
    yield app


def _dispatch(app, monkeypatch, result, *, on_transcribe=None):
    calls = []

    def fake(**kwargs):
        kind = kwargs["job_type"]
        payload = kwargs["payload"]
        calls.append((kind, copy.deepcopy(payload)))
        if kind == "transcribe_score":
            if on_transcribe:
                on_transcribe()
            if isinstance(result, Exception):
                raise result
            score = copy.deepcopy(result)
            return {"score": score, "output_score_path": str(payload.get("output_score_path", ""))}
        if kind == "v3_diagnose":
            return {"diagnostics": []}
        pytest.fail(f"Alignment attempted unrelated worker stage {kind}")

    monkeypatch.setattr(app.state.v3_orchestrator, "_dispatch_worker_stage", fake)
    return calls


def _align(client, row, text="测试", expected_version=None):
    return client.post(f"/api/v3/covers/{row['id']}/lyrics_align",
                       json={"lyrics_text": text, "expected_version": row["version"] if expected_version is None else expected_version})


def _lyrics(client, row):
    return client.get(f"/api/v3/covers/{row['id']}/lyrics_lrc")


def _state(app, seed):
    repo = app.state.repo
    return repo.get_v3_cover(seed.cover["id"]), repo.get_project(seed.pid)


def test_old_direct_task_aligns_local_text_and_exports_committed_lrc(workspace, tmp_path, monkeypatch):
    seed = _seed(workspace, tmp_path)
    aligned = _score(_phrase("worker_1", 0.4, 1.1, "测验", source="provided"),
                     _phrase("worker_2", 2.0, 2.8, "文字", source="asr"))
    calls = _dispatch(workspace, monkeypatch, aligned)
    sha_a, sha_dry = _digest(seed.a), _digest(seed.dry)
    with TestClient(workspace) as client:
        r = _align(client, seed.cover, "[00:00.40]测验")
        assert r.status_code == 200, r.text
        after, project = _state(workspace, seed)
        assert after["version"] == seed.cover["version"] + 1
        assert project["score"]["phrases"][0]["orig_lyrics"] == "测验"
        assert after["status"] == seed.cover["status"]
        assert after["artifacts"]["export_versions"] == seed.cover["artifacts"]["export_versions"]
        transcribe = [p for kind, p in calls if kind == "transcribe_score"]
        assert len(transcribe) == 1
        assert Path(transcribe[0]["vocal_path"]) == seed.dry
        assert transcribe[0]["lyrics_text"] == "[00:00.40]测验"
        assert transcribe[0]["offline_mode"] is True
        lrc = _lyrics(client, seed.cover)
        assert lrc.status_code == 200, lrc.text
        assert "text/plain" in lrc.headers.get("content-type", "")
        assert "测验" in lrc.text and "文字" not in lrc.text
        assert lrc.text.startswith("[00:00.4")
        assert _digest(seed.a) == sha_a and _digest(seed.dry) == sha_dry
        # A stale update must not invoke a model or change either DB row or WAV.
        count = len(calls)
        before = _state(workspace, seed)
        stale = _align(client, seed.cover, "改动")
        assert stale.status_code == 409, stale.text
        assert _state(workspace, seed) == before
        assert len(calls) == count


def test_existing_score_preserves_identity_candidate_decision_export_and_library(workspace, tmp_path, monkeypatch):
    confirmed = _phrase("p_confirmed", 0.0, 0.8, "保留", source="confirmed")
    pending = _phrase("p_preview", 1.0, 1.8, "待听", source="asr")
    fill = _phrase("p_fill", 2.0, 2.8)
    adopted = _phrase("p_adopted", 3.0, 3.8, "已选", source="confirmed")
    score = _score(confirmed, pending, fill, adopted)
    b = _wave(tmp_path / "take_b.wav", 410.0)
    manifest = {
        "p_preview": {"phrase_id": "p_preview", "take_id": "t1", "wav_path": str(b), "action": "clean_local",
                      "score_snapshot": pending},
        "p_adopted": {"phrase_id": "p_adopted", "take_id": "t2", "wav_path": str(b), "action": "clean_local",
                      "score_snapshot": adopted},
    }
    decisions = {"phrases": {"p_adopted": {"choice": "B", "take_id": "t2"}}, "history": []}
    extra = {"candidate_manifest": manifest, "preview_takes": {"p_preview": "t1", "p_adopted": "t2"},
             "candidate_takes": {"p_preview": {"t1": manifest["p_preview"]}, "p_adopted": {"t2": manifest["p_adopted"]}},
             "library_reused_score": True, "direct_phrase_scores": {"p_adopted": adopted}}
    seed = _seed(workspace, tmp_path, score, decisions=decisions, extra_artifacts=extra)
    lib = workspace.state.repo.create_song_library_entry(title="合成曲库", lead_dry_path=str(seed.dry),
                                                          source_origin="local_authorized", score=score)
    next_score = _score(*[_phrase(f"new_worker_{i}", p["start"], p["end"], "新词", source="provided", pitch=79)
                          for i, p in enumerate(score["phrases"])])
    _dispatch(workspace, monkeypatch, next_score)
    before, _ = _state(workspace, seed)
    sha = {_p: _digest(_p) for _p in (seed.a, seed.dry, b)}
    with TestClient(workspace) as client:
        r = _align(client, before, "[00:02.00]新词")
        assert r.status_code == 200, r.text
        after, project = _state(workspace, seed)
        phrases = project["score"]["phrases"]
        assert [p["id"] for p in phrases] == [p["id"] for p in score["phrases"]]
        for original, updated in zip(score["phrases"], phrases):
            assert (original["start"], original["end"]) == (updated["start"], updated["end"])
            assert _pitch_identity(original) == _pitch_identity(updated)
            if original["id"] != "p_fill":
                assert original["new_lyrics"] == updated["new_lyrics"]
        assert phrases[2]["new_lyrics"] == "新词"
        assert after["decisions"] == before["decisions"]
        for key in ("candidate_manifest", "candidate_takes", "preview_takes", "active_export_path", "export_versions"):
            assert after["artifacts"][key] == before["artifacts"][key]
        assert workspace.state.repo.get_song_library_entry(lib["id"]) == lib
        assert all(_digest(p) == d for p, d in sha.items())
        # The API must expose a baseline distinct from any committed B decision.
        detail = client.get(f"/api/v3/covers/{before['id']}").json()["cover"]
        assert isinstance(detail.get("direct_score"), dict)


@pytest.mark.parametrize("status", ["queued", "running", "ready_a", "cancelled"])
def test_nonterminal_and_cancelled_guard_has_no_side_effect(workspace, tmp_path, monkeypatch, status):
    seed = _seed(workspace, tmp_path, status=status)
    calls = _dispatch(workspace, monkeypatch, _score())
    before = _state(workspace, seed)
    with TestClient(workspace) as client:
        r = _align(client, seed.cover)
        assert r.status_code == 409, r.text
    assert not calls and _state(workspace, seed) == before


@pytest.mark.parametrize("case", ["missing_dry", "legacy_unbound_decision"])
def test_no_dry_or_legacy_choice_without_score_cannot_be_remapped(workspace, tmp_path, monkeypatch, case):
    seed = _seed(workspace, tmp_path, have_dry=case != "missing_dry",
                 decisions={"phrases": {"legacy": {"choice": "B"}}} if case == "legacy_unbound_decision" else {})
    calls = _dispatch(workspace, monkeypatch, _score())
    before = _state(workspace, seed)
    with TestClient(workspace) as client:
        r = _align(client, seed.cover)
        assert r.status_code == 422, r.text
    assert not calls and _state(workspace, seed) == before


@pytest.mark.parametrize("result", [{}, RuntimeError("synthetic worker failure")])
def test_worker_failure_or_empty_score_leaves_database_and_audio_unchanged(workspace, tmp_path, monkeypatch, result):
    seed = _seed(workspace, tmp_path)
    _dispatch(workspace, monkeypatch, result)
    before = _state(workspace, seed)
    digest = _digest(seed.a)
    with TestClient(workspace) as client:
        r = _align(client, seed.cover)
        assert r.status_code == 422, r.text
    assert _state(workspace, seed) == before and _digest(seed.a) == digest


def test_explicit_blank_text_requests_local_asr_without_confirming_words(workspace, tmp_path, monkeypatch):
    seed = _seed(workspace, tmp_path)
    calls = _dispatch(workspace, monkeypatch, _score(_phrase("asr", 1.0, 1.8, "估测", source="asr")))
    with TestClient(workspace) as client:
        assert client.post(f"/api/v3/covers/{seed.cover['id']}/lyrics_align", json={"lyrics_text": "test"}).status_code == 422
        assert calls == []
        r = _align(client, seed.cover, "")
        assert r.status_code == 200, r.text
        assert calls[0][1]["lyrics_text"] == ""
        _, project = _state(workspace, seed)
        assert not project["score"]["phrases"][0]["lyrics_confirmed"]
        assert _lyrics(client, seed.cover).status_code == 422


def test_concurrent_update_during_worker_rejects_stale_result(workspace, tmp_path, monkeypatch):
    seed = _seed(workspace, tmp_path, _score(_phrase("old", 0.2, 1.0)))
    repo = workspace.state.repo
    concurrent = _score(_phrase("old", 0.2, 1.0, "保留", source="confirmed"))

    def intervene():
        # Simulate another editor saving while the model computes its proposal.
        repo.update_v3_cover(seed.cover["id"], expected_version=seed.cover["version"],
                            bump_version=True, project_score=concurrent)

    _dispatch(workspace, monkeypatch, _score(_phrase("new", 0.2, 1.0, "替换", source="provided")),
              on_transcribe=intervene)
    with TestClient(workspace) as client:
        r = _align(client, seed.cover, "替换")
        assert r.status_code == 409, r.text
        row, project = _state(workspace, seed)
        assert row["version"] == seed.cover["version"] + 1
        assert project["score"] == concurrent
        assert row["artifacts"] == seed.cover["artifacts"]


def test_a_b_and_committed_lrc_versions_are_not_conflated(workspace, tmp_path):
    original = _phrase("one", 0.25, 1.0, "原字", source="confirmed")
    accepted = _phrase("one", 0.25, 1.0, "已改", source="confirmed")
    accepted["lyric_modified"] = True
    awaiting = _phrase("one", 0.25, 1.0, "预览", source="confirmed")
    # Legacy edited phase with no trusted original A snapshot.
    legacy = _phrase("legacy", 1.5, 2.3, "旧改", source="confirmed")
    legacy["lyric_modified"] = True
    extra = {
        "direct_phrase_scores": {"one": original},
        "candidate_takes": {"one": {"accepted": {"score_snapshot": accepted}, "pending": {"score_snapshot": awaiting}}},
        "preview_takes": {"one": "pending"},
    }
    decisions = {"phrases": {"one": {"choice": "B", "take_id": "accepted"}, "legacy": {"choice": "B"}}}
    seed = _seed(workspace, tmp_path, _score(accepted, legacy), decisions=decisions, extra_artifacts=extra)
    with TestClient(workspace) as client:
        cover = client.get(f"/api/v3/covers/{seed.cover['id']}").json()["cover"]
        direct = cover["direct_score"]["phrases"]
        assert direct[0]["new_lyrics"] == "原字"
        assert not direct[1].get("lyrics_confirmed")
        assert "旧改" not in str(direct[1].get("new_lyrics", ""))
        result = _lyrics(client, seed.cover)
        assert result.status_code == 200, result.text
        assert "[00:00.25]已改" in result.text
        assert "原字" not in result.text and "预览" not in result.text and "旧改" not in result.text


@pytest.mark.parametrize("source", ["empty", "local", "library"])
def test_direct_only_task_runs_phrase_stage_if_lyrics_or_library_score_supplied(workspace, tmp_path, monkeypatch, source):
    synthetic = _wave(tmp_path / "input_dry.wav")
    score = _score(_phrase("one", 0.0, 0.8, "样本", source="provided"))
    orch = workspace.state.v3_orchestrator
    repo = workspace.state.repo
    stages = []

    def fake_stage(stage, cover, _progress):
        stages.append(stage)
        if stage == "prepare":
            return {"output_path": str(synthetic), "artifacts": {"lead_dry": str(synthetic)}}
        if stage == "base_convert":
            return {"output_path": str(synthetic), "artifacts": {"direct_vocal_a": str(synthetic)}}
        if stage == "phrase_check":
            if source == "library":
                assert repo.get_project(cover["project_id"])["score"]["phrases"][0]["new_lyrics"] == "样本"
            else:
                assert cover["lyrics_text"] == "样本"
            return {"output_path": str(synthetic), "project_score": score, "diagnostics": []}
        if stage == "local_refine":
            pytest.fail("Direct-only task performed local resinging")
        return {"output_path": str(synthetic)}

    monkeypatch.setattr(orch, "_stage_runner", fake_stage)
    with TestClient(workspace) as client:
        if source == "library":
            res = client.post("/api/v3/library", json={"title": "测试曲库", "source_origin": "local_authorized",
                                                       "license_note": "synthetic", "lead_dry_path": str(synthetic),
                                                       "score": score})
            assert res.status_code == 200, res.text
            res = client.post(f"/api/v3/library/{res.json()['song']['id']}/create_cover", json={"auto_refine": False})
        else:
            res = client.post("/api/v3/covers", json={"source_audio_path": str(synthetic), "input_mode": "dry_vocal",
                                                       "auto_refine": False, "lyrics_text": "样本" if source == "local" else ""})
        assert res.status_code == 200, res.text
        cid = res.json()["cover"]["id"]
        assert orch.wait_until_idle(timeout=5)
        cov = client.get(f"/api/v3/covers/{cid}").json()["cover"]
        assert cov["status"] == "completed", cov.get("error")
        assert "local_refine" not in stages
        assert ("phrase_check" in stages) == (source != "empty")
        assert cov["stages"]["local_refine"]["status"] == "skipped"
        if source == "empty":
            assert cov["stages"]["phrase_check"]["status"] == "skipped"
        else:
            assert cov["score"]["phrases"][0]["new_lyrics"] == "样本"


@pytest.mark.parametrize("race", ["v2_project_only", "same_version_status"])
def test_alignment_transaction_rechecks_linked_score_and_task_status(workspace, tmp_path, monkeypatch, race):
    initial = _score(_phrase("one", 0.2, 1.0))
    seed = _seed(workspace, tmp_path, initial)
    repo = workspace.state.repo
    competing = _score(_phrase("one", 0.2, 1.0, "另存", source="confirmed"))

    # The V2 Workbench writes the project score without necessarily bumping
    # the V3 cover version. Status changes may also keep the existing version.
    # Freeze timestamps so the test can't pass via a fortuitous clock tick.
    import app.db.repo as dbrepo
    monkeypatch.setattr(dbrepo, "utc_now", lambda: seed.cover["updated_at"])

    def intervene():
        if race == "v2_project_only":
            repo.update_project(seed.pid, score=competing)
        else:
            repo.update_v3_cover(seed.cover["id"], status="running")

    _dispatch(workspace, monkeypatch, _score(_phrase("replacement", 0.2, 1.0, "冲突", source="provided")),
              on_transcribe=intervene)
    with TestClient(workspace) as client:
        r = _align(client, seed.cover, "冲突")
        assert r.status_code == 409, r.text
    row, project = _state(workspace, seed)
    assert row["version"] == seed.cover["version"]
    assert row["artifacts"] == seed.cover["artifacts"]
    assert row["status"] == ("running" if race == "same_version_status" else seed.cover["status"])
    assert project["score"] == (competing if race == "v2_project_only" else initial)


@pytest.mark.parametrize("decisions", [{}, {"phrases": {"legacy_pending": {"choice": "A"}}}])
def test_legacy_pending_or_kept_a_without_original_snapshot_cannot_export_preview_text(workspace, tmp_path, decisions):
    # Some old score records persisted pending edited text alongside original A
    # audio but predated the per-phrase direct A snapshot. It is not evidence
    # that the pending words are what actually plays in A.
    phrase = _phrase("legacy_pending", 0.1, 0.9, "新词", source="confirmed")
    phrase["orig_lyrics"] = "原字"
    phrase["lyric_modified"] = True
    extra = {"candidate_manifest": {"legacy_pending": {"phrase_id": "legacy_pending",
                                                       "score_snapshot": phrase}}}
    seed = _seed(workspace, tmp_path, _score(phrase), decisions=decisions, extra_artifacts=extra)
    with TestClient(workspace) as client:
        view = client.get(f"/api/v3/covers/{seed.cover['id']}").json()["cover"]
        assert view["direct_score"]["phrases"][0]["lyrics_confirmed"] is False
        r = _lyrics(client, seed.cover)
        assert r.status_code == 422, r.text
        assert "新词" not in r.text
