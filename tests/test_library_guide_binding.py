"""Library P1: never pair committed new words with an old pre-RVC guide."""
from urllib.parse import urlsplit
import shutil

import pytest
from fastapi.testclient import TestClient

from test_pr3_review_attempt_history import chromium
from test_v31_take_versions import _setup_two_take_app, _sha256, _write_wav, _tone


@pytest.fixture
def source(tmp_path, monkeypatch):
    app, pid, lead, _b, _digest = _setup_two_take_app(tmp_path, monkeypatch)
    with TestClient(app) as c:
        cov = c.post("/api/v3/covers", json={"source_audio_path": str(lead), "auto_refine": True}).json()["cover"]
        assert app.state.v3_orchestrator.wait_until_idle(5)
        yield app, c, cov["id"], pid, lead


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def _blocked(response):
    assert response.status_code == 422, response.text
    assert "导唱" in response.json()["detail"]


def _draft_and_adopt(c, cid, pid, *, adopt=True):
    url = "/api/v3/covers/" + cid
    take = _ok(c.post(url + "/resing_phrase", json={
        "phrase_id": pid, "action": "resing_midi", "new_lyrics": "夏雨",
    }))["take_id"]
    if adopt:
        _ok(c.post(url + "/decisions", json={"phrase_id": pid, "choice": "B", "take_id": take}))
    return take


def _legacy_row(app, c, cid, lead):
    """Exact pre-fix storage fields, not a fabricated v2 'trusted' marker."""
    cov = _ok(c.get("/api/v3/covers/" + cid))["cover"]
    score = cov["score"]
    phrase = score["phrases"][0]
    return app.state.repo.create_song_library_entry(
        title="legacy", source_cover_id=cid, score=score, lead_dry_path=str(lead),
        file_digests={"lead_dry_path": {"sha256": _sha256(lead)}},
        confirmed_lyrics=[{
            "phrase_id": phrase["id"], "start": phrase["start"], "end": phrase["end"],
            "text": phrase.get("new_lyrics") or phrase.get("orig_lyrics") or "",
            "lyrics_source": phrase.get("lyrics_source") or "",
            "lyrics_confirmed": bool(phrase.get("lyrics_confirmed")),
        }],
    )["id"]


def test_committed_score_not_preview_and_safe_versions_do_not_depend_on_source(source, monkeypatch, tmp_path):
    app, c, cid, pid, lead = source
    save_url = "/api/v3/library/from_cover/" + cid
    take = _draft_and_adopt(c, cid, pid, adopt=False)
    saved = _ok(c.post(save_url, json={}))["song"]
    assert saved["current_version"]["confirmed_lyrics"][0]["text"] == "春风"
    lib = "/api/v3/library/" + saved["id"]
    _ok(c.post("/api/v3/covers/" + cid + "/decisions", json={"phrase_id": pid, "choice": "B", "take_id": take}))
    _blocked(c.post(save_url, json={}))
    # Even if original project changes or disappears, a verified prior snapshot remains valid.
    real_get = app.state.repo.get_v3_cover
    monkeypatch.setattr(app.state.repo, "get_v3_cover", lambda i: None if i == cid else real_get(i))
    queued = []
    monkeypatch.setattr(app.state.v3_orchestrator, "enqueue_cover", queued.append)
    copy = tmp_path / "moved.wav"
    shutil.copyfile(lead, copy)
    _ok(c.post(lib + "/relocate", json={"files": {"lead_dry_path": str(copy)}}))
    r = _ok(c.post(lib + "/create_cover", json={}))["cover"]
    assert r["id"] in queued and r["score"]["phrases"][0]["orig_lyrics"] == "春风"
    assert not r["decisions"].get("phrases")
    _write_wav(copy, _tone(340, 2))
    _blocked(c.post(lib + "/create_cover", json={"allow_changed_files": True}))
    _ok(c.post(lib + "/relocate", json={"allow_modified": True, "files": {"lead_dry_path": str(copy)}}))
    _blocked(c.post(lib + "/create_cover", json={}))
    _ok(c.post(lib + "/rollback", json={"version": 1}))
    _ok(c.post(lib + "/create_cover", json={}))
    _blocked(c.post(lib + "/create_cover", json={"version": 3, "allow_changed_files": True}))
    assert len(queued) == 2 and len(_ok(c.get(lib))["song"]["voice_runs"]) == 2


def test_legacy_edited_row_never_authorizes_new_voice_job(source, monkeypatch):
    app, c, cid, pid, lead = source
    clean = _legacy_row(app, c, cid, lead)
    enqueued = []
    monkeypatch.setattr(app.state.v3_orchestrator, "enqueue_cover", enqueued.append)
    assert _ok(c.post(f"/api/v3/library/{clean}/create_cover", json={}))["cover"]["id"] in enqueued
    _draft_and_adopt(c, cid, pid)
    legacy = _legacy_row(app, c, cid, lead)
    url = "/api/v3/library/" + legacy
    sources_before = (len(app.state.repo.list_projects()), len(app.state.repo.list_v3_covers()))
    _blocked(c.post(url + "/create_cover", json={"allow_changed_files": True}))
    _ok(c.post(f"/api/v3/covers/{cid}/undo", json={}))
    _blocked(c.post(url + "/create_cover", json={}))
    monkeypatch.setattr(app.state.repo, "get_v3_cover", lambda i: None)
    _blocked(c.post(url + "/create_cover", json={}))
    assert not _ok(c.get(url))["song"]["voice_runs"] and len(enqueued) == 1
    assert sources_before == (len(app.state.repo.list_projects()), len(app.state.repo.list_v3_covers()))


def test_queued_worker_rechecks_copied_bytes_before_rvc(source, monkeypatch):
    app, c, cid, _pid, lead = source
    sid = _ok(c.post("/api/v3/library/from_cover/" + cid, json={}))["song"]["id"]
    orch = app.state.v3_orchestrator
    monkeypatch.setattr(orch, "enqueue_cover", lambda _cid: None)
    cov = _ok(c.post(f"/api/v3/library/{sid}/create_cover", json={}))["cover"]
    _write_wav(lead, _tone(489, 2))  # File replaced after synchronous validation, before worker copy.
    prepare = orch._default_stage_runner("prepare", cov, lambda *_: None)
    cov["artifacts"].update(prepare["artifacts"])
    monkeypatch.setattr(orch, "_dispatch_worker_stage", lambda **_: pytest.fail("RVC must not run"))
    with pytest.raises(ValueError, match="导唱"):
        orch._default_stage_runner("base_convert", cov, lambda *_: None)


def test_home_reports_blocked_save_and_reuse(chromium, source, monkeypatch):
    app, c, cid, pid, lead = source
    ckpt = lead.with_name("fixture.pth")
    ckpt.write_bytes(b"synthetic model")
    app.state.repo.create_model(name="新音色", checkpoint_path=str(ckpt), sample_rate=48000)
    _draft_and_adopt(c, cid, pid)
    sid = _legacy_row(app, c, cid, lead)
    monkeypatch.setattr(app.state.v3_orchestrator, "enqueue_cover", lambda _: pytest.fail("unexpected queue"))
    with chromium.new_context() as ctx:
        statuses = {}
        def serve(route):
            req = route.request
            url = urlsplit(req.url)
            assert url.hostname == "127.0.0.1"
            headers = {k: v for k, v in req.headers.items() if k in ("range", "content-type")}
            res = c.request(req.method, url.path + ("?" + url.query if url.query else ""),
                            content=req.post_data, headers=headers)
            if req.method == "POST":
                statuses[url.path] = res.status_code
            route.fulfill(status=res.status_code, body=res.content, headers={
                k: v for k, v in res.headers.items() if k in ("content-type", "accept-ranges", "content-range")})
        ctx.route("**/*", serve)
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda exc: errors.append(str(exc)))
        pg.goto("http://127.0.0.1/#/")
        pg.get_by_role("button", name="更多操作").click(timeout=10000)
        pg.get_by_role("menuitem", name="存入本地精修曲库").click()
        pg.get_by_text("存入本地曲库失败：", exact=False).filter(has_text="导唱").wait_for(timeout=8000)
        pg.get_by_role("button", name="用当前模型翻唱").click()
        pg.get_by_text("曲库复用失败：", exact=False).filter(has_text="导唱").wait_for(timeout=8000)
        assert statuses[f"/api/v3/library/from_cover/{cid}"] == statuses[f"/api/v3/library/{sid}/create_cover"] == 422
        assert not errors


def test_adopted_unedited_take_reuses_original_guide_not_previous_voice(source, monkeypatch):
    app, c, cid, pid, lead = source
    url = f"/api/v3/covers/{cid}"
    take = _ok(c.post(url + "/resing_phrase", json={"phrase_id": pid, "action": "resing_f0"}))["take_id"]
    _ok(c.post(url + "/decisions", json={"phrase_id": pid, "choice": "B", "take_id": take}))
    sid = _ok(c.post("/api/v3/library/from_cover/" + cid, json={}))["song"]["id"]
    monkeypatch.setattr(app.state.v3_orchestrator, "enqueue_cover", lambda _: None)
    cov = _ok(c.post(f"/api/v3/library/{sid}/create_cover", json={}))["cover"]
    assert cov["source_audio_path"] == str(lead) and cov["artifacts"]["library_input_sha256"] == _sha256(lead)
    assert not cov["decisions"].get("phrases") and "candidate_takes" not in cov["artifacts"]
