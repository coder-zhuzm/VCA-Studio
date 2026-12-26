"""PR #3: actual cover API payloads must render in the production review page.

The browser cases also run with: cd web && npm run build; then from repo root
python -m pytest -q tests/test_pr3_review_attempt_history.py (Python playwright
and Chromium required for those cases). The backend cases need neither.
"""
from __future__ import annotations

import json
import os
import wave
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from app import config
from app.server import create_app

FIRST, SECOND = "phr_1", "phr_2"
CASES = [
    ({}, ("", "")),
    ({FIRST: [{"status": "failed", "rejection_reason": "已解决的旧错误"},
              {"status": "accepted", "take_id": "ok", "rejection_reason": ""}]}, ("", "")),
    ({FIRST: [{"status": "failed", "rejection_reason": " 首句精修失败 "}],
      SECOND: [{"status": "skipped", "rejection_reason": "次句已跳过"}]}, ("首句精修失败", "次句已跳过")),
    ([{"phrase_id": FIRST, "accepted": True, "method": "clean_local"},
      {"phrase_id": SECOND, "accepted": False, "method": "rvc_retry", "rejection_reason": "旧版拒收"}],
     ("", "旧版拒收")),
]


@pytest.fixture(scope="module", params=CASES, ids=["empty", "success", "failure", "legacy-array"])
def reviewed(request, tmp_path_factory):
    history, expected = request.param
    root = tmp_path_factory.mktemp("review")
    source = root / "source.wav"
    with wave.open(str(source), "wb") as out:
        out.setparams((1, 2, 16000, 32000, "NONE", ""))
        out.writeframes(bytes(64000))
    ids = (FIRST, SECOND)
    phrases = [{"id": pid, "start": i, "end": i + 1, "orig_lyrics": f"回归样本{i}",
                "lyrics_source": "confirmed", "lyrics_confirmed": True, "notes": []}
               for i, pid in enumerate(ids)]
    diagnostics = [{"phrase_id": p["id"], "start": p["start"], "end": p["end"], "lyrics": p["orig_lyrics"],
                    "issue_type": "rvc_mumble", "flagged": True, "suggested_action": "rvc_retry"}
                   for p in phrases]

    def runner(stage, *_):
        if stage == "prepare":
            return {"output_path": str(source), "artifacts": {"lead_dry": str(source)}}
        if stage == "base_convert":
            return {"output_path": str(source), "artifacts": {"direct_vocal_a": str(source)}}
        if stage == "phrase_check":
            return {"project_score": {"phrases": phrases}, "diagnostics": diagnostics}
        if stage == "local_refine":
            return {"artifacts": {"auto_attempt_history": history}}
        return {}

    app = create_app(data_dir=root / "data", v3_stage_runner=runner, v3_auto_recover=False)
    with TestClient(app) as client:
        response = client.post("/api/v3/covers", json={"source_audio_path": str(source), "auto_refine": True})
        response.raise_for_status()
        cid = response.json()["cover"]["id"]
        assert app.state.v3_orchestrator.wait_until_idle(timeout=10)
        result = client.get(f"/api/v3/covers/{cid}")
        result.raise_for_status()
        cover = result.json()["cover"]
        assert cover["artifacts"]["auto_attempt_history"] == history
        yield app, client, cover, expected


def test_classify_real_api_history(reviewed):
    _, _, cover, expected = reviewed
    assert cover["review_buckets"]["pending_listen"] == [FIRST, SECOND]
    assert tuple(cover["phrase_review_meta"][pid]["rejection_reason"] for pid in (FIRST, SECOND)) == expected


def test_dispatch_groups_prior_history(reviewed, monkeypatch):
    app, _, cover, _ = reviewed
    captured = {}

    def dispatch(*, payload, **_):
        captured.update(payload)
        return {}  # even a worker without a newer history must preserve all old rows

    orchestrator = app.state.v3_orchestrator
    monkeypatch.setattr(orchestrator, "_dispatch_worker_stage", dispatch)
    out = orchestrator._default_stage_runner("local_refine", cover, lambda *_: None)
    raw = cover["artifacts"]["auto_attempt_history"]
    expected = raw if isinstance(raw, dict) else {pid: [r for r in raw if r["phrase_id"] == pid] for pid in (FIRST, SECOND)}
    assert captured["prior_attempt_history"] == expected
    assert out["artifacts"]["auto_attempt_history"] == expected


@pytest.fixture(scope="module")
def chromium():
    if not (config.DIST_DIR / "index.html").is_file():
        pytest.skip("build web/dist first (npm run build)")
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(executable_path=os.environ.get("VCA_TEST_CHROMIUM"))
        except pw.Error as err:
            if "Executable doesn't exist" in str(err):
                pytest.skip("install Chromium with python -m playwright install chromium")
            raise
        with browser:
            yield browser


@pytest.mark.parametrize("legacy_without_meta", [False, True], ids=["api", "history-fallback"])
def test_review_page_runtime(chromium, reviewed, legacy_without_meta):
    _, client, cover, expected = reviewed
    cid = cover["id"]
    url = f"/api/v3/covers/{cid}"
    with chromium.new_context() as context:
        # The built React application, audio and API all come from the actual
        # FastAPI TestClient; no JavaScript mock of the phrase-list code.
        def serve(route):
            parsed = urlsplit(route.request.url)
            assert parsed.hostname == "127.0.0.1"
            target = parsed.path + ("?" + parsed.query if parsed.query else "")
            response = client.get(target, headers={"range": route.request.headers["range"]}
                                  if "range" in route.request.headers else {})
            body = response.content
            if legacy_without_meta and parsed.path == url:
                old = response.json()
                old["cover"].pop("phrase_review_meta")
                body = json.dumps(old).encode()
            route.fulfill(status=response.status_code, body=body,
                          content_type=response.headers.get("content-type", "application/octet-stream"))

        context.route("**/*", serve)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(f"http://127.0.0.1/#/review/{cid}")
        for i, reason in enumerate(expected):
            row = page.get_by_role("button").filter(has_text=f"回归样本{i}")
            row.wait_for(state="visible", timeout=10000)
            text = row.inner_text()
            assert "已解决的旧错误" not in text
            assert not expected[1 - i] or expected[1 - i] not in text
            if reason:
                assert reason in text
        assert errors == []
