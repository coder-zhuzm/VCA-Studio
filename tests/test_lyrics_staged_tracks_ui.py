"""Independent browser interactions with synthetic lyrics and local mocked endpoints."""
from __future__ import annotations

import mimetypes
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from test_yaohud_lyrics_ui import browser  # reuse Chromium/dist availability fixture

DIST = Path(__file__).resolve().parents[1] / "web" / "dist"
MATCHED = "[00:00.00]甲样本\n[00:01.00]丁样本"
LOCAL = "[00:00.50]乙本地样本"


@pytest.fixture
def home(browser):
    with browser.new_context(reduced_motion="reduce") as context:
        state = dict(offline=False, matches=[], uploads=[], covers=[], events=[], errors=[], match_status="matched")
        model = {"id": "test-model", "name": "合成模型", "sample_rate": 48000, "is_default": True}
        completed = {"id": "done-test", "title": "已完成样本", "status": "completed_direct_only",
                     "progress": 100, "current_stage": "completed", "input_mode": "full_song",
                     "artifacts": {}, "playable_a": True, "stages": {}, "auto_refine": False,
                     "created_at": "2026-01-01T00:00:00Z", "diagnostics": [], "decisions": {}}
        def route_req(route):
            parsed = urlsplit(route.request.url)
            assert parsed.hostname == "127.0.0.1"
            path = parsed.path
            method = route.request.method
            if path == "/" or path.startswith("/assets/"):
                asset = DIST / (path.lstrip("/") or "index.html")
                return route.fulfill(body=asset.read_bytes(), content_type=mimetypes.guess_type(asset)[0])
            data = {"ok": True}
            if path == "/api/settings":
                data["settings"] = {"has_yaohud_key": True, "offline_mode": state["offline"],
                                    "yaohud_key_preview": "已配置"}
            elif path == "/api/v3/offline_status":
                data.update(offline_mode=state["offline"], tiers={}, resources=[])
            elif path == "/api/v3/covers/upload":
                n = len(state["uploads"])
                entry = {"filename": ["测试甲.wav", "测试乙.wav"][n],
                         "path": f"C:/private/folder/audio-{n}.wav",
                         "detection": {"duration_sec": [86, 124][n], "sample_rate": 48000},
                         "peaks": {"peaks": []}}
                if state.get("embedded_tags"):
                    entry["metadata"] = {"title": f"标签标题{n}", "artist": f"标签歌手{n}"}
                state["uploads"].append(entry)
                data.update(entry)
            elif path == "/api/lyrics/match":
                assert method == "POST"
                assert parsed.query == ""
                payload = route.request.post_data_json
                state["matches"].append(payload)
                candidate = {"mid": "id/synthetic:01", "n": 1, "title": payload["title"],
                             "singer": payload.get("artist", ""), "album": "合成专辑", "source": "kw",
                             "duration": payload.get("duration"), "match_reasons": ["歌名一致", "歌手一致", "时长一致"]}
                data.update(status=state["match_status"], reason="本地合成验证", songs=[candidate])
                if state["match_status"] == "matched":
                    data.update(selected=candidate, lyrics={"mid": candidate["mid"], "source": candidate["source"],
                                                           "line_count": 2, "lrc_text": MATCHED})
            elif path == "/api/lyrics/fetch":
                data.update(mid="id/synthetic:01", source="kw", line_count=2, lrc_text=MATCHED)
            elif path == "/api/v3/covers" and method == "POST":
                body = route.request.post_data_json
                if state.get("fail_second") and body["source_audio_path"].endswith("audio-1.wav"):
                    return route.fulfill(status=500, json={"detail": "合成失败"})
                state["covers"].append(body)
                data["cover"] = {**completed, **body, "id": f"task-{len(state['covers'])}", "title": "入队样本", "status": "queued"}
            elif path == "/api/v3/covers" and method == "GET":
                data["covers"] = [completed] if state.get("completed") else []
            elif path == "/api/v3/covers/done-test":
                data["cover"] = completed
            elif path == "/api/models":
                data["models"] = [model]
            elif path == "/api/v3/library":
                data.update(library_enabled=True, songs=[])
            if path.startswith("/api/lyrics/"):
                state["events"].append((path, method))
            if path == "/api/lyrics/match" and state.get("hold_match"):
                state["held_match"] = (route, data)
                return
            route.fulfill(json=data)

        context.route("**/*", route_req)
        if hasattr(context, "route_web_socket"):
            context.route_web_socket("**/*", lambda _ws: None)
        page = context.new_page()
        page.on("pageerror", lambda e: state["errors"].append(str(e)))
        yield page, state
        assert state["errors"] == []


def stage(page, names=("测试甲.wav", "测试乙.wav")):
    page.locator('input[type=file][multiple]').first.set_input_files([
        {"name": name, "mimeType": "audio/wav", "buffer": b"SYNTHETIC"} for name in names
    ])
    page.get_by_text("测试甲.wav", exact=True).wait_for()


def test_each_track_matches_explicitly_and_keeps_its_own_lyrics(home):
    page, state = home
    page.goto("http://127.0.0.1/#/")
    stage(page)
    page.get_by_role("button", name="逐首歌词（0/2）").click()
    editor = page.get_by_role("textbox", name="当前歌曲歌词")
    editor.fill("原始校对甲")
    page.get_by_role("button", name="在线搜词", exact=True).click()
    page.get_by_role("textbox", name="歌名", exact=True).fill("甲版本")
    page.get_by_role("textbox", name="歌手", exact=True).fill("甲歌手")
    assert state["events"] == []
    page.get_by_role("button", name="自动匹配歌词", exact=True).click()
    preview = page.get_by_label("歌词预览")
    preview.wait_for()
    assert MATCHED == preview.locator("pre").inner_text()
    assert "高匹配建议" in preview.inner_text()
    assert editor.input_value() == "原始校对甲"
    assert state["matches"] == [{"title": "甲版本", "artist": "甲歌手", "duration": 86,
                                 "source": "auto", "allow_online": True}]
    page.get_by_role("button", name="替换现有歌词", exact=True).click()
    assert editor.input_value() == MATCHED

    page.get_by_role("button", name="编辑第 2 首歌词：测试乙.wav").click()
    assert editor.input_value() == ""
    page.get_by_role("button", name="在线搜词", exact=True).click()
    assert page.get_by_role("textbox", name="歌名", exact=True).input_value() == "测试乙"
    assert page.get_by_role("textbox", name="歌手", exact=True).input_value() == ""
    page.get_by_label("选择本地歌词文件").set_input_files(
        {"name": "乙.lrc", "mimeType": "text/plain", "buffer": LOCAL.encode()})
    preview.wait_for()
    assert editor.input_value() == ""
    page.get_by_role("button", name="使用这份歌词", exact=True).click()
    assert editor.input_value() == LOCAL

    page.get_by_role("button", name="编辑第 1 首歌词：测试甲.wav").click()
    assert editor.input_value() == MATCHED
    page.get_by_role("button", name="在线搜词", exact=True).click()
    assert page.get_by_role("textbox", name="歌名", exact=True).input_value() == "甲版本"
    assert page.get_by_role("textbox", name="歌手", exact=True).input_value() == "甲歌手"
    assert state["events"] == [("/api/lyrics/match", "POST")]
    page.get_by_role("button", name="加入队列", exact=True).click()
    page.get_by_text("已将 2 首歌曲加入本地队列", exact=True).wait_for()
    assert len(state["covers"]) == 2
    assert [(r["source_audio_path"], r["lyrics_text"]) for r in state["covers"]] == [
        ("C:/private/folder/audio-0.wav", MATCHED), ("C:/private/folder/audio-1.wav", LOCAL)]


@pytest.mark.parametrize("offline", [False, True])
def test_preimport_draft_and_uncertain_match_do_not_leak_or_overwrite(home, offline):
    page, state = home
    state["offline"] = offline
    state["match_status"] = "needs_review"
    page.goto("http://127.0.0.1/#/")
    page.get_by_role("button", name="添加歌词").click()
    editor = page.get_by_role("textbox", name="当前歌曲歌词")
    editor.fill("先录入的人工稿")
    stage(page)
    assert editor.input_value() == "先录入的人工稿"
    match = page.get_by_role("button", name="自动匹配歌词")
    if offline:
        assert match.is_disabled()
    else:
        match.click()
        page.get_by_text("需要核对：", exact=False).wait_for()
        assert page.get_by_label("歌词预览").count() == 0
        assert editor.input_value() == "先录入的人工稿"
        assert state["matches"] == [{"title": "测试甲", "duration": 86, "source": "auto", "allow_online": True}]
    page.get_by_role("button", name="编辑第 2 首歌词：测试乙.wav").click()
    assert editor.input_value() == ""
    assert page.get_by_role("button", name="预览歌词", exact=True).count() == 0
    editor.fill("乙人工稿")
    page.get_by_role("button", name="编辑第 1 首歌词：测试甲.wav").click()
    assert editor.input_value() == "先录入的人工稿"
    if offline:
        assert state["events"] == []


def test_completed_rows_have_visible_lyrics_review_action(home):
    page, state = home
    state["completed"] = True
    page.goto("http://127.0.0.1/#/")
    action = page.get_by_role("button", name="试听/歌词")
    action.wait_for()
    assert page.get_by_role("link", name="导出 WAV").is_visible()
    action.click()
    assert page.url.endswith("#/review/done-test")

def test_late_match_cannot_write_or_show_preview_on_another_track(home):
    page, state = home
    state["hold_match"] = True
    page.goto("http://127.0.0.1/#/")
    stage(page)
    page.get_by_role("button", name="逐首歌词（0/2）").click()
    editor = page.get_by_role("textbox", name="当前歌曲歌词")
    editor.fill("甲稿")
    page.get_by_role("button", name="自动匹配歌词").click()
    page.get_by_text("查询中…", exact=True).wait_for()
    page.get_by_role("button", name="编辑第 2 首歌词：测试乙.wav").click()
    editor.fill("乙稿")
    # Release the response from the first track after switching. Its handler
    # must have been canceled, and cannot render a preview for the second.
    route, data = state["held_match"]
    try:
        route.fulfill(json=data)
    except Exception as err:
        # Chromium may already have destroyed the canceled request.
        assert any(part in str(err).lower() for part in ("canceled", "cancelled", "aborted", "invalid interception", "target closed"))
    page.get_by_role("button", name="在线搜词", exact=True).click()
    assert page.get_by_label("歌词预览").count() == 0
    assert editor.input_value() == "乙稿"
    page.get_by_role("button", name="编辑第 1 首歌词：测试甲.wav").click()
    assert editor.input_value() == "甲稿"
    assert page.get_by_label("歌词预览").count() == 0
    assert len(state["matches"]) == 1

def test_embedded_tags_are_prefill_for_explicit_one_click_match(home):
    page, state = home
    state["embedded_tags"] = True
    page.goto("http://127.0.0.1/#/")
    stage(page, names=("测试甲.wav",))
    page.get_by_role("button", name="添加歌词").click()
    page.get_by_text("匹配条件：标签标题0 · 标签歌手0", exact=False).wait_for()
    assert not state["matches"]
    page.get_by_role("button", name="自动匹配歌词").click()
    page.get_by_label("歌词预览").wait_for()
    assert page.get_by_role("textbox", name="当前歌曲歌词").input_value() == ""
    assert state["matches"] == [{"title": "标签标题0", "artist": "标签歌手0", "duration": 86,
                                 "source": "auto", "allow_online": True}]

def test_partial_enqueue_success_does_not_leave_sent_lyrics_editable(home):
    page, state = home
    state["fail_second"] = True
    page.goto("http://127.0.0.1/#/")
    stage(page)
    page.get_by_role("button", name="逐首歌词（0/2）").click()
    editor = page.get_by_role("textbox", name="当前歌曲歌词")
    editor.fill("已发送甲稿")
    page.get_by_role("button", name="编辑第 2 首歌词：测试乙.wav").click()
    editor.fill("保留乙稿")
    page.get_by_role("button", name="加入队列", exact=True).click()
    page.get_by_text("已成功入队 1 首", exact=False).wait_for()
    assert editor.input_value() == "保留乙稿"
    assert page.get_by_role("button", name="编辑第 1 首歌词：测试甲.wav").count() == 0
    editor.fill("更新乙稿")
    state["fail_second"] = False
    page.get_by_role("button", name="加入队列", exact=True).click()
    page.get_by_text("已加入本地队列，可继续投歌或查看进度", exact=True).wait_for()
    assert [(body["source_audio_path"], body["lyrics_text"]) for body in state["covers"]] == [
        ("C:/private/folder/audio-0.wav", "已发送甲稿"),
        ("C:/private/folder/audio-1.wav", "更新乙稿")
    ]
