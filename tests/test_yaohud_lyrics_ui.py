"""Real V2/V3 React pages in Chromium; no credentials, external requests or real songs."""
from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

DIST = Path(__file__).resolve().parents[1] / "web" / "dist"
SYNTHETIC = "[00:00.20]回归样本甲\n[00:01.40]回归样本乙"
LOCAL = "[00:00.02]本地样本"


@pytest.fixture(scope="module")
def browser():
    if not (DIST / "index.html").is_file():
        pytest.skip("build web/dist first (npm run build)")
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as driver:
        try:
            instance = driver.chromium.launch(executable_path=os.environ.get("VCA_TEST_CHROMIUM"))
        except pw.Error as err:
            if "Executable doesn't exist" in str(err):
                pytest.skip("install Chromium with python -m playwright install chromium")
            raise
        with instance:
            yield instance


@pytest.fixture
def workspace(browser):
    with browser.new_context(reduced_motion="reduce") as context:
        state = {"offline": False, "key": True, "log": [], "errors": []}
        project = {"id": "mock-project", "name": "空白工程", "score": {},
                   "mix_params": {}, "stems": {}, "source_audio_path": ""}
        def fixture(route):
            url = urlsplit(route.request.url)
            assert url.hostname == "127.0.0.1"
            p = url.path
            if p == "/" or p.startswith("/assets/"):
                asset = DIST / (p.lstrip("/") or "index.html")
                return route.fulfill(body=asset.read_bytes(), content_type=mimetypes.guess_type(asset)[0])
            params = parse_qs(url.query)
            if p.startswith("/api/lyrics/"):
                state["log"].append((p, params))
            data = {"ok": True}
            if p == "/api/settings":
                if route.request.method == "PUT":
                    assert url.query == ""
                    assert route.request.post_data_json == {"yaohud_api_key": "fixture-only"}
                    state["key"] = True
                data["settings"] = {"has_yaohud_key": state["key"], "offline_mode": state["offline"],
                                    "yaohud_key_preview": "已配置" if state["key"] else ""}
            elif p == "/api/v3/offline_status":
                data.update(offline_mode=state["offline"], tiers={}, resources=[])
            elif p == "/api/v3/covers/upload":
                data.update(path="C:/private/album/private-upload.wav", filename="测试录入.wav",
                            detection={"duration_sec": 66, "sample_rate": 48000}, peaks={"peaks": []})
            elif p == "/api/lyrics/search":
                data["songs"] = [{"n": 1, "mid": "opaque/a:1", "source": "kw", "title": "版本样本（Live）",
                                  "singer": "歌手样本", "album": "回归专辑", "duration": 66,
                                  "match_reasons": ["歌手一致"]}]
            elif p == "/api/lyrics/fetch":
                if state.get("fetch_status"):
                    return route.fulfill(status=state["fetch_status"], json={"detail": "do-not-echo-private-value"})
                data.update(mid="opaque/a:1", source="kw", lrc_text=SYNTHETIC, line_count=2)
            elif p == "/api/projects":
                data["projects"] = [project]
            elif p == "/api/projects/mock-project":
                data["project"] = project
            elif p == "/api/v3/covers":
                data["covers"] = []
            elif p == "/api/models":
                data["models"] = []
            elif p == "/api/jobs":
                data["jobs"] = []
            elif p == "/api/v3/library":
                data.update(library_enabled=True, songs=[])
            route.fulfill(json=data)
        context.route("**/*", fixture)
        if hasattr(context, "route_web_socket"):
            context.route_web_socket("**/*", lambda _ws: None)
        page = context.new_page()
        page.on("pageerror", lambda e: state["errors"].append(str(e)))
        yield page, state
        assert not state["errors"]


def open_lookup(page, version, stage=False):
    page.goto("http://127.0.0.1/#/" + ("workbench" if version == "V2" else ""))
    if version == "V3":
        if stage:
            page.locator('input[type=file][multiple]').first.set_input_files(
                {"name": "测试录入.wav", "mimeType": "audio/wav", "buffer": b"synthetic fixture"})
            page.get_by_text("测试录入.wav", exact=True).wait_for()
        page.get_by_role("button", name="添加歌词").click()
    else:
        page.get_by_text("2. 定调与翻唱模式", exact=True).click()
    page.get_by_role("button", name="在线搜词", exact=True).click()
    return page.locator("textarea:visible").first


@pytest.mark.parametrize("version", ["V2", "V3"])
def test_candidates_preview_before_replace(workspace, version):
    page, state = workspace
    editor = open_lookup(page, version, stage=version == "V3")
    assert state["log"] == []
    title = page.get_by_role("textbox", name="歌名", exact=True)
    if version == "V3":
        assert title.input_value() == "测试录入"
    title.fill("检索样本")
    page.get_by_role("textbox", name="歌手", exact=True).fill("歌手样本")
    page.get_by_label("歌词平台").select_option("kw")
    editor.fill("人工校对原稿")
    assert state["log"] == []
    page.get_by_role("button", name="搜索", exact=True).click()
    candidate = page.get_by_role("list", name="曲目候选").get_by_role("listitem")
    assert "版本样本（Live）" in candidate.inner_text()
    assert "酷我音乐 · 歌手样本 · 回归专辑 · 1:06" in candidate.inner_text()
    assert "歌手一致" in candidate.inner_text()
    expected = {"q": ["检索样本"], "artist": ["歌手样本"], "source": ["kw"]}
    if version == "V3":
        expected["duration"] = ["66"]
    assert state["log"] == [("/api/lyrics/search", expected)]
    candidate.get_by_role("button", name="预览歌词").click()
    page.get_by_label("歌词预览").wait_for()
    assert page.get_by_label("歌词预览").locator("pre").inner_text() == SYNTHETIC
    assert editor.input_value() == "人工校对原稿"
    page.get_by_role("button", name="取消", exact=True).click()
    assert editor.input_value() == "人工校对原稿"
    candidate.get_by_role("button", name="预览歌词").click()
    page.get_by_role("button", name="替换现有歌词", exact=True).click()
    assert editor.input_value() == SYNTHETIC
    assert state["log"][1:] == [("/api/lyrics/fetch", {"mid": ["opaque/a:1"], "source": ["kw"]})] * 2
    if version == "V3":
        # Cleared audio must not leave track A's accepted lyrics attached to track B.
        page.once("dialog", lambda dialog: dialog.dismiss())
        page.get_by_role("button", name="清空已选音频").click()
        assert editor.input_value() == SYNTHETIC
        page.once("dialog", lambda dialog: dialog.accept())
        page.get_by_role("button", name="清空已选音频").click()
        assert editor.input_value() == ""


@pytest.mark.parametrize("version", ["V2", "V3"])
def test_offline_local_only(workspace, version):
    page, state = workspace
    state["offline"] = True
    editor = open_lookup(page, version)
    editor.fill("原稿保留")
    page.get_by_role("textbox", name="歌名", exact=True).fill("不发送")
    assert page.get_by_role("button", name="搜索", exact=True).is_disabled()
    local_input = page.get_by_label("选择本地歌词文件")
    local_input.set_input_files({"name": "invalid.txt", "mimeType": "text/plain", "buffer": b"\xff\xff"})
    page.get_by_text("请将文件另存为 UTF-8", exact=False).wait_for()
    assert editor.input_value() == "原稿保留"
    local_input.set_input_files({"name": "自己写的.lrc", "mimeType": "text/plain", "buffer": LOCAL.encode()})
    page.get_by_label("歌词预览").wait_for()
    assert editor.input_value() == "原稿保留"
    page.get_by_role("button", name="替换现有歌词", exact=True).click()
    assert editor.input_value() == LOCAL
    assert not state["log"]


def test_explicit_local_key_save(workspace):
    page, state = workspace
    state["key"] = False
    open_lookup(page, "V3")
    page.get_by_text("妖狐 API 密钥 · 未配置", exact=True).click()
    page.get_by_label("妖狐 API 密钥", exact=True).fill("fixture-only")
    page.get_by_role("button", name="保存密钥").click()
    page.get_by_text("妖狐 API 密钥 · 已配置", exact=True).wait_for()
    assert not state["log"]
    assert "fixture-only" not in page.locator("body").inner_text()


@pytest.mark.parametrize("source", ["kg", "mg"])
def test_explicit_id_preview(workspace, source):
    page, state = workspace
    editor = open_lookup(page, "V3")
    editor.fill("保留人工输入")
    page.get_by_text("按已知曲目 ID 查词", exact=True).click()
    page.get_by_label("已知 ID 所属平台").select_option(source)
    track = page.get_by_role("textbox", name="已知曲目 ID")
    track.fill("https://invalid.example/track")
    assert page.get_by_role("button", name="按 ID 预览").is_disabled()
    track.fill("local_test-ID")
    assert not state["log"]
    page.get_by_role("button", name="按 ID 预览").click()
    page.get_by_label("歌词预览").wait_for()
    assert state["log"] == [("/api/lyrics/fetch", {"source": [source], "mid": ["local_test-ID"]})]
    assert editor.input_value() == "保留人工输入"

def test_rejects_stale_candidate_without_echoing_error_or_replacing_draft(workspace):
    page, state = workspace
    state["fetch_status"] = 409
    editor = open_lookup(page, "V3")
    editor.fill("保留当前输入")
    page.get_by_label("歌名", exact=True).fill("样本")
    page.get_by_role("button", name="搜索", exact=True).click()
    page.get_by_role("button", name="预览歌词").click()
    page.get_by_text("候选已过期或曲目版本已变化", exact=False).wait_for()
    assert page.get_by_role("button", name="预览歌词").count() == 0
    assert editor.input_value() == "保留当前输入"
    assert "do-not-echo-private-value" not in page.locator("body").inner_text()
