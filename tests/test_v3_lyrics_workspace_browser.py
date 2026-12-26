"""Real React review entry, mock transport responses and a locally generated silent WAV."""
from __future__ import annotations

import copy
import io
import mimetypes
import os
import wave
from pathlib import Path
from urllib.parse import urlsplit

import pytest

DIST = Path(__file__).resolve().parents[1] / "web" / "dist"


def phrase(pid: str, start: float, text: str, quality: bool = True) -> dict:
    return {
        "id": pid, "start": start, "end": start + 1, "orig_lyrics": text,
        "new_lyrics": text, "lyrics_confirmed": True, "lyrics_source": "confirmed",
        "lyric_alignment": {"status": "aligned" if quality else "needs_review",
                            "level": "word" if quality else "line", "confidence": "high" if quality else "low",
                            "words": [{"start": start + i*.5,"end": start+(i+1)*.5,"text": ch} for i,ch in enumerate(text)] if quality else []},
        "notes": [{"start": start + i * .5, "end": start + (i+1)*.5, "char": ch, "type": "lyric", "midi": 60}
                  for i, ch in enumerate(text)]
    }


@pytest.fixture(scope="module")
def chromium():
    if not (DIST / "index.html").is_file():
        pytest.skip("build web/dist first")
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as driver:
        try:
            browser = driver.chromium.launch(executable_path=os.environ.get("VCA_TEST_CHROMIUM"))
        except pw.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("install Chromium or set VCA_TEST_CHROMIUM")
            raise
        with browser:
            yield browser


@pytest.fixture
def review(chromium):
    p, q = phrase("first", 1, "甲乙"), phrase("last", 4, "丙丁", False)
    adopted, draft = copy.deepcopy(p), copy.deepcopy(p)
    adopted.update(new_lyrics="甲南", lyric_modified=True)
    draft.update(new_lyrics="甲北", lyric_modified=True)
    take = {"phrase_id":"first","action":"resing_f0","take_id":"pending","wav_path":"fixture",
            "start":1.5,"end":2,"bounded_edit":True,"audition":{"start":1.5,"end":2},
            "score_snapshot":draft,"lyrics_snapshot":{"new_lyrics":"甲北"}}
    cov = {"id":"local-ui","title":"合成测试","version":8,"status":"needs_review","playable_a":True,
           "artifacts":{"candidate_manifest":{"first":take},"preview_takes":{"first":"pending"},
                        "candidate_takes":{"first":{"pending":take, "old":dict(take, take_id="old",score_snapshot=adopted)}}},
           "score":{"phrases":[adopted,q]},"direct_score":{"phrases":[p,q]},
           "diagnostics":[{"phrase_id":"first","issue_type":"manual_resing","reason":"fixture","suggested_action":"resing_f0","flagged":True}],
           "decisions":{"phrases":{"first":{"choice":"B","take_id":"old"}}},
           "phrase_review_meta":{"first":{"candidate_playable":True,"bucket":"pending_listen"}}}
    audio = io.BytesIO()
    with wave.open(audio, "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed")); file.writeframes(bytes(6 * 16000 * 2))
    with chromium.new_context(reduced_motion="reduce", accept_downloads=True) as ctx:
        state = {"cover":cov,"align":[],"errors":[],"conflict":False}
        def serve(route):
            url=urlsplit(route.request.url); path=url.path
            assert url.hostname == "127.0.0.1"
            if path == "/" or path.startswith("/assets/"):
                f = DIST / (path.lstrip("/") or "index.html")
                return route.fulfill(body=f.read_bytes(),content_type=mimetypes.guess_type(f)[0])
            if "/audio/" in path:
                if path.endswith("/candidate") and state.get("broken"):
                    return route.fulfill(body=b"invalid silence fixture", content_type="audio/wav")
                wav=audio.getvalue()
                bounds=route.request.headers.get("range","").removeprefix("bytes=")
                start_s,_,end_s=bounds.partition("-")
                if start_s.isdigit():
                    start=int(start_s); end=min(len(wav)-1, int(end_s) if end_s.isdigit() else len(wav)-1)
                    return route.fulfill(status=206, body=wav[start:end+1], content_type="audio/wav",
                        headers={"Accept-Ranges":"bytes","Content-Range":f"bytes {start}-{end}/{len(wav)}"})
                return route.fulfill(body=wav,content_type="audio/wav",headers={"Accept-Ranges":"bytes"})
            data={"ok":True}
            if path == "/api/v3/covers": data["covers"]=[state["cover"]]
            elif path.endswith("/local-ui"): data["cover"]=state["cover"]
            elif path.endswith("/peaks"): data.update(peaks=[.2]*32,duration_sec=6)
            elif path.endswith("/lyrics_align"):
                state["align"].append(route.request.post_data_json)
                if state["conflict"]:
                    return route.fulfill(status=409,json={"detail":"fixture conflict"})
                state["cover"]["version"]+=1
                data["cover"]=state["cover"]
            elif path == "/api/settings": data["settings"]={"has_yaohud_key":False,"offline_mode":True}
            elif path == "/api/v3/offline_status": data.update(offline_mode=True,tiers={},resources=[])
            elif path == "/api/models": data["models"]=[]
            route.fulfill(json=data)
        ctx.route("**/*",serve)
        if hasattr(ctx,"route_web_socket"): ctx.route_web_socket("**/*",lambda _ws: None)
        page=ctx.new_page();page.set_default_timeout(5000);page.on("pageerror",lambda err: state["errors"].append(str(err)))
        def open_page():
            page.goto("http://127.0.0.1/#/review/local-ui")
            page.get_by_role("button",name="匹配或导入歌词").wait_for(timeout=15000)
        yield page,state,open_page
        assert not state["errors"]


def test_playback_follows_real_position_versions_and_gaps(review):
    page,_,open_page=review
    open_page()
    live=page.get_by_test_id("live-audition-lyrics")
    assert "间奏" in live.inner_text()
    assert "A 原词：甲乙" in page.get_by_test_id("phrase-direct-lyrics").inner_text()
    assert "甲北" in page.get_by_test_id("phrase-candidate-lyrics").inner_text()
    assert "甲南" in page.get_by_test_id("phrase-adopted-lyrics").inner_text()
    # Jump to a different phrase without replacing which phrase is selected for editing.
    page.get_by_role("option",name="0:04 丙丁 待校准").click()
    live.get_by_text("丙丁",exact=True).wait_for()
    assert "丙丁" in live.inner_text() and "A 直出" in live.inner_text()
    assert live.locator('[data-active=true]').count()==0
    assert "甲南" in page.get_by_test_id("phrase-adopted-lyrics").inner_text()
    # Paused timeline preview switches B only inside the local take window.
    a=page.locator('audio[src*="/direct_a"]')
    a.evaluate("(a)=>{a.currentTime=1.76;a.dispatchEvent(new Event('timeupdate'))}")
    live.get_by_text("甲北").wait_for()
    assert "B 候选" in live.inner_text() and live.locator('[data-active=true]').count()==0
    page.get_by_role("button",name="A 直接换声").click()
    live.get_by_text("乙",exact=True).wait_for()
    assert live.locator('[data-active=true]').inner_text()=="乙"
    live.get_by_role("button",name="跳到本句第1字：甲").click()
    assert abs(a.evaluate("a => a.currentTime")-1) < .02
    assert live.locator('[data-active=true]').inner_text()=="甲"


def test_note_picker_uses_adopted_cues_only(review):
    page,state,open_page=review
    p=state["cover"]["direct_score"]["phrases"][0]
    # A has one syllable spanning two notes, then another syllable.
    p["notes"]=[dict(start=1,end=1.25,char="甲",type="lyric",midi=60),
                dict(start=1.25,end=1.625,char="-",type="slur",midi=61),
                dict(start=1.625,end=2,char="乙",type="lyric",midi=62)]
    p["lyric_alignment"]["words"]=[{"text":"甲","start":1,"end":1.625},{"text":"乙","start":1.625,"end":2}]
    state["cover"]["decisions"]["phrases"]={}
    state["cover"]["score"]["phrases"][0]=copy.deepcopy(p)
    open_page(); page.get_by_role("button",name="改词",exact=True).click()
    page.get_by_role("button",name="选择第1字：甲").click()
    assert page.get_by_label("要重唱的歌词").input_value()=="甲"
    assert [i.input_value() for i in page.get_by_role("spinbutton").all()]==["1","1.625"]
    page.get_by_role("button",name="选择第2字：乙").click()
    assert page.get_by_label("要重唱的歌词").input_value()=="甲乙"
    assert [i.input_value() for i in page.get_by_role("spinbutton").all()]==["1","2"]
    assert not state["align"]


def test_legacy_edited_no_snapshot_never_shows_adopted_as_direct(review):
    page,state,open_page=review
    del state["cover"]["direct_score"]
    open_page()
    assert "未确认" in page.get_by_test_id("phrase-direct-lyrics").inner_text()
    assert "甲南" in page.get_by_test_id("phrase-adopted-lyrics").inner_text()
    page.get_by_role("button",name="改词",exact=True).click()
    assert not page.get_by_label("采用版选词").count()
    assert page.get_by_text("本句没有可靠的逐字时间",exact=False).is_visible()


def test_direct_only_align_confirm_and_conflict(review):
    page,state,open_page=review
    cov=state["cover"]
    for k in ["score","direct_score","phrase_review_meta"]: cov.pop(k,None)
    cov.update(artifacts={},decisions={},diagnostics=[],status="completed_direct_only")
    state["conflict"]=True
    open_page(); page.get_by_role("button",name="匹配或导入歌词").click()
    page.get_by_label("选择本地歌词文件").set_input_files({"name":"fixture.lrc","mimeType":"text/plain","buffer":"[00:01.2]测试".encode()})
    page.get_by_role("button",name="使用这份歌词").click()
    draft=page.get_by_label("整曲歌词草稿")
    assert draft.input_value()=="[00:01.2]测试" and not state["align"]
    page.get_by_role("button",name="确认补齐缺词并对齐").click()
    page.get_by_text("409 冲突",exact=False).wait_for()
    assert draft.input_value()=="[00:01.2]测试"
    assert state["align"]==[{"lyrics_text":"[00:01.2]测试","expected_version":8}]
    state["conflict"]=False
    draft.fill("")
    page.get_by_role("button",name="本地识词并对齐").click()
    page.get_by_text("已更新本地歌词对齐",exact=False).wait_for()
    assert state["align"][-1]=={"lyrics_text":"","expected_version":8}


@pytest.mark.parametrize("broken", [False, True], ids=["audible-B","decode-fallback-A"])
def test_actual_audio_selection_and_fallback(review, broken):
    page,state,open_page=review
    state["broken"]=broken
    # A wider phrase and B window keep assertions deterministic on a busy runner.
    cov=state["cover"]
    old=cov["artifacts"]["candidate_takes"]["first"]["old"]
    for phr in (cov["score"]["phrases"][0],cov["direct_score"]["phrases"][0],old["score_snapshot"]):
        phr["end"]=3.75
    take=cov["artifacts"]["candidate_manifest"]["first"]
    take.update(start=1,end=3.75,audition={"start":1,"end":3.75})
    take["score_snapshot"]["end"]=3.75
    open_page()
    page.get_by_role("option").first.click()
    # Switch to whole-song transport; real loopback silent WAV plays in the browser.
    page.get_by_role("button",name="整曲模式").click()
    live=page.get_by_test_id("live-audition-lyrics")
    if broken:
        live.get_by_text("正在听 · A 直出").wait_for()
        assert page.locator('audio[src*="/direct_a"]').evaluate("a => !a.paused && !a.muted")
        assert page.get_by_role("button",name="B 精修换声").is_disabled()
        assert "甲北" not in live.inner_text()
    else:
        live.get_by_text("正在听 · B 候选").wait_for()
        assert page.locator("audio[data-take-id=pending]").evaluate("b => !b.paused && !b.muted")
        assert "甲北" in live.inner_text()
        page.get_by_role("option",name="0:04 丙丁 待校准").click()
        live.get_by_text("正在听 · A 直出").wait_for()
        assert "丙丁" in live.inner_text()
        assert page.locator('audio[src*="/direct_a"]').evaluate("a => !a.paused && !a.muted")


def test_unverified_suggestion_only_prefills_after_click(review):
    page,state,open_page=review
    cov=state["cover"]
    p=cov["score"]["phrases"][0]
    p.update(new_lyrics="候选文本",orig_lyrics="候选文本",lyrics_source="unverified",lyrics_confirmed=False,
             lyric_modified=False,lyric_alignment={"status":"needs_review","source":"local_suggestion",
             "confidence":"low","level":"none"})
    cov["direct_score"]["phrases"][0]=copy.deepcopy(p)
    cov.update(artifacts={},decisions={})
    cov["phrase_review_meta"]["first"]={"bucket":"needs_lyrics","candidate_playable":False}
    open_page()
    page.get_by_role("button",name="补词",exact=True).click()
    assert page.get_by_label("要重唱的歌词").input_value()==""
    page.get_by_role("button",name="将建议词填入草稿").click()
    assert page.get_by_label("要重唱的歌词").input_value()=="候选文本"
    assert "建议待核" in page.get_by_test_id("phrase-direct-lyrics").inner_text() and not state["align"]


def test_does_not_invent_word_timing_from_notes_alone(review):
    page,state,open_page=review
    p=state["cover"]["direct_score"]["phrases"][0]
    del p["lyric_alignment"]["words"]
    state["cover"]["decisions"]["phrases"]={}
    state["cover"]["score"]["phrases"][0]=copy.deepcopy(p)
    open_page()
    page.get_by_role("option").first.click()
    live=page.get_by_test_id("live-audition-lyrics")
    live.get_by_text("仅逐句",exact=True).wait_for()
    assert live.locator("[data-active=true]").count()==0
    page.get_by_role("button",name="改词",exact=True).click()
    assert not page.get_by_label("采用版选词").count()
