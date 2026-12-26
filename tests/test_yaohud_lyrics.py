"""Synthetic-only contract, transport and route tests. No membership or live API needed."""
import io
import json
from email.message import Message

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from app.services import lyric_lookup as svc


def api(tmp_path):
    data = tmp_path / "app"
    return TestClient(create_app(data_dir=data, db_path=data / "db.sqlite3", v3_auto_recover=False))


@pytest.fixture
def mock_provider(monkeypatch):
    # Earlier worker offline tests leave a process-level override in this test process.
    # Isolate local integration fixtures; a separate test exercises the overriding guard.
    monkeypatch.delenv("VCA_OFFLINE_MODE", raising=False)
    def install(func):
        calls = []

        def request(path, key, **params):
            calls.append((path, params))
            assert key == "ZZ-fake-member-only-9182"
            return func(path, params)

        monkeypatch.setattr(svc, "_request", request)
        return calls
    return install


KEY = "ZZ-fake-member-only-9182"


def test_qqlrc_user_flow(tmp_path, mock_provider):
    def upstream(path, params):
        if params["type"] == "so":
            assert params == {"type": "so", "word": "铅笔旅行", "per_page": 10}
            return {"list": [
                {"songmid": "aaa", "songname": "铅笔旅行", "singer": "另一位", "interval": 65},
                {"songmid": "bbb", "songname": "铅笔旅行", "singer": "合成歌手",
                 "albumname": "素描", "interval": 100, "url": "https://invalid.test/unwanted.mp3"},
                {"songmid": "bbb", "songname": "铅笔旅行", "singer": "合成歌手"},
            ]}
        assert path == svc._QQ and params == {"type": "lrc", "mid": "bbb", "format": "json"}
        return {"lrc": "[ar:甲]\n[offset:250]\n[00:02.5][00:03.500]试音乙\n[00:02.50]试音乙\n[00:01.25]试音甲"}
    calls = mock_provider(upstream)
    client = api(tmp_path)
    assert client.put("/api/settings", json={"yaohud_api_key": KEY, "offline_mode": False}).status_code == 200
    res = client.get("/api/lyrics/search", params={"q": "铅笔旅行", "artist": "合成歌手", "duration": "101"})
    assert res.status_code == 200
    assert KEY not in res.text and "unwanted.mp3" not in res.text
    songs = res.json()["songs"]
    assert [s["mid"] for s in songs] == ["bbb", "aaa"]
    assert songs[0]["album"] == "素描" and songs[0]["duration"] == 100
    assert songs[0]["match_reasons"] == ["歌名一致", "歌手一致", "时长相差 1.0 秒"]
    assert len(calls) == 1  # Never retrieves or applies lyrics while ranking candidates.
    res = client.get("/api/lyrics/fetch", params={"mid": songs[0]["mid"], "source": songs[0]["source"]})
    obj = res.json()
    assert obj["line_count"] == 3
    assert obj["lrc_text"].splitlines() == ["[00:01.000]试音甲", "[00:02.250]试音乙", "[00:03.250]试音乙"]
    assert obj["lines"][0]["end_basis"] == "next_line"
    assert obj["lines"][-1]["end"] is None
    assert len(calls) == 2


@pytest.mark.parametrize("wanted", [svc._QQ_PLUS, svc._QQ_BASIC])
def test_qq_fallback_catalog_contract(wanted, mock_provider):
    def upstream(path, p):
        if path != wanted:
            raise svc.LookupError(502, "暂不可用")
        return {"songs": [{"mid": "abc2", "name": "新段", "singer": "独唱甲", "album": "新版本"}]}
    calls = mock_provider(upstream)
    assert svc.search_songs("新段", KEY)[0]["mid"] == "abc2"
    assert calls[-1][0] == wanted and "n" not in calls[-1][1]
    if wanted == svc._QQ_BASIC:
        assert "g" not in calls[-1][1]


def test_auto_empty_skips_redundant_platform_endpoints(mock_provider):
    calls = mock_provider(lambda path, p: ({"list": []} if path == svc._QQ else {"songs": []}))
    assert svc.search_songs("合成示例", KEY, source="auto") == []
    assert [x[0] for x in calls] == [svc._QQ, svc._WY, svc._KW]


@pytest.mark.parametrize("status", [401, 429, 504])
def test_auth_throttle_timeout_do_not_fan_out(status, mock_provider):
    def upstream(*_):
        raise svc.LookupError(status, "拒绝")
    calls = mock_provider(upstream)
    with pytest.raises(svc.LookupError) as err:
        svc.search_songs("歌", KEY, source="auto")
    assert err.value.status == status and len(calls) == 1


@pytest.mark.parametrize("endpoint", [svc._WY, svc._WY_VIP])
def test_wy_ordinal_selection_uses_metadata_never_link(endpoint, mock_provider):
    def upstream(path, p):
        if path != endpoint:
            raise svc.LookupError(502, "暂不可用")
        if "n" not in p:
            return {"songs": [{"n": 4, "name": "版本一", "singer": "甲", "album": "短集"}]}
        assert (p["msg"], p["n"]) == ("版本一", 4)
        return {"name": "版本一", "songname": "甲", "album": "短集", "lrctxt": "[00:02.3]测试行一",
                "url": "https://invalid.test/audio", "lrc": "https://invalid.test/lrc"}
    calls = mock_provider(upstream)
    item = svc.search_songs("版本一", KEY, source="wy")[0]
    assert item["mid"].startswith("pick:")
    res = svc.fetch_lrc(item["mid"], KEY, source="wy")
    assert res["lines"][0]["start"] == 2.3
    assert "invalid.test" not in str(res) and all(path in {svc._WY_VIP, svc._WY} for path, _ in calls)


def test_wy_changed_or_ambiguous_ordinals_fail_closed(mock_provider):
    mode = {"ambiguous": False}
    def upstream(path, params):
        if "n" in params:
            return {"name": "另一个版本", "songname": "甲", "album": "短集", "lrctxt": "[00:01.0]错误"}
        row = {"n": 4, "name": "版本一", "singer": "甲", "album": "短集"}
        return {"songs": [row, {**row, "n": 5}] if mode["ambiguous"] else [row]}
    mock_provider(upstream)
    item = svc.search_songs("版本一", KEY, source="wy")[0]
    with pytest.raises(svc.LookupError) as err:
        svc.fetch_lrc(item["mid"], KEY, source="wy")
    assert err.value.status == 409
    mode["ambiguous"] = True
    with pytest.raises(svc.LookupError) as err:
        svc.search_songs("版本一", KEY, source="wy")
    assert err.value.status == 422
    with pytest.raises(svc.LookupError) as err:
        svc.fetch_lrc("pick:absent", KEY, source="wy")
    assert err.value.status == 409


@pytest.mark.parametrize("source", ["kw", "wy", "kg", "mg", "qq"])
def test_aggregate_allowlisted_id_only(source, mock_provider):
    def upstream(path, p):
        if path == svc._KW:
            assert p["action"] == "so"
            return {"songs": [{"rid": 123456, "name": "泛音测试", "singer": "测试甲"}]}
        if path == svc._QQ:
            return {"lrc": "暂无时间轴"}
        assert path == svc._LRC and p == {"mid": "123456", "type": source}
        return {"lrc": "[00:01.01]合成文本"}
    calls = mock_provider(upstream)
    mid = svc.search_songs("泛音测试", KEY, source="kw")[0]["mid"] if source == "kw" else "123456"
    assert svc.fetch_lrc(mid, KEY, source=source)["lines"][0]["start"] == 1.01
    assert not any("url" in p for _, p in calls)


def test_lookup_errors_no_network_when_offline_or_bad_input(tmp_path, mock_provider):
    calls = mock_provider(lambda *args: pytest.fail("must not call provider"))
    client = api(tmp_path)
    client.put("/api/settings", json={"yaohud_api_key": KEY, "offline_mode": True})
    for route, params in [("search", {"q": "abc"}), ("fetch", {"mid": "123"})]:
        assert client.get("/api/lyrics/" + route, params=params).status_code == 503
    client.put("/api/settings", json={"offline_mode": False})
    for route, params in [("search", {"q": "x", "source": "bogus"}), ("fetch", {"mid": "https://bad.url"}),
                          ("fetch", {"source": "file", "mid": "a"}), ("search", {"q": "x", "api_key": KEY})]:
        res = client.get("/api/lyrics/" + route, params=params)
        assert res.status_code == 400 and KEY not in res.text
    assert not calls


def test_missing_timestamps_and_failure_never_echo_key(tmp_path, mock_provider):
    def upstream(path, p):
        if p["mid"] == "aaa":
            return {"lrc": "[ti:测试]\n测试没有时间戳"}
        raise RuntimeError("untrusted transport error " + KEY)
    mock_provider(upstream)
    client = api(tmp_path)
    client.put("/api/settings", json={"yaohud_api_key": KEY, "offline_mode": False})
    for mid, status in (("aaa", 422), ("bbb", 502)):
        res = client.get("/api/lyrics/fetch", params={"source": "kg", "mid": mid})
        assert res.status_code == status and KEY not in res.text


def test_transport_pinned_sanitized_bounded(monkeypatch):
    class FakeOpener:
        response = b'{"code":403,"msg":"sensitive"}'
        content_type = "application/json"
        def open(self, req, *, timeout):
            assert req.full_url.startswith("https://api.yaohud.cn/api/music/lrc?")
            assert req.get_header("Cookie") is None and 0 < timeout <= 7
            res = io.BytesIO(self.response)
            res.headers = Message()
            res.headers["Content-Type"] = self.content_type
            res.geturl = lambda: req.full_url
            return res
    op = FakeOpener()
    monkeypatch.setattr(svc, "_MIN_INTERVAL_SEC", 0)
    def build(handler):
        assert handler.redirect_request(None, None, 302, "", {}, "https://elsewhere.invalid") is None
        return op
    monkeypatch.setattr(svc.urllib.request, "build_opener", build)
    for body, media, status in [
        (op.response, "application/json", 403), (b"{", "application/json", 502),
        (b"x" * (svc._MAX_BYTES + 1), "text/plain", 502), (b"ignored", "audio/mpeg", 502),
    ]:
        op.response, op.content_type = body, media
        with pytest.raises(svc.LookupError) as err:
            svc._request(svc._LRC, KEY, type="wy", mid="123")
        assert err.value.status == status and "sensitive" not in str(err.value) and KEY not in str(err.value)
    with pytest.raises(ValueError):
        svc._request("https://elsewhere.invalid", KEY)


def test_lrc_ignores_metadata_bom_and_handles_negative_offset():
    assert [(row["start"], row["text"]) for row in svc.parse_lrc_lines(
        "\ufeff[ti:测试]\n[offset:-25]\n[00:01.2][00:02.345]片段甲\n[00:00.20]制作：人\n[00:66.0]无效"
    )] == [(1.225, "片段甲"), (2.37, "片段甲")]


@pytest.mark.parametrize("change", ["reordered", "new_duplicate"])
def test_new_wy_catalog_change_blocks_before_detail(change, mock_provider):
    hits = []
    def upstream(path, p):
        assert "n" not in p, "must not request detail after ambiguity/change"
        original = {"n": 4, "name": "测试版", "singer": "甲", "album": "样本"}
        hits.append(path)
        if len(hits) == 1:
            return {"songs": [original]}
        return {"songs": ([{**original, "n": 2}] if change == "reordered" else [original, {**original, "n": 9}])}
    mock_provider(upstream)
    item = svc.search_songs("测试版", KEY, source="wy")[0]
    with pytest.raises(svc.LookupError) as err:
        svc.fetch_lrc(item["mid"], KEY, source="wy")
    assert err.value.status == 409 and len(hits) == 2


@pytest.mark.parametrize("mode", ["unexpected_value_error", "echo_key"])
def test_no_key_returned_even_if_upstream_repeats_it(mode, tmp_path, mock_provider):
    def upstream(path, p):
        if mode == "unexpected_value_error":
            raise ValueError("bad url?key=" + KEY)
        return {"lrc": "[01:01.23]" + KEY}
    mock_provider(upstream)
    client = api(tmp_path)
    client.put("/api/settings", json={"yaohud_api_key": KEY, "offline_mode": False})
    res = client.get("/api/lyrics/fetch", params={"source": "mg", "mid": "123456"})
    assert res.status_code == 502 and KEY not in res.text

def test_process_offline_override_blocks_provider_even_if_setting_is_online(tmp_path, mock_provider, monkeypatch):
    calls = mock_provider(lambda *args: pytest.fail("must not call provider"))
    monkeypatch.setenv("VCA_OFFLINE_MODE", "1")
    client = api(tmp_path)
    client.put("/api/settings", json={"yaohud_api_key": KEY, "offline_mode": False})
    assert client.get("/api/lyrics/search", params={"q": "fixture"}).status_code == 503
    assert client.get("/api/lyrics/fetch", params={"source": "qq", "mid": "fixture"}).status_code == 503
    assert calls == []
