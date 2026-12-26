"""Synthetic catalog and LRC fixtures; no live provider, audio or keys."""
import time

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from app.services import lyric_lookup as svc


KEY = "test-member-key-not-real"
TITLE = "潮汐测试样本"
ARTIST = "测试歌手甲"
LRC = "[00:03.20]合成音节一\n[00:05.15]合成音节二"
MATCH = {"title": TITLE, "artist": ARTIST, "duration": 90.0, "source": "qq", "allow_online": True}


def row(mid="aa", *, title=TITLE, singer=ARTIST, seconds=90, album="测试专辑"):
    return {"songmid": mid, "songname": title, "singer": singer, "albumname": album, "interval": seconds}


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Some legacy worker tests deliberately force offline mode process-wide.
    # Synthetic online endpoint tests have their own explicit initial state.
    monkeypatch.delenv("VCA_OFFLINE_MODE", raising=False)
    directory = tmp_path / "vca"
    test = TestClient(create_app(data_dir=directory, db_path=directory / "db.sqlite3",
                                 v3_auto_recover=False))
    assert test.put("/api/settings", json={"yaohud_api_key": KEY, "offline_mode": False}).status_code == 200
    return test


@pytest.fixture
def provider(monkeypatch):
    def install(rows, lrc=LRC):
        calls = []
        deadlines = []

        def request(path, key, **params):
            assert key == KEY
            calls.append((path, params))
            deadlines.append(svc._DEADLINE.get())
            if path == svc._QQ and params.get("type") == "so":
                assert params["per_page"] == 20
                return {"list": rows}
            if path == svc._QQ and params.get("type") == "lrc":
                assert params["format"] == "json"
                return {"lrc": lrc}
            if path == svc._LRC:
                return {"lrc": lrc}
            pytest.fail(f"Unexpected synthetic provider call: {path}")

        monkeypatch.setattr(svc, "_request", request)
        return calls, deadlines
    return install


def test_match_api_explicit_single_song_metadata_then_lrc(client, provider):
    calls, deadlines = provider([
        row("xx", singer="其他歌手"),
        row("bb", seconds=89.2),
        row("cc", seconds=115),
        row("bb", seconds=89.2),  # identical duplicate is not a different version
    ])
    result = client.post("/api/lyrics/match", json=MATCH)
    assert result.status_code == 200
    data = result.json()
    assert data["status"] == "matched" and data["selected"]["mid"] == "bb"
    assert data["lyrics"]["mid"] == "bb" and data["lyrics"]["line_count"] == 2
    assert KEY not in result.text
    assert [params["type"] for _, params in calls] == ["so", "lrc"]
    assert calls[1][1]["mid"] == "bb"
    assert deadlines[0] == deadlines[1] > time.monotonic()

    # No adoption outside the response object. A second song is evaluated separately.
    result = client.post("/api/lyrics/match", json={**MATCH, "title": "另一首"})
    assert result.json()["status"] == "needs_review"
    assert [params["type"] for _, params in calls] == ["so", "lrc", "so"]


@pytest.mark.parametrize("changes,rows", [
    ({"artist": ""}, [row()]),
    ({"artist": "unknown artist"}, [row()]),
    ({"duration": None}, [row()]),
    ({}, [row(seconds=None)]),
    ({}, [row(seconds=93)]),
    ({}, [row(singer=ARTIST + " / 测试歌手乙")]),
    ({}, [row(title=TITLE + " (Live)")]),
    ({}, [row(), row("bb", seconds=90.4)]),
    ({}, [row(), row("bb", seconds=95)]),
    ({}, [row(), row("bb", seconds=None)]),
    ({}, [row(), row("bb", singer="", seconds=90)]),
    ({}, [row(), row("bb", title=TITLE + " （Live）", seconds=90)]),
    ({}, [row(), row("", seconds=90)]),  # omitted unsafe id is still a competitor
    ({}, [row(), row("aa", seconds=99)]),  # inconsistent duplicate id
    ({}, [row(), {"songmid": "bb"}]),  # unknowable identity
])
def test_ambiguous_or_weak_metadata_never_fetches_lyrics(client, provider, changes, rows):
    calls, _ = provider(rows)
    res = client.post("/api/lyrics/match", json={**MATCH, **changes})
    assert res.status_code == 200 and res.json()["status"] == "needs_review"
    assert "lyrics" not in res.json() and "selected" not in res.json()
    assert len(calls) == 1 and calls[0][1]["type"] == "so"


def test_late_catalog_competitor_is_not_ignored(client, provider):
    rows = [row()] + [row(str(i), singer="其他歌手") for i in range(1, 20)]
    rows.append(row("late", seconds=90.2))
    calls, _ = provider(rows)
    res = client.post("/api/lyrics/match", json=MATCH)
    assert res.json()["status"] == "needs_review"
    assert len(res.json()["songs"]) == 20
    assert len(calls) == 1


@pytest.mark.parametrize("lrc", ["[99:20.250]超长合成行", "[ti:无时间戳]",
                                "[00:04.50]合成文本甲\n[00:04.500]合成文本乙"])
def test_candidate_bad_lrc_not_auto_selected(client, provider, lrc):
    calls, _ = provider([row()], lrc=lrc)
    data = client.post("/api/lyrics/match", json=MATCH).json()
    assert data["status"] == "needs_review" and "lyrics" not in data
    assert {p for p, _ in calls} <= {svc._QQ, svc._LRC}


def test_empty_and_missing_title(client, provider):
    calls, _ = provider([])
    data = client.post("/api/lyrics/match", json={**MATCH, "title": "Track 01"}).json()
    assert data["status"] == "needs_review" and not calls
    data = client.post("/api/lyrics/match", json=MATCH).json()
    assert data["status"] == "not_found" and len(calls) == 1


@pytest.mark.parametrize("no_consent", [None, False, 1, "true"])
def test_no_implicit_online_request(client, provider, no_consent):
    calls, _ = provider([row()])
    res = client.post("/api/lyrics/match", json={**MATCH, "allow_online": no_consent})
    assert res.status_code == 400 and not calls


def test_offline_or_bad_parameters_never_network(client, provider):
    calls, _ = provider([row()])
    client.put("/api/settings", json={"offline_mode": True})
    assert client.post("/api/lyrics/match", json=MATCH).status_code == 503
    client.put("/api/settings", json={"offline_mode": False})
    for changes in ({"source": "kg"}, {"duration": -1}, {"duration": True},
                    {"duration": "90"}, {"key": KEY}, {"artist": ["测试歌手"]}, {"title": "x" * 161}):
        res = client.post("/api/lyrics/match", json={**MATCH, **changes})
        assert res.status_code == 400 and KEY not in res.text and not calls


def test_wy_undocumented_duration_never_used_for_auto_selection(client, monkeypatch):
    calls = []
    def request(path, key, **params):
        calls.append((path, params))
        return {"songs": [{"n": 1, "name": TITLE, "singer": ARTIST, "album": "测试专辑", "interval": 90}]}
    monkeypatch.setattr(svc, "_request", request)
    data = client.post("/api/lyrics/match", json={**MATCH, "source": "wy"}).json()
    assert data["status"] == "needs_review" and data["songs"] and "lyrics" not in data
    assert len(calls) == 1


def test_match_environment_forced_offline_cannot_be_overridden(client, provider, monkeypatch):
    calls, _ = provider([row()])
    monkeypatch.setenv("VCA_OFFLINE_MODE", "1")
    res = client.post("/api/lyrics/match", json=MATCH)
    assert res.status_code == 503
    assert not calls
