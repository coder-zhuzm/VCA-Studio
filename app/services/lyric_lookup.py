"""Online song search & timestamped LRC lookup via Yaohud API (`qqmusic/v2` + `music/lrc`).

Keeps 1.25s rate-limit spacing for free-tier 1 QPS limit and parses `[mm:ss.xx]`
timestamped lyrics cleanly while filtering song credits (作词/作曲/编曲/混音...).
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import Any

YAOHUD_QQV2_URL = "https://api.yaohud.cn/api/qqmusic/v2"
YAOHUD_WY_SEARCH_URL = "https://api.yaohud.cn/api/music/wy"
YAOHUD_LRC_URL = "https://api.yaohud.cn/api/music/lrc"

_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
_MIN_INTERVAL_SEC = 1.25

_LRC_TAG_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_META_TAG_RE = re.compile(r"^\[[a-zA-Z]+:.*\]$")
_CREDIT_LINE_RE = re.compile(
    r"^(作词|作曲|编曲|制作人|录音工程师|混音工程师|母带工程师|电吉他|木吉他|吉他|贝斯|鼓手|架子鼓|键盘|钢琴|合成器|弦乐|和声编写|合声编写|伴唱|配唱|录音室|混音室|录音工程|混音工程|录音助理|监制|监棚|出品人|出品方|统筹|企划|文案|鸣谢|版权|OP|SP)|"
    r"^(制作|词|曲|录音|混音|母带|鼓|和声|合声|出品)\s*[:：]|"
    r"^\s*.*?\s-\s.*?\(.*?\)\s*$"
)


def _throttled_get(url: str, timeout: float = 15.0) -> str:
    global _LAST_CALL_TS
    with _RATE_LOCK:
        elapsed = time.monotonic() - _LAST_CALL_TS
        if elapsed < _MIN_INTERVAL_SEC:
            time.sleep(_MIN_INTERVAL_SEC - elapsed)
        req = urllib.request.Request(url, headers={"User-Agent": "VCA-Studio-V2/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        _LAST_CALL_TS = time.monotonic()
        return body


def parse_lrc_lines(lrc_text: str) -> list[dict[str, Any]]:
    """Parse timestamped `[mm:ss.xx]` LRC into sorted sung phrase entries `[{start, end, text}]`."""
    raw_entries: list[tuple[float, str]] = []
    for line in (lrc_text or "").splitlines():
        line_s = line.strip()
        if not line_s or _META_TAG_RE.match(line_s):
            continue
        tags = list(_LRC_TAG_RE.finditer(line_s))
        if not tags:
            continue
        lyric_part = _LRC_TAG_RE.sub("", line_s).strip()
        if not lyric_part:
            continue
        if _CREDIT_LINE_RE.match(lyric_part):
            continue
        for m in tags:
            mins = int(m.group(1))
            secs = int(m.group(2))
            frac_raw = m.group(3) or "0"
            frac = int(frac_raw) / (1000.0 if len(frac_raw) == 3 else 100.0 if len(frac_raw) == 2 else 10.0)
            t_sec = round(mins * 60.0 + secs + frac, 3)
            raw_entries.append((t_sec, lyric_part))

    if not raw_entries:
        return []

    raw_entries.sort(key=lambda x: x[0])
    # Drop leading title line like "晴天 - 周杰伦" if present right at t <= 2s
    if len(raw_entries) > 1 and raw_entries[0][0] <= 2.5 and " - " in raw_entries[0][1]:
        raw_entries = raw_entries[1:]

    phrases: list[dict[str, Any]] = []
    for i, (st, text) in enumerate(raw_entries):
        if i + 1 < len(raw_entries):
            nxt = raw_entries[i + 1][0]
            ed = round(min(nxt - 0.05, st + 12.0), 3)
        else:
            ed = round(st + 4.0, 3)
        ed = max(round(st + 0.4, 3), ed)
        phrases.append({"start": st, "end": ed, "text": text})
    return phrases


def search_songs(query: str, api_key: str, *, source: str = "qq", limit: int = 10) -> list[dict[str, Any]]:
    """Search songs via Yaohud `qqmusic/v2` (primary) or `music/wy` (fallback)."""
    q = (query or "").strip()
    key = (api_key or "").strip()
    if not q:
        raise ValueError("请输入要搜索的歌曲名或歌手名")
    if not key:
        raise ValueError("请先配置妖狐 API Key")

    results: list[dict[str, Any]] = []
    if source in ("qq", "auto"):
        url = f"{YAOHUD_QQV2_URL}?key={urllib.parse.quote(key)}&type=so&word={urllib.parse.quote(q)}&per_page={int(limit)}"
        data = json.loads(_throttled_get(url))
        if int(data.get("code") or 0) == 200:
            items = (data.get("data") or {}).get("list") or []
            for idx, item in enumerate(items[:limit], start=1):
                singers = item.get("singer") or []
                singer_name = " / ".join(s.get("name", "") for s in singers if isinstance(s, dict) and s.get("name"))
                if not singer_name:
                    singer_name = str(item.get("author") or "")
                album_obj = item.get("album")
                album_name = album_obj.get("name", "") if isinstance(album_obj, dict) else str(album_obj or "")
                mid = str(item.get("mid") or "").strip()
                if mid:
                    results.append(
                        {
                            "n": idx,
                            "mid": mid,
                            "title": str(item.get("title") or item.get("name") or ""),
                            "singer": singer_name,
                            "album": album_name,
                            "source": "qq",
                        }
                    )

    if not results and source in ("wy", "auto"):
        url = f"{YAOHUD_WY_SEARCH_URL}?key={urllib.parse.quote(key)}&msg={urllib.parse.quote(q)}&g={int(limit)}"
        data = json.loads(_throttled_get(url))
        if int(data.get("code") or 0) == 200:
            items = (data.get("data") or {}).get("songs") or []
            if not items and isinstance(data.get("data"), list):
                items = data["data"]
            for idx, item in enumerate(items[:limit], start=1):
                mid = str(item.get("song_id") or item.get("id") or item.get("mid") or "").strip()
                if mid:
                    results.append(
                        {
                            "n": idx,
                            "mid": mid,
                            "title": str(item.get("name") or item.get("title") or ""),
                            "singer": str(item.get("singer") or ""),
                            "album": str(item.get("album") or ""),
                            "source": "wy",
                        }
                    )

    return results


def fetch_lrc(mid: str, api_key: str, *, source: str = "qq") -> dict[str, Any]:
    """Fetch timestamped LRC lyrics by song `mid` (`qqmusic/v2` for QQ, `music/lrc` for NetEase)."""
    song_mid = (mid or "").strip()
    key = (api_key or "").strip()
    if not song_mid:
        raise ValueError("缺少歌曲 ID (mid)")
    if not key:
        raise ValueError("请先配置妖狐 API Key")

    if source == "wy":
        url = f"{YAOHUD_LRC_URL}?key={urllib.parse.quote(key)}&mid={urllib.parse.quote(song_mid)}&type=wy"
        raw = _throttled_get(url)
        data = json.loads(raw)
        if int(data.get("code") or 0) != 200:
            raise RuntimeError(str(data.get("msg") or "网易云歌词拉取失败"))
        d = data.get("data") or {}
        lrc_text = str(d.get("lyric") or d.get("lrc") or "").strip()
    else:
        url = f"{YAOHUD_QQV2_URL}?key={urllib.parse.quote(key)}&type=lrc&mid={urllib.parse.quote(song_mid)}"
        raw = _throttled_get(url)
        if raw.lstrip().startswith("{"):
            data = json.loads(raw)
            if int(data.get("code") or 0) != 200:
                raise RuntimeError(str(data.get("msg") or "QQ 歌词拉取失败"))
            d = data.get("data")
            lrc_text = str(d.get("lrc") or d.get("lyric") or "") if isinstance(d, dict) else str(d or "")
        else:
            lrc_text = raw.strip()

    if not lrc_text:
        raise RuntimeError("该歌曲暂无可用歌词，请换一首搜索结果重试")

    lines = parse_lrc_lines(lrc_text)
    return {
        "mid": song_mid,
        "source": source,
        "lrc_text": lrc_text,
        "lines": lines,
        "line_count": len(lines),
    }
