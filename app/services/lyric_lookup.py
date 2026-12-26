"""On-demand Yaohud metadata and timed-text lookup. Never follows media URLs."""
from __future__ import annotations

import collections
import contextvars
import json
import math
import re
import secrets
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_BASE = "https://api.yaohud.cn"
_QQ = "/api/qqmusic/v2"
_QQ_PLUS, _QQ_BASIC = "/api/music/qq_plus", "/api/music/qq"
_WY, _WY_VIP = "/api/music/wy", "/api/music/wyvip"
_KW, _LRC = "/api/music/kuwo", "/api/music/lrc"
_PATHS = {_QQ, _QQ_PLUS, _QQ_BASIC, _WY, _WY_VIP, _KW, _LRC}
_SEARCH = {"qq": (_QQ, _QQ_PLUS, _QQ_BASIC), "wy": (_WY, _WY_VIP), "kw": (_KW,)}
_MAX_BYTES = 768 * 1024
_MIN_INTERVAL_SEC = 1.25
_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
_DEADLINE = contextvars.ContextVar("lyrics_deadline", default=0.0)
_LRC_TAG_RE = re.compile(r"\[(\d{1,3}):([0-5]\d)(?:[.:](\d{1,3}))?\]")
_OFFSET_RE = re.compile(r"^\[offset:\s*([+-]?\d{1,8})\s*\]$", re.I)
_ID_RE = re.compile(r"[a-zA-Z0-9_-]{1,128}\Z")
# Never persist search queries or detail ordinals (unstable upstream).
_PICK_LOCK = threading.Lock()
_PICKS: collections.OrderedDict = collections.OrderedDict()
_PICK_TTL = 900
_PICK_LIMIT = 512
_CREDIT_LINE_RE = re.compile(
    r"^(作词|作曲|编曲|制作人|录音工程师|混音工程师|母带工程师|电吉他|木吉他|吉他|贝斯|鼓手|架子鼓|键盘|钢琴|合成器|弦乐|和声编写|合声编写|伴唱|配唱|录音室|混音室|录音工程|混音工程|录音助理|监制|监棚|出品人|出品方|统筹|企划|文案|鸣谢|版权|OP|SP)|"
    r"^(制作|词|曲|录音|混音|母带|鼓|和声|合声|出品)\s*[:：]|"
    r"^\s*.*?\s-\s.*?\(.*?\)\s*$"
)


class InvalidSelection(ValueError):
    """Locally validated user input; safe to show the fixed message."""


class LookupError(RuntimeError):
    """Only locally authored user-safe messages may cross the API boundary."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fail_status(status: int) -> LookupError:
    if status == 401:
        return LookupError(401, "歌词服务未接受密钥，请检查本机设置。")
    if status == 403:
        return LookupError(403, "当前密钥没有此歌词接口的权限。")
    if status == 429:
        return LookupError(429, "歌词服务请求过于频繁，请稍后再试。")
    return LookupError(502, "歌词服务暂时不可用，请稍后重试或粘贴本地 LRC。")


def _request(path: str, key: str, **params) -> Any:
    global _LAST_CALL_TS
    if path not in _PATHS:
        raise InvalidSelection("不支持的歌词接口")
    deadline = _DEADLINE.get() or (time.monotonic() + 15.0)
    # Bound queue time and space request starts, including failed attempts.
    if not _RATE_LOCK.acquire(timeout=max(0.0, min(2.0, deadline - time.monotonic()))):
        raise _fail_status(429)
    try:
        delay = max(0.0, _LAST_CALL_TS + _MIN_INTERVAL_SEC - time.monotonic())
        if time.monotonic() + delay >= deadline:
            raise LookupError(504, "歌词服务响应超时。")
        if delay:
            time.sleep(delay)
        _LAST_CALL_TS = time.monotonic()
    finally:
        _RATE_LOCK.release()
    url = _BASE + path + "?" + urllib.parse.urlencode({"key": key, **params})
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "VCA-Studio/3"})
    try:
        with urllib.request.build_opener(_NoRedirect()).open(
            req, timeout=min(7.0, max(0.1, deadline - time.monotonic()))
        ) as resp:
            media = resp.headers.get_content_type().lower()
            if resp.geturl() != url or media not in {"application/json", "text/json", "text/plain"}:
                raise LookupError(502, "歌词服务没有返回 JSON 文本。")
            chunks = bytearray()
            while len(chunks) <= _MAX_BYTES:
                if time.monotonic() >= deadline:
                    raise LookupError(504, "歌词服务响应超时。")
                chunk = resp.read1(min(65536, _MAX_BYTES + 1 - len(chunks)))
                if not chunk:
                    break
                chunks.extend(chunk)
            if len(chunks) > _MAX_BYTES:
                raise LookupError(502, "歌词服务响应过大。")
        envelope = json.loads(chunks.decode("utf-8-sig"))
    except urllib.error.HTTPError as exc:
        exc.close()
        raise _fail_status(exc.code) from None
    except (TimeoutError, urllib.error.URLError, OSError, ValueError, RecursionError):
        raise _fail_status(502) from None
    if not isinstance(envelope, dict):
        raise _fail_status(502)
    code = str(envelope.get("code", ""))
    if code != "200":
        raise _fail_status(int(code) if re.fullmatch(r"[0-9]{3}", code) else 502)
    # Do not propagate arbitrary upstream messages or response URLs.
    return envelope.get("data")


def _text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("name")
    elif isinstance(value, list):
        value = " / ".join(t for x in value[:20] if (t := _text(x)))
    if not isinstance(value, str) or "://" in value or len(value) > 300 or not value.isprintable():
        return ""
    return value.strip()


def _ident(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return ""
    raw = str(value).strip()
    return raw if _ID_RE.fullmatch(raw) else ""


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def _identity(c: dict) -> tuple[str, str, str]:
    return tuple(_norm(c[t]) for t in ("title", "singer", "album"))


def _seconds(value) -> float | None:
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) and 0 < val <= 24 * 3600 else None


def _register(record: tuple) -> str:
    token = "pick:" + secrets.token_urlsafe(18)
    now = time.monotonic()
    with _PICK_LOCK:
        while _PICKS and (next(iter(_PICKS.values()))[0] <= now or len(_PICKS) >= _PICK_LIMIT):
            _PICKS.popitem(last=False)
        _PICKS[token] = (now + _PICK_TTL, record)
    return token


def _list_data(path: str, key: str, query: str, size: int) -> list:
    if path == _QQ:
        data = _request(path, key, type="so", word=query, per_page=size)
    else:
        args = {"msg": query}
        if path != _QQ_BASIC:
            args["g"] = size
        if path == _KW:
            args["action"] = "so"
        data = _request(path, key, **args)
    items = data if isinstance(data, list) else data.get("list" if path == _QQ else "songs") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise _fail_status(502)
    return items


def _rows(items: list, src: str) -> list[tuple[dict, int | None]]:
    rows = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        mid = _ident(raw.get("rid") if src == "kw" else
                     (raw.get("songmid") or raw.get("mid") or raw.get("song_id") or raw.get("id")))
        row = dict(title=_text(raw.get("songname") or raw.get("name") or raw.get("title")),
                   singer=_text(raw.get("singer") or raw.get("author")),
                   album=_text(raw.get("albumname") or raw.get("album")),
                   duration=_seconds(raw.get("interval")), mid=mid, source=src)
        if not row["title"]:
            continue
        # Only a provider-issued ordinal is acceptable. Never invent one from list order.
        ordinal = raw.get("n")
        ordinal = int(ordinal) if re.fullmatch(r"[1-9]\d{0,2}", str(ordinal)) else None
        rows.append((row, ordinal))
    return rows


def _candidates(path: str, key: str, src: str, query: str, limit: int) -> list[dict]:
    items = _list_data(path, key, query, limit)
    rows = _rows(items, src)
    counts = collections.Counter(_identity(row) for row, _ in rows)
    ords = collections.Counter(n for _, n in rows)
    result, seen = [], set()
    for row, n in rows:
        identity = _identity(row)
        if not row["mid"] and src == "wy" and n and all(identity) and counts[identity] == ords[n] == 1:
            row["mid"] = _register((path, query, limit, n, identity))
        if any(_has_secret(row[k], key) for k in ("title", "album", "singer", "mid")):
            raise _fail_status(502)
        if row["mid"] and row["mid"] not in seen:
            result.append(row)
            seen.add(row["mid"])
            if len(result) == limit:
                break
    if items and not result:
        raise LookupError(422, "该来源未提供可安全匹配的歌曲标识；请选择其他来源。")
    return result


def _rank(c: dict, title: str, artist: str, duration: float | None):
    reasons = []
    exact = _norm(c["title"]) == _norm(title)
    singer = bool(artist) and (_norm(artist) == _norm(c["singer"]) or _norm(artist) in
                              [_norm(x) for x in re.split(r"[/、&;；]", c["singer"])])
    delta = abs(duration - c["duration"]) if duration and c["duration"] else None
    if exact:
        reasons.append("歌名一致")
    if singer:
        reasons.append("歌手一致")
    if delta is not None:
        reasons.append(f"时长相差 {delta:.1f} 秒")
    c["match_reasons"] = reasons
    return (not exact, not singer, delta if delta is not None else math.inf)


def search_songs(query: str, api_key: str, *, source="qq", limit=10, artist="", duration=None):
    q, key = (query or "").strip(), (api_key or "").strip()
    if not q or len(q) > 160 or len(artist) > 160:
        raise InvalidSelection("请输入有效歌名或歌手名（最多 160 字符）")
    if not key:
        raise InvalidSelection("请先配置妖狐 API Key")
    if source not in {*_SEARCH, "auto"}:
        raise InvalidSelection("不支持的搜索来源")
    if duration is not None and _seconds(duration) is None:
        raise InvalidSelection("时长须为有效秒数")
    limit = max(1, min(20, int(limit)))
    t = _DEADLINE.set(time.monotonic() + 20)
    try:
        errors = []
        successful_empty = False
        for src in (_SEARCH if source == "auto" else (source,)):
            for path in _SEARCH[src]:
                try:
                    rows = _candidates(path, key, src, q, limit)
                except LookupError as e:
                    if e.status in (401, 429, 504):
                        raise
                    errors.append(e)
                    continue
                if not rows:
                    successful_empty = True
                    break  # Normal no match: don't pay for another copy of the same catalog.
                rows.sort(key=lambda c: _rank(c, q, artist, _seconds(duration)))
                for i, row in enumerate(rows, 1):
                    row["n"] = i
                return rows
        if errors and not successful_empty:
            raise errors[-1]
        return []
    finally:
        _DEADLINE.reset(t)


def parse_lrc_lines(lrc_text: str) -> list[dict[str, Any]]:
    """Positive LRC offset advances display. LRC does not encode a last-line end."""
    lines = (lrc_text or "").lstrip("\ufeff").splitlines()
    offset = 0
    for line in lines:
        if m := _OFFSET_RE.fullmatch(line.strip()):
            offset = int(m.group(1))
    entries = {}
    for line in lines:
        line = line.strip()
        if not _LRC_TAG_RE.match(line):
            continue
        matches = list(_LRC_TAG_RE.finditer(line))
        lyric = _LRC_TAG_RE.sub("", line).strip()
        if not lyric or _CREDIT_LINE_RE.match(lyric) or "://" in lyric:
            continue
        for m in matches:
            ms = (int(m[1]) * 60 + int(m[2])) * 1000 + int((m[3] or "").ljust(3, "0"))
            entries.setdefault((max(0, ms - offset), lyric), None)
    points = sorted({t for t, _ in entries})
    ends = dict(zip(points, points[1:]))
    return [{"start": ms / 1000, "text": text,
             "end": ends[ms] / 1000 if ms in ends else None,
             "end_basis": "next_line" if ms in ends else "unknown"}
            for ms, text in sorted(entries, key=lambda pair: pair[0])]


def _has_secret(value: str, key: str) -> bool:
    # Only inspect outbound fields. Some catalog JSON includes ignored URLs with keys.
    return key in value if len(key) >= 4 else key == value


def _lrc_value(data) -> str:
    if isinstance(data, dict):
        data = data.get("lrc") or data.get("lyric")
    return data if isinstance(data, str) else ""


def _timed(text: str) -> list:
    if not isinstance(text, str) or not text or len(text) > _MAX_BYTES:
        return []
    return parse_lrc_lines(text)


def _canonical(lines) -> str:
    rows = []
    for line in lines:
        sec, milli = divmod(round(line["start"] * 1000), 1000)
        minute, sec = divmod(sec, 60)
        rows.append(f'[{minute:02d}:{sec:02d}.{milli:03d}]{line["text"]}')
    return "\n".join(rows)


def fetch_lrc(mid: str, api_key: str, *, source="qq") -> dict[str, Any]:
    mid, key = (mid or "").strip(), (api_key or "").strip()
    if source not in {"qq", "wy", "kw", "kg", "mg"}:
        raise InvalidSelection("不支持的歌词来源")
    if not key:
        raise InvalidSelection("请先配置妖狐 API Key")
    lines = []
    if source == "wy" and mid.startswith("pick:"):
        with _PICK_LOCK:
            expiry, selection = _PICKS.get(mid, (0, None))
        if not selection or expiry <= time.monotonic():
            raise LookupError(409, "候选已过期，请重新搜索并选择版本。")
        path, query, size, ordinal, expected = selection
        # The same index can move or acquire a duplicate after search. Check the
        # current catalog independently AND check the detail identity below.
        current = _rows(_list_data(path, key, query, size), "wy")
        by_ordinal = [_identity(row) for row, n in current if n == ordinal]
        if by_ordinal != [expected] or sum(_identity(row) == expected for row, _ in current) != 1:
            raise LookupError(409, "候选顺序或版本已发生变化；请重新搜索。")
        # Fetch only the documented JSON object. Never request an audio URL from it.
        data = _request(path, key, msg=query, n=ordinal)
        if not isinstance(data, dict) or _identity({
            "title": _text(data.get("name")), "singer": _text(data.get("songname") or data.get("singer")),
            "album": _text(data.get("album"))
        }) != expected:
            raise LookupError(409, "搜索结果已变化，未采用这份歌词；请重新搜索。")
        lines = _timed(data.get("lrctxt"))
    else:
        if not _ident(mid):
            raise InvalidSelection("无效歌曲 ID，请勿填写链接或搜索序号。")
        if source == "qq":
            try:
                lines = _timed(_lrc_value(_request(_QQ, key, type="lrc", mid=mid, format="json")))
            except LookupError as e:
                if e.status not in (403, 502):
                    raise
        if not lines:
            lines = _timed(_lrc_value(_request(_LRC, key, type=source, mid=mid)))
    if not lines:
        raise LookupError(422, "未返回带时间戳的歌词；请换一个版本或粘贴本地 LRC。")
    if _has_secret(mid, key) or any(_has_secret(line["text"], key) for line in lines):
        raise _fail_status(502)
    return {"mid": mid, "source": source, "lrc_text": _canonical(lines),
            "lines": lines, "line_count": len(lines)}
