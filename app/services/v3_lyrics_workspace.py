"""Metadata-only reconciliation of one dry-vocal lyric score with a V3 cover.

Never swap phrase IDs/intervals that back candidate audio, edits or decisions.
The new local worker result can supply text and note labels for a uniquely
matching, untouched phrase; uncertain text remains a review suggestion.
"""
from __future__ import annotations

import copy
import math
import re
from typing import Any


def _words(phrase: dict) -> str:
    return str(phrase.get("new_lyrics") or phrase.get("orig_lyrics") or "").strip()


def _protected(cov: dict, phrase: dict) -> bool:
    pid = str(phrase.get("id") or "")
    art = cov.get("artifacts") or {}
    decisions = (cov.get("decisions") or {}).get("phrases") or {}
    return (
        bool(phrase.get("lyrics_confirmed"))
        or str(phrase.get("lyrics_source") or "") in ("confirmed", "provided")
        or bool(phrase.get("lyric_modified") or phrase.get("last_bounded_edit") or phrase.get("lyrics_revision"))
        or pid in decisions
        or any(pid in (art.get(key) or {}) for key in (
            "direct_phrase_scores", "candidate_manifest", "candidate_takes", "preview_takes",
        ))
    )


def _interval(p: dict) -> tuple[float, float]:
    st, ed = float(p["start"]), float(p["end"])
    if not math.isfinite(st) or not math.isfinite(ed) or st < 0 or ed <= st:
        raise ValueError("无效的乐句时间轴")
    return st, ed


def _validated_phrases(score: dict, duration: float) -> list[dict]:
    phrases = score.get("phrases") or []
    if not isinstance(phrases, list):
        raise ValueError("歌词对齐返回无效乐句")
    seen: set[str] = set()
    prev_end = 0.0
    for p in phrases:
        if not isinstance(p, dict):
            raise ValueError("歌词对齐返回无效乐句")
        pid = str(p.get("id") or "")
        start, end = _interval(p)
        if not pid or pid in seen or start < prev_end - 0.001 or end > duration + 0.05:
            raise ValueError("歌词对齐返回重复或越界乐句")
        seen.add(pid)
        prev_end = end
    return phrases


def reconcile_lyric_score(cov: dict, old: dict, incoming: dict, duration: float) -> tuple[dict, int, int]:
    new_phrases = _validated_phrases(incoming, duration)
    if not new_phrases or not any(_words(p) for p in new_phrases):
        raise ValueError("没有找到可用歌词；请导入对应版本或手动补词")
    old_phrases = old.get("phrases") or []
    art = cov.get("artifacts") or {}
    if not old_phrases:
        if (cov.get("decisions") or {}).get("phrases") or any(
            art.get(k) for k in ("direct_phrase_scores", "candidate_manifest", "candidate_takes", "preview_takes")
        ):
            raise ValueError("历史候选缺少对应乐谱，不能安全替换时间轴")
        return copy.deepcopy(incoming), len(new_phrases), 0

    result = copy.deepcopy(old)
    updated = protected = 0
    # One-to-one boundary matching. Repeated lines do NOT match by text alone.
    for i, current in enumerate(old_phrases):
        if _protected(cov, current):
            protected += 1
            continue
        st, ed = _interval(current)
        matches = [p for p in new_phrases if _words(p)
                   and abs(float(p["start"]) - st) <= 0.05
                   and abs(float(p["end"]) - ed) <= 0.05]
        if len(matches) != 1:
            continue
        proposal = matches[0]
        if sum(abs(float(q["start"]) - float(proposal["start"])) <= 0.05
               and abs(float(q["end"]) - float(proposal["end"])) <= 0.05
               for q in old_phrases) != 1:
            continue
        # Never import note/word positions across existing phrase edges. No
        # synthetic clamping of acoustic evidence into a different interval.
        valid = True
        for n in proposal.get("notes") or []:
            a, b = float(n["start"]), float(n["end"])
            if not math.isfinite(a) or not math.isfinite(b) or a < st - 0.001 or b > ed + 0.001 or b <= a:
                valid = False
                break
        alignment = proposal.get("lyric_alignment") or {}
        for w in alignment.get("words") or []:
            a, b = float(w["start"]), float(w["end"])
            if not math.isfinite(a) or not math.isfinite(b) or a < st - 0.001 or b > ed + 0.001 or b <= a:
                valid = False
                break
        if not valid:
            continue
        # Retain identity, original pitch and note geometry. Labels can be
        # applied only when each new note maps uniquely to an existing slot.
        # A different segmentation is only a lyric suggestion, not permission
        # to replace acoustic evidence / generate automatic re-singing.
        replacement = copy.deepcopy(current)
        for key in ("orig_lyrics", "new_lyrics", "lyrics_source", "lyrics_language",
                    "lyrics_confirmed", "pronunciation_verified", "lyric_alignment"):
            if key in proposal:
                replacement[key] = copy.deepcopy(proposal[key])
            elif key == "lyric_alignment":
                replacement.pop(key, None)
        before_notes = current.get("notes") or []
        new_notes = proposal.get("notes") or []
        if not before_notes:
            replacement["notes"] = copy.deepcopy(new_notes)
        elif (len(before_notes) == len(new_notes) and all(
            abs(float(a["start"]) - float(b["start"])) <= 0.05
            and abs(float(a["end"]) - float(b["end"])) <= 0.05
            and ((a.get("type") == "rest") == (b.get("type") == "rest"))
            for a, b in zip(before_notes, new_notes)
        )):
            replacement["notes"] = copy.deepcopy(before_notes)
            for a, b in zip(replacement["notes"], new_notes):
                for label in ("char", "pinyin", "tone", "type"):
                    if label in b:
                        a[label] = copy.deepcopy(b[label])
        else:
            replacement["lyrics_source"] = "unverified"
            replacement["lyrics_confirmed"] = False
            replacement["pronunciation_verified"] = False
            replacement["lyric_alignment"] = {
                "status": "needs_review", "source": "local_suggestion", "level": "none",
                "confidence": "low", "reason": "新字音分段与现有音符不一致，仅供补词参考",
            }
        result["phrases"][i] = replacement
        updated += 1
    if not updated:
        raise ValueError("没有可安全补齐的未确认乐句；已确认歌词、候选和采用决定保持不变")
    result["lyric_alignment"] = {
        **(incoming.get("lyric_alignment") or {}),
        "status": "partial",
        "updated_phrases": updated,
        "preserved_phrases": len(old_phrases) - updated,
        "reason": "仅合并时间边界唯一匹配且无候选/已确认记录的乐句",
    }
    return result, updated, protected


def original_a_score(cov: dict, score: dict) -> dict:
    """Use the original A snapshot per phrase, never committed B text as A."""
    art = cov.get("artifacts") or {}
    originals = art.get("direct_phrase_scores") or {}
    decisions = (cov.get("decisions") or {}).get("phrases") or {}
    result = copy.deepcopy(score)
    result["phrases"] = []
    for current in score.get("phrases") or []:
        pid = str(current.get("id") or "")
        direct = originals.get(pid)
        if isinstance(direct, dict):
            result["phrases"].append(copy.deepcopy(direct))
        elif ((decisions.get(pid) or {}).get("choice") != "B"
              and not current.get("lyric_modified") and not current.get("last_bounded_edit")
              and not current.get("lyrics_revision")
              and not (current.get("orig_lyrics") and current.get("new_lyrics")
                       and current["orig_lyrics"] != current["new_lyrics"])
              and not any(pid in (art.get(k) or {}) for k in ("candidate_manifest", "candidate_takes", "preview_takes"))):
            result["phrases"].append(copy.deepcopy(current))
        else:
            # Historical missing provenance: UI can still show interval/unknown.
            result["phrases"].append({
                "id": pid, "start": current["start"], "end": current["end"],
                "lyrics_source": "missing", "lyrics_confirmed": False,
                "lyric_alignment": {"status": "missing", "level": "none", "confidence": "none",
                                    "reason": "缺少原始 A 歌词快照"},
            })
    return result


def render_lrc(phrases: list[dict]) -> str:
    """Line-timed LRC for the committed selection, not a word alignment claim."""
    lines = []
    for p in sorted(phrases, key=lambda x: float(x.get("start") or 0)):
        if not (p.get("lyrics_confirmed") is True or p.get("lyrics_source") in ("confirmed", "provided")):
            continue
        if p.get("lyrics_confirmed") is False or (p.get("lyric_alignment") or {}).get("status") == "missing":
            continue
        text = re.sub(r"[\r\n]+", " ", _words(p)).strip()
        # A lyric beginning with an LRC tag must not inject a different timestamp.
        text = re.sub(r"^(?:\s*\[[^\]]*\])+\s*", "", text).strip()
        if not text:
            continue
        st, _ = _interval(p)
        cs = round(st * 100)
        mins, sub = divmod(cs, 6000)
        secs, frac = divmod(sub, 100)
        lines.append(f"[{mins:02d}:{secs:02d}.{frac:02d}]{text}")
    return "\n".join(lines) + ("\n" if lines else "")
