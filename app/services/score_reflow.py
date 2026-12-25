"""Zero-music-theory phrase lyric reflow, polyphone pinyin, scale lock, and Daozi detection (Section 4.4.2)."""

from __future__ import annotations

import copy
import math
import re
from typing import Any

from pypinyin import Style, lazy_pinyin

from vca_candidate import detect_lyrics_language

# Built-in singing polyphone phrase dictionary (common Chinese song lyrics)
SINGING_POLYPHONE_DICT: dict[str, list[str]] = {
    "长大": ["zhang", "da"],
    "长夜": ["chang", "ye"],
    "音乐": ["yin", "yue"],
    "快乐": ["kuai", "le"],
    "曾经": ["ceng", "jing"],
    "重逢": ["chong", "feng"],
    "重要": ["zhong", "yao"],
    "朝霞": ["zhao", "xia"],
    "朝着": ["chao", "zhe"],
    "着迷": ["zhao", "mi"],
    "看着": ["kan", "zhe"],
    "还有": ["hai", "you"],
    "还给": ["huan", "gei"],
    "觉得": ["jue", "de"],
    "睡觉": ["shui", "jiao"],
    "寂寞": ["ji", "mo"],
    "落寞": ["luo", "mo"],
    "行囊": ["xing", "nang"],
    "银行": ["yin", "hang"],
    "倔强": ["jue", "jiang"],
    "坚强": ["jian", "qiang"],
    "模样": ["mu", "yang"],
    "模糊": ["mo", "hu"],
    "仿佛": ["fang", "fu"],
    "薄荷": ["bo", "he"],
    "单薄": ["dan", "bo"],
}

_CHAR_STRIP_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>—…·~～\-]+")
MIN_SPLIT_DURATION = 0.12  # seconds


def extract_singable_chars(text: str) -> list[str]:
    """Extract clean singable characters (Chinese Hanzi or single word tokens) from lyric text."""
    cleaned = _CHAR_STRIP_RE.sub("", text or "")
    return list(cleaned)


def lyrics_to_pinyins(chars: list[str]) -> tuple[list[str], list[int]]:
    """Convert singable characters to toneless pinyins and Mandarin tone numbers (1-5).

    Applies `SINGING_POLYPHONE_DICT` overrides for common singing polyphones.
    """
    if not chars:
        return [], []
    joined = "".join(chars)
    base_py = lazy_pinyin(joined, style=Style.NORMAL, errors="default")
    tone_py = lazy_pinyin(joined, style=Style.TONE3, neutral_tone_with_five=True, errors="default")

    # Apply singing polyphone overrides
    py_list = list(base_py)
    for word, override in SINGING_POLYPHONE_DICT.items():
        start = 0
        while True:
            idx = joined.find(word, start)
            if idx < 0:
                break
            for offset, p in enumerate(override):
                if idx + offset < len(py_list):
                    py_list[idx + offset] = p
            start = idx + len(word)

    tones: list[int] = []
    for item in tone_py:
        if item and item[-1].isdigit():
            tones.append(int(item[-1]))
        else:
            tones.append(5)

    # Guarantee 1:1 length with chars
    while len(py_list) < len(chars):
        py_list.append(chars[len(py_list)])
    while len(tones) < len(chars):
        tones.append(5)
    return py_list[: len(chars)], tones[: len(chars)]


def snap_midi_to_scale(midi: int, scale_pitch_classes: list[int]) -> int:
    """Snap a MIDI pitch to the nearest pitch class in `scale_pitch_classes` (Scale Lock)."""
    if not scale_pitch_classes:
        return int(midi)
    allowed = {int(pc) % 12 for pc in scale_pitch_classes}
    if int(midi) % 12 in allowed:
        return int(midi)
    for delta in range(1, 7):
        if (int(midi) + delta) % 12 in allowed:
            return int(midi) + delta
        if (int(midi) - delta) % 12 in allowed:
            return int(midi) - delta
    return int(midi)


def detect_daozi_warnings(notes: list[dict[str, Any]], tones: list[int]) -> list[dict[str, Any]]:
    """Detect potential Chinese tone-melody clashes (倒字) between adjacent lyric notes."""
    lyric_notes = [n for n in notes if n.get("type") == "lyric"]
    warnings: list[dict[str, Any]] = []
    count = min(len(lyric_notes), len(tones))
    for i in range(count - 1):
        n1, n2 = lyric_notes[i], lyric_notes[i + 1]
        t1, t2 = tones[i], tones[i + 1]
        m1, m2 = int(n1.get("midi") or 60), int(n2.get("midi") or 60)
        interval = m2 - m1

        # Tone 3 (low dipping) followed by Tone 1/2 should not drop sharply;
        # Tone 1 (high level) followed by Tone 3 should not jump steeply upward;
        # Tone 2 (rising) on a sharp downward leap > 4 semitones;
        # Tone 4 (falling) on a sharp upward leap > 4 semitones.
        reason = ""
        if t1 == 3 and t2 in (1, 2) and interval <= -4:
            reason = f"「{n1['char']}」(三声)→「{n2['char']}」旋律下行 {interval} 半音，可能倒字"
        elif t1 == 1 and t2 == 3 and interval >= 5:
            reason = f"「{n1['char']}」(一声)→「{n2['char']}」(三声)旋律上跳 +{interval} 半音，可能倒字"
        elif t2 == 2 and interval <= -5:
            reason = f"「{n2['char']}」(阳平二声)落在大下行 ({interval} 半音) 处，可能听感偏四声"
        elif t2 == 4 and interval >= 5:
            reason = f"「{n2['char']}」(去声四声)落在大上行 (+{interval} 半音) 处，可能听感偏二声"

        if reason:
            warnings.append(
                {
                    "note_id": n2.get("id", ""),
                    "char_index": i + 1,
                    "char": n2.get("char", ""),
                    "reason": reason,
                }
            )
    return warnings


def _renumber_note_ids(phrase_id: str, notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for idx, note in enumerate(notes):
        note["id"] = f"{phrase_id}_n{idx + 1:03d}"
    return notes


def _note_split_capacity(duration: float, min_note_sec: float = MIN_SPLIT_DURATION) -> int:
    """Maximum number of notes producible from one note via binary halving >= min_note_sec."""
    dur = max(0.0, float(duration))
    if dur < min_note_sec:
        return 1 if dur > 0.0 else 0
    if dur < 2.0 * min_note_sec:
        return 1
    levels = int(math.floor(math.log2(dur / min_note_sec)))
    return max(1, 1 << levels)


def preflight_lyric_reflow(
    phrase: dict[str, Any],
    new_lyrics: str,
    *,
    next_phrase_start: float | None = None,
    min_note_sec: float = MIN_SPLIT_DURATION,
) -> dict[str, Any]:
    """Pre-check how many characters a phrase can hold without truncating or crossing next_phrase_start."""
    chars = extract_singable_chars(new_lyrics)
    requested = len(chars)
    p_start = float(phrase.get("start") or 0.0)
    raw_end = float(phrase.get("end") or p_start)
    upper_bound = min(raw_end, float(next_phrase_start)) if next_phrase_start is not None else raw_end
    upper_bound = max(p_start, upper_bound)

    notes = phrase.get("notes") or []
    active_notes = [n for n in notes if n.get("type") != "rest"]
    crosses_next = bool(
        next_phrase_start is not None
        and (
            raw_end > float(next_phrase_start) + 1e-4
            or any(float(n.get("end") or 0.0) > float(next_phrase_start) + 1e-4 for n in notes)
        )
    )

    if active_notes:
        current_slots = len(active_notes)
        max_capacity = 0
        for n in active_notes:
            ns = max(p_start, float(n.get("start") or p_start))
            ne = min(upper_bound, float(n.get("end") or ns))
            max_capacity += _note_split_capacity(max(0.0, ne - ns), min_note_sec=min_note_sec)
    else:
        current_slots = 0
        avail = max(0.0, upper_bound - p_start)
        max_capacity = int(math.floor(avail / min_note_sec)) if avail >= min_note_sec else 0

    overflow = max(0, requested - max_capacity)
    lang = detect_lyrics_language("".join(chars), requested_language=str(phrase.get("lyrics_language") or ""))
    unsupported_chars = [ch for ch in chars if not re.fullmatch(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", ch)]
    min_required_dur = round(requested * min_note_sec, 3)
    cur_dur = round(max(0.0, upper_bound - p_start), 3)

    warnings_parts: list[str] = []
    if requested == 0:
        warnings_parts.append("请输入有效歌词后再改词。")
    if overflow > 0:
        warnings_parts.append(
            f"当前句时间区间 [{p_start:.2f}s, {upper_bound:.2f}s] 最多容纳 {max_capacity} 字，"
            f"新歌词共 {requested} 字（超出 {overflow} 字），请精简字数或调整句尾范围（至少需 {min_required_dur:.2f}s）。"
        )
    if unsupported_chars:
        warnings_parts.append(
            f"检测到不支持普通话重唱的字符（{''.join(unsupported_chars[:8])}），建议改用汉字或仅重跑 RVC。"
        )
    if crosses_next and next_phrase_start is not None:
        warnings_parts.append(f"原音符结束位置接近或越过下一句起点（{float(next_phrase_start):.2f}s），已限定最大边界。")

    ok = requested > 0 and overflow == 0 and not unsupported_chars
    return {
        "ok": ok,
        "requested_chars": requested,
        "current_slots": current_slots,
        "max_capacity": max_capacity,
        "overflow_chars": overflow,
        "warning": " ".join(warnings_parts),
        "adjustable_range": {
            "start": round(p_start, 3),
            "end": round(raw_end, 3),
            "max_end": round(upper_bound, 3),
            "current_duration": cur_dur,
            "min_required_duration": min_required_dur,
            "recommended_max_chars": max_capacity,
        },
        "crosses_next_phrase": crosses_next,
        "lyrics_language": lang,
        "unsupported_chars": unsupported_chars,
    }


def reflow_phrase_notes(
    phrase: dict[str, Any],
    new_lyrics: str,
    *,
    next_phrase_start: float | None = None,
    mark_confirmed: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reflow a single phrase's notes to fit `new_lyrics` with arbitrary add/remove chars.

    Rules (Section 4.4.2 + Q04 boundary safety):
      - K == M_lyric: keep slurs intact, 1:1 replace lyric chars & pinyin.
      - K > M_lyric (Add):
          1) Convert longest existing `slur` ("-") notes to `lyric` first.
          2) Split longest notes (>0.35s preferred, >=0.24s fallback) in half while
             keeping each resulting note >= 0.12s.
      - K < M_lyric (Remove):
          1) Merge adjacent same-pitch short fragment notes if possible.
          2) Convert trailing / shortest transitional lyric notes into `slur` ("-").
      - Never allows any note or phrase end to cross `next_phrase_start`.
    """
    updated = copy.deepcopy(phrase)
    phrase_id = str(updated.get("id") or "phr")
    p_start = float(updated.get("start") or 0.0)
    raw_end = float(updated.get("end") or p_start)
    upper_bound = min(raw_end, float(next_phrase_start)) if next_phrase_start is not None else None
    notes: list[dict[str, Any]] = [copy.deepcopy(n) for n in (updated.get("notes") or [])]

    if upper_bound is not None:
        updated["end"] = round(max(p_start, upper_bound), 4)
        for n in notes:
            if float(n.get("end") or 0.0) > upper_bound:
                n["end"] = round(upper_bound, 4)
            if float(n.get("start") or 0.0) > float(n.get("end") or 0.0):
                n["start"] = float(n.get("end") or 0.0)

    chars = extract_singable_chars(new_lyrics)
    k = len(chars)
    updated["new_lyrics"] = "".join(chars)
    updated["dirty"] = True
    lang = detect_lyrics_language("".join(chars), requested_language=str(updated.get("lyrics_language") or ""))
    updated["lyrics_language"] = lang
    updated["lyrics_revision"] = int(phrase.get("lyrics_revision") or 0) + 1
    if mark_confirmed and k > 0:
        updated["lyrics_source"] = "confirmed"
        updated["lyrics_confirmed"] = True
        updated["pronunciation_verified"] = bool(lang == "zh")

    if not notes:
        if k > 0:
            p_end = float(updated.get("end") or (p_start + k * 0.35))
            if upper_bound is not None:
                p_end = min(p_end, upper_bound)
            avail = max(0.05, p_end - p_start)
            step = avail / k if upper_bound is not None else max(MIN_SPLIT_DURATION, avail / k)
            pinyins, tones = lyrics_to_pinyins(chars)
            notes = [
                {
                    "id": f"{phrase_id}_n{i + 1:03d}",
                    "start": round(p_start + i * step, 3),
                    "end": round(min(p_end, p_start + (i + 1) * step) if upper_bound is not None else (p_start + (i + 1) * step), 3),
                    "midi": 60,
                    "char": ch,
                    "pinyin": py,
                    "tone": int(tones[i]) if i < len(tones) else 5,
                    "type": "lyric",
                }
                for i, (ch, py) in enumerate(zip(chars, pinyins))
            ]
            updated["notes"] = notes
            if notes:
                updated["end"] = min(float(notes[-1]["end"]), upper_bound) if upper_bound is not None else float(notes[-1]["end"])
            return updated, detect_daozi_warnings(notes, tones)
        return updated, []

    if k == 0:
        for n in notes:
            if n.get("type") != "rest":
                n["type"] = "rest"
                n["char"] = ""
                n["pinyin"] = ""
        updated["notes"] = _renumber_note_ids(phrase_id, notes)
        return updated, []

    active_indices = [i for i, n in enumerate(notes) if n.get("type") != "rest"]
    lyric_indices = [i for i in active_indices if notes[i].get("type") == "lyric"]
    m_lyric = len(lyric_indices)

    # Case 1: Add characters (K > M_lyric)
    if k > m_lyric:
        deficit = k - m_lyric
        # Step 1a: Promote existing slurs from longest to shortest
        slur_indices = [i for i in active_indices if notes[i].get("type") == "slur"]
        slur_indices.sort(
            key=lambda i: float(notes[i]["end"]) - float(notes[i]["start"]),
            reverse=True,
        )
        for idx in slur_indices:
            if deficit <= 0:
                break
            notes[idx]["type"] = "lyric"
            deficit -= 1

        # Step 1b: Split longest notes in half (>0.35s first, then >=0.24s) respecting 0.12s min
        while deficit > 0:
            candidates = [
                (i, float(notes[i]["end"]) - float(notes[i]["start"]))
                for i in range(len(notes))
                if notes[i].get("type") in ("lyric", "slur")
            ]
            # Prefer > 0.35s
            preferred = [c for c in candidates if c[1] > 0.35]
            pool = preferred if preferred else [c for c in candidates if c[1] >= 2.0 * MIN_SPLIT_DURATION]
            if not pool:
                break
            split_idx, dur = max(pool, key=lambda x: x[1])
            orig = notes[split_idx]
            mid_t = round(float(orig["start"]) + dur / 2.0, 4)
            left = copy.deepcopy(orig)
            left["end"] = mid_t
            left["type"] = "lyric"
            right = copy.deepcopy(orig)
            right["start"] = mid_t
            right["type"] = "lyric"
            notes[split_idx : split_idx + 1] = [left, right]
            deficit -= 1

    # Case 2: Remove characters (K < M_lyric)
    elif k < m_lyric:
        surplus = m_lyric - k
        # Step 2a: Merge adjacent same-pitch short lyric notes (<= 0.30s) first
        i = 0
        while surplus > 0 and i < len(notes) - 1:
            n1, n2 = notes[i], notes[i + 1]
            if (
                n1.get("type") == "lyric"
                and n2.get("type") == "lyric"
                and int(n1.get("midi") or 0) == int(n2.get("midi") or -1)
                and (float(n2["start"]) - float(n1["end"])) <= 0.05
                and (float(n2["end"]) - float(n2["start"])) <= 0.30
            ):
                n1["end"] = n2["end"]
                notes.pop(i + 1)
                surplus -= 1
                continue
            i += 1

        # Step 2b: Convert trailing / shortest non-first lyric notes into slurs ("-")
        while surplus > 0:
            cur_lyrics = [idx for idx, n in enumerate(notes) if n.get("type") == "lyric"]
            if len(cur_lyrics) <= k or len(cur_lyrics) <= 1:
                break
            # Never convert the very first lyric note into a slur; pick shortest among remaining
            # with slight preference for trailing notes
            removable = cur_lyrics[1:]
            victim = min(
                removable,
                key=lambda idx: (
                    float(notes[idx]["end"]) - float(notes[idx]["start"]),
                    -idx,
                ),
            )
            notes[victim]["type"] = "slur"
            notes[victim]["char"] = "-"
            notes[victim]["pinyin"] = "-"
            surplus -= 1

    # Assign chars and pinyins 1:1 to all `lyric` notes
    final_lyric_indices = [idx for idx, n in enumerate(notes) if n.get("type") == "lyric"]
    # Truncate or pad if extreme short notes prevented further splitting
    use_chars = chars[: len(final_lyric_indices)]
    pinyins, tones = lyrics_to_pinyins(use_chars)

    for pos, note_idx in enumerate(final_lyric_indices):
        if pos < len(use_chars):
            notes[note_idx]["char"] = use_chars[pos]
            notes[note_idx]["pinyin"] = pinyins[pos]
            notes[note_idx]["tone"] = int(tones[pos]) if pos < len(tones) else 5
            notes[note_idx]["type"] = "lyric"
        else:
            notes[note_idx]["char"] = "-"
            notes[note_idx]["pinyin"] = "-"
            notes[note_idx]["tone"] = 0
            notes[note_idx]["type"] = "slur"

    for n in notes:
        if n.get("type") == "slur":
            n["char"] = "-"
            n["pinyin"] = "-"
            n["tone"] = 0
        if upper_bound is not None and float(n.get("end") or 0.0) > upper_bound:
            n["end"] = round(upper_bound, 4)

    orig_clean = "".join(extract_singable_chars(str(phrase.get("orig_lyrics") or "")))
    new_clean = "".join(use_chars)
    updated["lyric_modified"] = bool(orig_clean and new_clean != orig_clean)
    updated["notes"] = _renumber_note_ids(phrase_id, notes)
    if notes and upper_bound is not None:
        updated["end"] = round(min(upper_bound, max(float(n["end"]) for n in notes)), 4)
    warnings = detect_daozi_warnings(updated["notes"], tones)
    return updated, warnings


def reflow_score_phrase(
    score: dict[str, Any],
    phrase_id: str,
    new_lyrics: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Update a target phrase inside a full `VocalScore` dict without crossing the next phrase."""
    out = copy.deepcopy(score)
    phrases = out.get("phrases") or []
    for idx, phr in enumerate(phrases):
        if str(phr.get("id")) == str(phrase_id):
            next_start = float(phrases[idx + 1]["start"]) if (idx + 1 < len(phrases) and phrases[idx + 1].get("start") is not None) else None
            new_phr, warnings = reflow_phrase_notes(phr, new_lyrics, next_phrase_start=next_start)
            phrases[idx] = new_phr
            out["phrases"] = phrases
            return out, warnings
    raise KeyError(f"Phrase not found: {phrase_id}")


def plan_bounded_lyric_edit(
    phrase: dict[str, Any],
    new_lyrics: str,
    *,
    edit_start: float | None = None,
    edit_end: float | None = None,
    next_phrase_start: float | None = None,
    crossfade_ms: float = 18.0,
    min_note_sec: float = MIN_SPLIT_DURATION,
) -> dict[str, Any]:
    """Plan and validate a bounded sub-phrase lyric edit (Q11).

    Rules:
      - Keeps `[edit_start, edit_end]` strictly within `[phrase.start, min(phrase.end, next_phrase_start)]`.
      - Declares explicit effective boundary including crossfade.
      - Same char count -> recommends comparing F0 and MIDI (`compare_f0_midi`).
      - Added/removed chars -> prioritizes MIDI duration allocation (`midi_priority`).
      - Explicitly rejects unreasonable density (`code="density_exceeded"`), never truncates chars,
        never crosses `next_phrase_start`, and never zero-pads gaps.
    """
    p_start = float(phrase.get("start") or 0.0)
    raw_end = float(phrase.get("end") or p_start)
    upper_bound = min(raw_end, float(next_phrase_start)) if next_phrase_start is not None else raw_end
    upper_bound = max(p_start, upper_bound)

    req_start = p_start if edit_start is None else float(edit_start)
    req_end = upper_bound if edit_end is None else float(edit_end)
    if req_start < p_start - 1e-4 or req_end > upper_bound + 1e-4 or req_end <= req_start + 1e-4:
        return {
            "ok": False,
            "code": "invalid_boundary",
            "warning": f"限定改词区间 [{req_start:.2f}s, {req_end:.2f}s] 超出本句合法范围 [{p_start:.2f}s, {upper_bound:.2f}s]。",
            "requested_chars": len(extract_singable_chars(new_lyrics)),
            "orig_selection_chars": 0,
            "max_capacity": 0,
            "overflow_chars": 0,
            "recommended_mode": "midi_priority",
            "candidate_methods": ["resing_midi"],
            "effective_boundary": {
                "edit_start_sec": round(req_start, 4),
                "edit_end_sec": round(req_end, 4),
                "crossfade_ms": float(crossfade_ms),
                "crossfade_included": True,
                "phrase_start_sec": round(p_start, 4),
                "phrase_end_sec": round(upper_bound, 4),
                "next_phrase_start_sec": round(float(next_phrase_start), 4) if next_phrase_start is not None else None,
            },
        }

    eff_start = max(p_start, req_start)
    eff_end = min(upper_bound, req_end)
    notes = phrase.get("notes") or []
    sel_notes: list[dict[str, Any]] = []
    for n in notes:
        ns = float(n.get("start") or p_start)
        ne = float(n.get("end") or ns)
        mid = 0.5 * (ns + ne)
        if eff_start - 1e-4 <= mid <= eff_end + 1e-4:
            sel_notes.append(copy.deepcopy(n))

    orig_sel_lyric_notes = [n for n in sel_notes if n.get("type") == "lyric"]
    orig_sel_text = "".join(str(n.get("char") or "") for n in orig_sel_lyric_notes if str(n.get("char") or "") not in ("", "-"))
    orig_sel_count = len(extract_singable_chars(orig_sel_text)) if orig_sel_text else len(orig_sel_lyric_notes)

    sub_phrase = {
        "id": str(phrase.get("id") or "phr"),
        "start": eff_start,
        "end": eff_end,
        "orig_lyrics": orig_sel_text,
        "lyrics_language": str(phrase.get("lyrics_language") or ""),
        "notes": sel_notes,
    }
    pf = preflight_lyric_reflow(
        sub_phrase,
        new_lyrics,
        next_phrase_start=eff_end,
        min_note_sec=min_note_sec,
    )
    requested = int(pf["requested_chars"])
    overflow = int(pf["overflow_chars"])

    # Same char count compares F0 & MIDI; add/remove prioritizes MIDI duration allocation
    if orig_sel_count > 0 and requested == orig_sel_count:
        recommended_mode = "compare_f0_midi"
        candidate_methods = ["resing_f0", "resing_midi"]
    else:
        recommended_mode = "midi_priority"
        candidate_methods = ["resing_midi", "resing_f0"]

    code = "ok"
    if not pf["ok"]:
        if requested == 0:
            code = "empty_lyrics"
        elif overflow > 0:
            code = "density_exceeded"
        elif pf.get("unsupported_chars"):
            code = "phoneme_unsupported"
        else:
            code = "preflight_failed"

    return {
        **pf,
        "code": code,
        "orig_selection_chars": orig_sel_count,
        "char_delta": requested - orig_sel_count,
        "recommended_mode": recommended_mode,
        "candidate_methods": candidate_methods,
        "effective_boundary": {
            "edit_start_sec": round(eff_start, 4),
            "edit_end_sec": round(eff_end, 4),
            "crossfade_ms": float(crossfade_ms),
            "crossfade_included": True,
            "phrase_start_sec": round(p_start, 4),
            "phrase_end_sec": round(upper_bound, 4),
            "next_phrase_start_sec": round(float(next_phrase_start), 4) if next_phrase_start is not None else None,
        },
        "selected_note_count": len(sel_notes),
    }


def reflow_bounded_phrase_selection(
    phrase: dict[str, Any],
    new_lyrics: str,
    *,
    edit_start: float | None = None,
    edit_end: float | None = None,
    next_phrase_start: float | None = None,
    mark_confirmed: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reflow ONLY notes inside `[edit_start, edit_end]` of a phrase, keeping unselected notes untouched.

    Raises ValueError if density or boundary validation fails (never truncates or crosses next phrase).
    """
    plan = plan_bounded_lyric_edit(
        phrase,
        new_lyrics,
        edit_start=edit_start,
        edit_end=edit_end,
        next_phrase_start=next_phrase_start,
    )
    if not plan["ok"]:
        raise ValueError(plan.get("warning") or f"限定区间改词校验失败 ({plan.get('code')})")

    eff_start = float(plan["effective_boundary"]["edit_start_sec"])
    eff_end = float(plan["effective_boundary"]["edit_end_sec"])
    p_start = float(phrase.get("start") or 0.0)
    updated = copy.deepcopy(phrase)
    notes = [copy.deepcopy(n) for n in (updated.get("notes") or [])]

    prefix: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    suffix: list[dict[str, Any]] = []
    for n in notes:
        ns = float(n.get("start") or p_start)
        ne = float(n.get("end") or ns)
        mid = 0.5 * (ns + ne)
        if mid < eff_start - 1e-4:
            prefix.append(n)
        elif mid <= eff_end + 1e-4:
            selected.append(n)
        else:
            suffix.append(n)

    sub_phrase = {
        "id": str(updated.get("id") or "phr"),
        "start": eff_start,
        "end": eff_end,
        "orig_lyrics": "".join(str(n.get("char") or "") for n in selected if n.get("type") == "lyric"),
        "lyrics_language": str(updated.get("lyrics_language") or ""),
        "notes": selected,
    }
    reflowed_sub, _ = reflow_phrase_notes(
        sub_phrase,
        new_lyrics,
        next_phrase_start=eff_end,
        mark_confirmed=mark_confirmed,
    )
    # Guarantee no character was truncated
    req_chars = extract_singable_chars(new_lyrics)
    actual_sub_chars = [
        str(n.get("char") or "")
        for n in (reflowed_sub.get("notes") or [])
        if n.get("type") == "lyric" and str(n.get("char") or "") not in ("", "-")
    ]
    if len(actual_sub_chars) != len(req_chars):
        raise ValueError(
            f"限定区间 [{eff_start:.2f}s, {eff_end:.2f}s] 无法完整容纳全部 {len(req_chars)} 字（仅可分配 {len(actual_sub_chars)} 字），已拒绝截字。"
        )

    combined_notes = _renumber_note_ids(str(updated.get("id") or "phr"), prefix + (reflowed_sub.get("notes") or []) + suffix)
    full_lyrics = "".join(
        str(n.get("char") or "")
        for n in combined_notes
        if n.get("type") == "lyric" and str(n.get("char") or "") not in ("", "-")
    )
    updated["notes"] = combined_notes
    updated["new_lyrics"] = full_lyrics
    updated["dirty"] = True
    updated["lyric_modified"] = True
    updated["lyrics_revision"] = int(phrase.get("lyrics_revision") or 0) + 1
    if mark_confirmed and full_lyrics:
        updated["lyrics_source"] = "confirmed"
        updated["lyrics_confirmed"] = True
    updated["last_bounded_edit"] = plan["effective_boundary"]

    _, all_tones = lyrics_to_pinyins(extract_singable_chars(full_lyrics))
    return updated, detect_daozi_warnings(combined_notes, all_tones)


def reflow_score_bounded_phrase(
    score: dict[str, Any],
    phrase_id: str,
    new_lyrics: str,
    *,
    edit_start: float | None = None,
    edit_end: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply a bounded sub-phrase lyric edit inside a full `VocalScore` dict."""
    out = copy.deepcopy(score)
    phrases = out.get("phrases") or []
    for idx, phr in enumerate(phrases):
        if str(phr.get("id")) == str(phrase_id):
            next_start = (
                float(phrases[idx + 1]["start"])
                if (idx + 1 < len(phrases) and phrases[idx + 1].get("start") is not None)
                else None
            )
            new_phr, warnings = reflow_bounded_phrase_selection(
                phr,
                new_lyrics,
                edit_start=edit_start,
                edit_end=edit_end,
                next_phrase_start=next_start,
            )
            phrases[idx] = new_phr
            out["phrases"] = phrases
            return out, warnings
    raise KeyError(f"Phrase not found: {phrase_id}")

