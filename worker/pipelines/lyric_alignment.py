"""Calibrate suggested lyrics using *independent*, local ASR on the dry take.

Provider row times, notes and F0 alone are not evidence of what was sung. Accept
only coherent, unique lexical anchors. Unmatched/ambiguous cues remain suggestions.
All times are absolute seconds in the submitted local recording.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import math
from statistics import median
import unicodedata
from typing import Any

MAX_CUES = 4096
MAX_LINE = 1024
TOLERANCE = 0.85


def text_key(s: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKC', s).casefold() if c.isalnum())


def assessment(status: str, source: str, level: str, reason: str) -> dict[str, Any]:
    return dict(status=status, source=source, level=level, reason=reason,
                confidence='high' if status == 'aligned' else 'none' if status == 'missing' else 'low')


def calibrate(rows: list[dict], observations: list[dict], duration: float, *, timed: bool) -> tuple[list[dict], dict]:
    """Map supplied rows onto verified local ASR line onsets; never warp/copy a chorus.

    Cropping before/after the corresponding take is allowed. A time discontinuity
    (version/edits), ambiguous anchors, or sparse evidence cannot establish a
    global offset. For untimed text only observed unique lines are used.
    """
    meta = dict(schema=1, status='needs_review', source='local_asr', offset_sec=None,
                anchor_count=0, reason='no_lexical_anchors')
    if (not rows or len(rows) > MAX_CUES or len(observations) > MAX_CUES
            or any(len(str(r.get('text', ''))) > MAX_LINE for r in rows + observations)):
        meta['reason'] = 'input_out_of_bounds'
        return [], meta
    rows = [dict(r) for r in rows]
    obs = [r for r in observations if 0 <= r['start'] < duration and math.isfinite(r['start'])]
    rkeys = [text_key(str(r['text'])) for r in rows]
    okeys = [text_key(str(r['text'])) if not r.get("weak") else "" for r in obs]
    rc, oc = Counter(rkeys), Counter(okeys)
    os_by_key = defaultdict(list)
    for j, k in enumerate(okeys):
        os_by_key[k].append(j)
    # Short/common syllables (嗯/啦/oh) cannot establish offset. Repeated choruses
    # are not anchors even when their number of occurrences happens to match.
    anchors = [(i, os_by_key[k][0]) for i, k in enumerate(rkeys)
               if len(k) >= 3 and len(set(k)) >= 2 and rc[k] == 1 and oc[k] == 1]
    meta['anchor_count'] = len(anchors)
    pairs = {}
    reason = 'insufficient_unique_anchors'
    if len(anchors) >= 2 and all(a[1] < b[1] for a, b in zip(anchors, anchors[1:])):
        offset = 0.
        spread = obs[anchors[-1][1]]['start'] - obs[anchors[0][1]]['start']
        if timed:
            offsets = [obs[j]['start'] - rows[i]['start'] for i, j in anchors]
            offset = median(offsets)
            agrees = all(abs(x - offset) <= TOLERANCE for x in offsets)
        else:
            agrees = True
        if not agrees or spread < 2:
            reason = 'inconsistent_offsets_or_version'
        else:
            candidates = set()
            for i, j in anchors:
                pairs[i] = j
            # Repeated rows are eligible only if their text AND corrected timing
            # identify one distinct local occurrence, and no other row claims it.
            if timed:
                js_by_time = {k: [obs[j]['start'] for j in js] for k, js in os_by_key.items()}
                bounds = (anchors[0][0], anchors[-1][0])
                for i, k in enumerate(rkeys):
                    if i in pairs or not bounds[0] < i < bounds[1] or not k:
                        continue
                    t = rows[i]['start'] + offset
                    times = js_by_time.get(k, [])
                    lo, hi = bisect_left(times, t - TOLERANCE), bisect_right(times, t + TOLERANCE)
                    if hi == lo + 1:
                        candidates.add((i, os_by_key[k][lo]))
            counts = Counter(pairs.values())
            counts.update(j for i, j in candidates)
            pairs.update((i, j) for i, j in candidates if counts[j] == 1)
            # Constrain matches to local recording. A few matching stock lines
            # alone in an otherwise different version must not bless the document.
            in_take = [i for i, r in enumerate(rows) if not timed or 0 <= r['start'] + offset < duration]
            min_cov = 0.60
            positions = sorted(pairs.items())
            if (not in_take or len(pairs) < min_cov * len(in_take)
                    or len(pairs) < min_cov * len(obs)
                    or any(a[1] >= b[1] for a, b in zip(positions, positions[1:]))):
                pairs.clear()
                reason = 'insufficient_coverage_or_version'
            else:
                reason = 'consistent_lexical_anchors'
                meta['offset_sec'] = round(offset, 3) if timed else None
                meta['status'] = 'aligned' if len(pairs) == len(in_take) else 'partial'
    elif anchors:
        reason = 'insufficient_or_reordered_anchors'
    meta['reason'] = reason
    # Do not place unmatched supplied lines by index. The local ASR row is
    # still returned for display/review, never confirmed.
    by_obs = {j: i for i, j in pairs.items()}
    result = []
    for j, o in enumerate(obs):
        end = min(duration, o['end'], obs[j+1]['start'] if j + 1 < len(obs) else duration)
        if end <= o['start']:
            continue
        i = by_obs.get(j)
        result.append(dict(start=o['start'], end=end, text=rows[i]['text'] if i is not None else o['text'],
                           matched=i is not None, row_index=i, observation_text=o['text']))
    return result, meta


def resegment_observations(rows: list[dict], observed: list[dict]) -> list[dict]:
    """Recover provider line breaks only at actual Whisper word boundaries.

    Whisper often returns an entire couplet as one segment. Splitting it in
    proportion to character count invents timings. Instead require the entire
    locally heard transcript to occur exactly once, consecutively, bounded by
    complete reference lines (crop allowed). Otherwise use the original ASR.
    """
    if not rows or not observed or len(rows) > MAX_CUES or len(observed) > MAX_CUES:
        return observed
    keys = [text_key(r['text']) for r in rows]
    if any(not k or len(k) > MAX_LINE for k in keys) or sum(map(len, keys)) > 32768:
        return observed
    tokens = []
    for segment in observed:
        words = segment.get('words') or []
        if (not words or len(words) > MAX_LINE
                or ''.join(text_key(w['text']) for w in words) != text_key(segment['text'])):
            return observed
        tokens.extend((key, w['start'], w['end'], bool(segment.get('weak') or w.get('weak')))
                      for w in words if (key := text_key(w['text'])))
    if not tokens or len(tokens) > 32768:
        return observed
    if (not all(math.isfinite(s) and math.isfinite(e) and 0 <= s < e for _,s,e,_ in tokens)
            or any(a[2] > b[1]+0.001 for a,b in zip(tokens,tokens[1:]))):
        return observed
    reference = ''.join(keys)
    heard = ''.join(w for w,_,_,_ in tokens)
    pos = reference.find(heard)
    if pos < 0 or reference.find(heard,pos+1) >= 0:
        return observed
    cuts = [0]
    for k in keys:
        cuts.append(cuts[-1]+len(k))
    first = bisect_left(cuts,pos)
    last = bisect_left(cuts,pos+len(heard))
    if cuts[first] != pos or cuts[last] != pos+len(heard):
        return observed
    cursor = 0
    boundaries = {pos: 0}
    for i,(txt,_,_,_) in enumerate(tokens,1):
        cursor += len(txt)
        boundaries[pos+cursor] = i
    if any(cut not in boundaries for cut in cuts[first:last+1]):
        return observed
    result = []
    for i in range(first,last):
        interval = tokens[boundaries[cuts[i]]:boundaries[cuts[i+1]]]
        # A long silence inside a candidate line is a warning, not a license
        # to stretch a lyric across an instrumental break.
        if not interval or any(b[1]-a[2] > 2.5 for a,b in zip(interval,interval[1:])):
            return observed
        result.append(dict(text=''.join(t[0] for t in interval),start=interval[0][1],end=interval[-1][2],
                           weak=any(t[3] for t in interval)))
    return result
