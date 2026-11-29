"""Smart pitch advisor (Section 4.3 / P1-3).

Computes recommended `transpose_vocal_semitones` and `transpose_inst_semitones`
based on the target singer's vocal range percentiles (`model_profile.json`) and
the original song's vocal pitch distribution (`score.json`).
"""

from __future__ import annotations

import math
from typing import Any


def hz_to_midi(hz: float) -> float:
    if hz <= 0:
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def _extract_song_midi_percentiles(score: dict[str, Any]) -> dict[str, float]:
    midis: list[float] = []
    for phrase in score.get("phrases") or []:
        for note in phrase.get("notes") or []:
            if note.get("type") != "rest" and note.get("midi"):
                midis.append(float(note["midi"]))

    if not midis:
        f0_ref = score.get("f0_reference") or {}
        hz_list = f0_ref.get("hz") or []
        midis = [hz_to_midi(float(h)) for h in hz_list if float(h) > 40.0]

    if not midis:
        return {}

    midis.sort()
    n = len(midis)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return round(midis[idx], 2)

    return {
        "p05": pct(5),
        "p15": pct(15),
        "p50": pct(50),
        "p85": pct(85),
        "p95": pct(95),
    }


def _extract_model_midi_percentiles(model_profile: dict[str, Any]) -> dict[str, float]:
    midi_block = model_profile.get("midi_percentiles") or {}
    if midi_block and "p50" in midi_block:
        return {k: float(v) for k, v in midi_block.items()}
    hz_block = model_profile.get("hz_percentiles") or {}
    if hz_block and "p50" in hz_block:
        return {k: round(hz_to_midi(float(v)), 2) for k, v in hz_block.items() if float(v) > 0}
    return {}


def advise_pitch_shift(
    model_profile: dict[str, Any],
    score: dict[str, Any],
    *,
    max_inst_shift: int = 5,
) -> dict[str, Any]:
    """Recommend optimal vocal and instrumental semitone shifts.

    Strategy:
      - Align song median (p50) to singer comfort median (p50), while checking p95/p05
        headroom against singer's p95/p05.
      - Prefer keeping instrumental shift within [-max_inst_shift, +max_inst_shift]
        to preserve accompaniment audio quality.
      - If ideal vocal shift is large (e.g. cross-gender ~±12 semitones), shift vocal
        by an octave (±12) plus a small instrumental tweak so both stay natural.
    """
    song_pct = _extract_song_midi_percentiles(score)
    model_pct = _extract_model_midi_percentiles(model_profile)

    if not song_pct or not model_pct:
        return {
            "transpose_vocal_semitones": 0,
            "transpose_inst_semitones": 0,
            "is_cross_gender": False,
            "comfort_score": 1.0,
            "song_range_midi": song_pct,
            "model_range_midi": model_pct,
            "reason": "缺少歌手音域档案或原曲扒谱音高，默认保持原调 (0 半音)。",
        }

    s_p05, s_p50, s_p95 = song_pct["p05"], song_pct["p50"], song_pct["p95"]
    m_p05, m_p50, m_p95 = model_pct["p05"], model_pct["p50"], model_pct["p95"]

    best_candidate: tuple[float, int, int] | None = None
    # Evaluate all musically valid (vocal_shift, inst_shift) where (vocal_shift - inst_shift) in {-12, 0, +12}
    for octave_offset in (-12, 0, 12):
        for inst_shift in range(-max_inst_shift, max_inst_shift + 1):
            vocal_shift = inst_shift + octave_offset
            shifted_p50 = s_p50 + vocal_shift
            shifted_p95 = s_p95 + vocal_shift
            shifted_p05 = s_p05 + vocal_shift

            # Penalty for exceeding singer's high/low comfort boundaries + distance from median + inst warp
            over_high = max(0.0, shifted_p95 - m_p95)
            under_low = max(0.0, m_p05 - shifted_p05)
            median_dist = abs(shifted_p50 - m_p50)
            inst_penalty = 0.25 * abs(inst_shift)
            cost = 2.5 * over_high + 2.0 * under_low + 1.0 * median_dist + inst_penalty

            if best_candidate is None or cost < best_candidate[0]:
                best_candidate = (cost, vocal_shift, inst_shift)

    assert best_candidate is not None
    cost, rec_vocal, rec_inst = best_candidate
    is_cross_gender = abs(rec_vocal - rec_inst) >= 6
    comfort_score = round(max(0.0, min(1.0, 1.0 - cost / 18.0)), 2)

    if is_cross_gender:
        direction = "升八度" if rec_vocal > rec_inst else "降八度"
        reason = (
            f"检测到跨音域翻唱（原曲中位 MIDI {s_p50:.1f} vs 歌手舒适中位 {m_p50:.1f}），"
            f"建议人声 {rec_vocal:+d} 半音（{direction}贴合音域）、伴奏 {rec_inst:+d} 半音。"
        )
    elif rec_inst == 0:
        reason = f"原曲音域（MIDI {s_p05:.0f}~{s_p95:.0f}）已在歌手舒适区内，建议保持原调。"
    else:
        reason = (
            f"为避开高/低音吃力区（原曲中位 MIDI {s_p50:.1f} → 歌手舒适中位 {m_p50:.1f}），"
            f"建议人声与伴奏同步 {rec_inst:+d} 半音。"
        )

    return {
        "transpose_vocal_semitones": int(rec_vocal),
        "transpose_inst_semitones": int(rec_inst),
        "is_cross_gender": is_cross_gender,
        "comfort_score": comfort_score,
        "song_range_midi": song_pct,
        "model_range_midi": model_pct,
        "reason": reason,
    }
