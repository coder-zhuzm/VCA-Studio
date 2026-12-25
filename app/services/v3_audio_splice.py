"""Lightweight PCM candidate splice utility for V3 versioned exports (lives in app/, zero worker imports).

Splices user-approved candidate B clips onto an immutable copy of direct vocal A with smooth
short raised-cosine crossfades at low-energy boundaries, leaving direct vocal A byte-for-byte untouched
and recording exact replacement trace for auditability.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _linear_resample_mono(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(wav) == 0:
        return wav.astype(np.float32)
    dst_len = max(1, int(round(len(wav) * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)


def splice_candidates_onto_direct_a(
    *,
    direct_vocal_a_path: Path,
    replacements: list[dict[str, Any]],
    output_path: Path,
    crossfade_ms: float = 18.0,
) -> dict[str, Any]:
    """Splice selected candidate clips onto a copy of `direct_vocal_a_path` and write atomically.

    Samples outside `[start - crossfade, end + crossfade]` of every replaced phrase are bit-identical
    to `direct_vocal_a_path`.
    """
    base_wav, sr = sf.read(str(direct_vocal_a_path), dtype="float32")
    is_stereo = base_wav.ndim == 2
    out = base_wav.copy()
    n_total = out.shape[0]
    fade_n = max(4, int(round(sr * (crossfade_ms / 1000.0))))
    trace: list[dict[str, Any]] = []

    for rep in sorted(replacements, key=lambda r: float(r.get("start", 0.0))):
        c_path = Path(str(rep["wav_path"]))
        if not c_path.is_file():
            continue
        p_start = max(0.0, float(rep.get("start", 0.0)))
        p_end = max(p_start, float(rep.get("end", p_start)))
        s0 = min(n_total, max(0, int(round(p_start * sr))))
        s1 = min(n_total, max(s0, int(round(p_end * sr))))
        if s1 <= s0:
            continue

        clip, c_sr = sf.read(str(c_path), dtype="float32")
        if clip.ndim > 1:
            clip = np.mean(clip, axis=1)
        if c_sr != sr:
            clip = _linear_resample_mono(clip, c_sr, sr)

        seg_len = s1 - s0
        if len(clip) > seg_len:
            clip = clip[:seg_len]
        elif len(clip) < seg_len:
            # Preserve the tail of A instead of replacing it with zero padding.
            seg_len = len(clip)
            if not seg_len:
                continue
            s1 = s0 + seg_len

        # Build smooth raised-cosine mask strictly inside [s0, s1] so outside samples stay untouched
        f = min(fade_n, seg_len // 3)
        mask = np.ones(seg_len, dtype=np.float32)
        if f > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
            mask[:f] = ramp
            mask[-f:] = ramp[::-1]

        if is_stereo:
            clip_2d = np.repeat(clip[:, None], out.shape[1], axis=1)
            mask_2d = mask[:, None]
            out[s0:s1] = out[s0:s1] * (1.0 - mask_2d) + clip_2d * mask_2d
        else:
            out[s0:s1] = out[s0:s1] * (1.0 - mask) + clip * mask

        trace.append(
            {
                "phrase_id": str(rep.get("phrase_id") or ""),
                "take_id": str(rep.get("take_id") or ""),
                "content_digest": str(rep.get("content_digest") or ""),
                "action": str(rep.get("action") or "resing_f0"),
                "start_sec": round(s0 / float(sr), 4),
                "end_sec": round(s1 / float(sr), 4),
                "start_sample": int(s0),
                "end_sample_exclusive": int(s1),
                "crossfade_ms": crossfade_ms,
                "candidate_path": str(c_path),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp.wav")
    try:
        sf.write(str(tmp_path), out.astype(np.float32), sr, subtype="PCM_16")
        os.replace(str(tmp_path), str(output_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    from vca_candidate import detect_audio_artifacts

    seam_positions: list[int] = []
    for item in trace:
        seam_positions.append(int(item["start_sample"]))
        seam_positions.append(int(item["end_sample_exclusive"]))
    seam_art = detect_audio_artifacts(out, sr, seam_samples=seam_positions) if seam_positions else {"seam_pop": False, "seam_jump_max": 0.0}

    return {
        "output_path": str(output_path),
        "samplerate": int(sr),
        "duration_sec": round(n_total / float(sr), 3) if sr > 0 else 0.0,
        "replaced_count": len(trace),
        "whole_track_gain_applied": False,
        "seam_check": {
            "seam_pop_detected": bool(seam_art.get("seam_pop")),
            "seam_jump_max": float(seam_art.get("seam_jump_max") or 0.0),
            "checked_seams": len(seam_positions),
        },
        "trace": trace,
    }
