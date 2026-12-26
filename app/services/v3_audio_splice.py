"""Lightweight PCM candidate splice utility for V3 versioned exports (lives in app/, zero worker imports).

Splices user-approved candidate B clips onto an immutable copy of direct vocal A with smooth
short raised-cosine crossfades strictly inside `[start, end]`, preserving the original PCM
bit depth (PCM_16 / PCM_24 / PCM_32 / FLOAT) and channel layout (mono / stereo), leaving every
decoded sample outside the declared edit boundary bit-for-bit identical, and creating an explicit
lossless PCM_24 working copy when the source input format does not support direct PCM preservation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

_LOSSLESS_PCM_SUBTYPES = {"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}


def _linear_resample_mono(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(wav) == 0:
        return wav.astype(np.float64)
    dst_len = max(1, int(round(len(wav) * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, wav.astype(np.float64))


def prepare_lossless_pcm_working_copy(
    input_path: Path,
    working_copy_path: Path,
    *,
    fallback_subtype: str = "PCM_24",
) -> dict[str, Any]:
    """Preserve native PCM WAV inputs directly, or create an explicit lossless PCM_24 working copy for non-PCM inputs."""
    src = Path(input_path).expanduser().resolve()
    info = sf.info(str(src))
    src_format = str(info.format or "").upper()
    src_subtype = str(info.subtype or "").upper()
    if src_format == "WAV" and src_subtype in _LOSSLESS_PCM_SUBTYPES:
        return {
            "working_path": str(src),
            "created_working_copy": False,
            "source_format": src_format,
            "source_subtype": src_subtype,
            "working_format": "WAV",
            "working_subtype": src_subtype,
            "samplerate": int(info.samplerate),
            "channels": int(info.channels),
            "frames": int(info.frames),
        }

    wav, sr = sf.read(str(src), dtype="float64", always_2d=False)
    dst = Path(working_copy_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp.wav")
    try:
        sf.write(str(tmp), wav, int(sr), format="WAV", subtype=fallback_subtype)
        os.replace(str(tmp), str(dst))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    out_info = sf.info(str(dst))
    return {
        "working_path": str(dst),
        "created_working_copy": True,
        "source_format": src_format,
        "source_subtype": src_subtype,
        "working_format": "WAV",
        "working_subtype": str(out_info.subtype),
        "samplerate": int(out_info.samplerate),
        "channels": int(out_info.channels),
        "frames": int(out_info.frames),
    }


def splice_candidates_onto_direct_a(
    *,
    direct_vocal_a_path: Path,
    replacements: list[dict[str, Any]],
    output_path: Path,
    crossfade_ms: float = 18.0,
    source_window: tuple[float, float] | None = None,
    decision_order: bool = False,
) -> dict[str, Any]:
    """Splice selected candidate clips onto a copy of `direct_vocal_a_path` and write atomically.

    Preserves native PCM bit depth (16/24/32/float) and channel layout (mono/stereo) using float64
    working precision so every decoded sample outside `[modified_start_sample, modified_end_sample_exclusive]`
    is bit-for-bit identical to `direct_vocal_a_path`. Crossfades are contained strictly inside the
    declared modified boundaries and never claim the rewritten region itself is lossless.
    """
    src_info = sf.info(str(direct_vocal_a_path))
    src_format = str(src_info.format or "").upper()
    src_subtype = str(src_info.subtype or "").upper()
    preserved_subtype = src_subtype if (src_format == "WAV" and src_subtype in _LOSSLESS_PCM_SUBTYPES) else "PCM_24"

    # Read in float64 (53-bit mantissa > 24/32-bit PCM) so unedited samples round-trip bit-exact!
    # Bounded auditions render the same layer stack as an export, but only read
    # the enclosing source interval. Round absolute endpoints before subtracting.
    sr = src_info.samplerate
    origin, limit = (0, src_info.frames) if source_window is None else (
        max(0, round(source_window[0] * sr)), min(src_info.frames, round(source_window[1] * sr))
    )
    base_wav, sr = sf.read(str(direct_vocal_a_path), start=origin, stop=limit, dtype="float64", always_2d=False)
    is_stereo = base_wav.ndim == 2
    channels = int(base_wav.shape[1]) if is_stereo else 1
    out = base_wav.copy()
    n_total = int(out.shape[0])
    fade_n = max(4, int(round(sr * (crossfade_ms / 1000.0))))
    trace: list[dict[str, Any]] = []

    # An edit of an accepted edit is an overlay, not a chronological sort:
    # a later partial edit may start earlier than the layer it refines.
    for rep in (replacements if decision_order else sorted(replacements, key=lambda r: float(r.get("start", 0.0)))):
        c_path = Path(str(rep["wav_path"]))
        if not c_path.is_file():
            continue
        p_start = max(0.0, float(rep.get("start", 0.0)))
        p_end = max(p_start, float(rep.get("end", p_start)))
        s0 = min(n_total, max(0, int(round(p_start * sr)) - origin))
        s1 = min(n_total, max(s0, int(round(p_end * sr)) - origin))
        if s1 <= s0:
            continue

        clip, c_sr = sf.read(str(c_path), dtype="float64", always_2d=False)
        if clip.ndim > 1 and not is_stereo:
            clip = np.mean(clip, axis=1)
        if c_sr != sr:
            if clip.ndim == 2:
                cols = [_linear_resample_mono(clip[:, ch], c_sr, sr) for ch in range(clip.shape[1])]
                clip = np.stack(cols, axis=1)
            else:
                clip = _linear_resample_mono(clip, c_sr, sr)

        seg_len = s1 - s0
        clip_len = int(clip.shape[0])
        if clip_len > seg_len:
            clip = clip[:seg_len]
        elif clip_len < seg_len:
            # Preserve the tail of A instead of replacing it with zero padding.
            seg_len = clip_len
            if not seg_len:
                continue
            s1 = s0 + seg_len

        # Build smooth raised-cosine mask strictly inside [s0, s1] so outside samples stay bit-identical
        f = min(fade_n, seg_len // 3)
        mask = np.ones(seg_len, dtype=np.float64)
        if f > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float64)))
            mask[:f] = ramp
            mask[-f:] = ramp[::-1]

        if is_stereo:
            if clip.ndim == 1:
                clip_2d = np.repeat(clip[:, None], channels, axis=1)
            elif clip.shape[1] == channels:
                clip_2d = clip
            else:
                mono_c = np.mean(clip, axis=1)
                clip_2d = np.repeat(mono_c[:, None], channels, axis=1)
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
                "modified_start_sample": int(s0),
                "modified_end_sample_exclusive": int(s1),
                "crossfade_samples": int(f),
                "crossfade_ms": float(crossfade_ms),
                "crossfade_included_in_boundary": True,
                "candidate_path": str(c_path),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp.wav")
    try:
        sf.write(str(tmp_path), out, int(sr), format="WAV", subtype=preserved_subtype)
        os.replace(str(tmp_path), str(output_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    from vca_candidate import detect_audio_artifacts

    seam_positions: list[int] = []
    for item in trace:
        seam_positions.append(int(item["modified_start_sample"]))
        seam_positions.append(int(item["modified_end_sample_exclusive"]))
    seam_art = (
        detect_audio_artifacts(out.astype(np.float32), sr, seam_samples=seam_positions)
        if seam_positions
        else {"seam_pop": False, "seam_jump_max": 0.0}
    )

    return {
        "output_path": str(output_path),
        "samplerate": int(sr),
        "channels": channels,
        "frames": n_total,
        "preserved_subtype": preserved_subtype,
        "duration_sec": round(n_total / float(sr), 3) if sr > 0 else 0.0,
        "replaced_count": len(trace),
        "whole_track_gain_applied": False,
        "edited_region_lossless_claimed": False,
        "seam_check": {
            "seam_pop_detected": bool(seam_art.get("seam_pop")),
            "seam_jump_max": float(seam_art.get("seam_jump_max") or 0.0),
            "checked_seams": len(seam_positions),
        },
        "trace": trace,
    }


def verify_outside_pcm_equal(
    reference_path: Path | str,
    edited_path: Path | str,
    modified_spans: list[tuple[int, int]],
) -> dict[str, Any]:
    """Verify samplerate, frames, channels, PCM subtype, and point-by-point sample equality outside `modified_spans`."""
    ref_p = Path(reference_path)
    ed_p = Path(edited_path)
    ref_info = sf.info(str(ref_p))
    ed_info = sf.info(str(ed_p))

    sr_match = int(ref_info.samplerate) == int(ed_info.samplerate)
    frames_match = int(ref_info.frames) == int(ed_info.frames)
    channels_match = int(ref_info.channels) == int(ed_info.channels)
    subtype_match = str(ref_info.subtype) == str(ed_info.subtype)

    outside_equal = False
    mismatch_count = 0
    if sr_match and frames_match and channels_match:
        dtype = "int32" if str(ref_info.subtype).startswith("PCM_") else "float64"
        ref_wav, _ = sf.read(str(ref_p), dtype=dtype, always_2d=True)
        ed_wav, _ = sf.read(str(ed_p), dtype=dtype, always_2d=True)
        n = ref_wav.shape[0]
        keep_mask = np.ones(n, dtype=bool)
        for s0, s1 in modified_spans:
            lo = max(0, min(n, int(s0)))
            hi = max(lo, min(n, int(s1)))
            keep_mask[lo:hi] = False
        diff = ref_wav[keep_mask] != ed_wav[keep_mask]
        mismatch_count = int(np.count_nonzero(diff))
        outside_equal = mismatch_count == 0

    return {
        "ok": bool(sr_match and frames_match and channels_match and outside_equal),
        "samplerate_match": sr_match,
        "frames_match": frames_match,
        "channels_match": channels_match,
        "subtype_match": subtype_match,
        "reference_subtype": str(ref_info.subtype),
        "edited_subtype": str(ed_info.subtype),
        "outside_samples_exact_equal": outside_equal,
        "outside_mismatch_count": mismatch_count,
        "edited_region_lossless_claimed": False,
    }
