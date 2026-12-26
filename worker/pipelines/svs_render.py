"""Phrase-level SoulX-Singer SVS + RVC v2 (48k) incremental renderer & SHA1 cache stitcher (Section 4.5).

Enforces Red Line #9:
  Every phrase computes a deterministic SHA1 from `(notes, model_id, params, transpose)`.
  Unmodified phrases are reused only if their cached audio and inference provenance validate;
  only dirty/uncached phrases are synthesized and stitched onto the absolute timeline
  with smooth raised-cosine crossfades.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from vca_candidate import evaluate_guide_audio
from vca_trace import (
    build_audio_checkpoint,
    build_not_applicable_checkpoint,
    is_diagnostics_trace_enabled,
    save_local_trace_slice,
)
from worker.pipelines.rvc_core.infer import run_rvc_infer_pipeline
from worker.pipelines.rvc_core.timeline import ALGORITHM_VERSION, TimelineError, align_conditioning, finish_synthesis
from worker.vram_guard import VRAMGuard, select_device

ProgressCallback = Callable[[str, float, str, str], None]

TARGET_SR = 48000
BREATH_CONTEXT_SEC = 0.30


def _allow_test_fallback() -> bool:
    return os.environ.get("VCA_ALLOW_TEST_FALLBACK", "").strip().lower() in {"1", "true", "yes"}


def _normalize_lyric_cmp(text: str) -> str:
    import re

    return re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]《》<>—…·~～\-]+", "", text or "")


PHRASE_ACTIONS: tuple[str, ...] = (
    "auto",
    "keep_direct",
    "clean_local",
    "rvc_retry",
    "resing_midi",
    "resing_f0",
)

_DIRECT_ACTIONS = {"keep_direct", "clean_local", "rvc_retry"}


def _is_phrase_modified(phrase: dict[str, Any]) -> bool:
    """Return True if phrase lyrics or pitch were edited (needs SoulX-Singer), else False (can slice lead_dry)."""
    if bool(phrase.get("lyric_modified")) or bool(phrase.get("pitch_modified")):
        return True
    orig = _normalize_lyric_cmp(str(phrase.get("orig_lyrics") or ""))
    new = _normalize_lyric_cmp(str(phrase.get("new_lyrics") or ""))
    if orig and new and orig != new:
        return True
    return False


def resolve_phrase_action(
    phrase: dict[str, Any],
    *,
    payload_actions: dict[str, str] | None = None,
    force_resing: bool = False,
    has_reference: bool = True,
) -> str:
    """Resolve explicit phrase processing mode separately from cache-invalidation `dirty`.

    Priority:
      1. Explicit per-request `payload_actions[phrase_id]`
      2. Explicit user decision `phrase["user_action"]` (always overrides auto suggestion)
      3. Explicit phrase field `phrase["action"]` or `phrase["processing_mode"]`
      4. Auto suggestion `phrase["suggested_action"]` (only when not overridden)
      5. Request-level `force_resing=True` -> `resing_midi`
      6. Legacy `"auto"` default: modified lyrics/pitch or missing reference -> `resing_midi`, else `keep_direct`
    """
    pid = str(phrase.get("id") or "")
    raw_action = (
        (payload_actions.get(pid) if isinstance(payload_actions, dict) else None)
        or phrase.get("user_action")
        or phrase.get("action")
        or phrase.get("processing_mode")
        or phrase.get("suggested_action")
        or ("resing_midi" if force_resing else "auto")
    )
    action = str(raw_action or "auto").strip().lower()
    if action not in PHRASE_ACTIONS:
        raise ValueError(f"不支持的乐句处理模式 '{action}'，允许值: {', '.join(PHRASE_ACTIONS)}")
    if action == "auto":
        if (not has_reference) or _is_phrase_modified(phrase):
            return "resing_midi"
        return "keep_direct"
    return action


def compute_net_transpose_plan(
    *,
    is_direct_path: bool,
    transpose_vocal: float,
    octave_shift: float = 0.0,
) -> dict[str, Any]:
    """Enforce single-transposition accounting across 0, +/-k, and cross-octave shifts.

    - Direct path (`lead_dry` slice): guide gets 0, RVC applies `transpose_vocal`.
    - SVS path (SoulX/guide): guide synthesizes at `transpose_vocal + octave_shift`,
      and RVC applies `-octave_shift` ONLY so net shift equals `transpose_vocal` exactly once.
    """
    t_req = float(transpose_vocal or 0.0)
    oct_s = 0.0 if is_direct_path else float(octave_shift or 0.0)
    if is_direct_path:
        guide_shift = 0.0
        rvc_shift = t_req
        stage = "rvc_f0" if abs(t_req) > 1e-6 else "none"
    else:
        guide_shift = t_req + oct_s
        rvc_shift = -oct_s
        stage = "guide" if abs(t_req) > 1e-6 or abs(oct_s) > 1e-6 else "none"
    net_shift = guide_shift + rvc_shift
    return {
        "transpose_semitones_requested": t_req,
        "octave_shift_applied": oct_s,
        "guide_shift_semitones": guide_shift,
        "rvc_shift_semitones": rvc_shift,
        "net_shift_semitones": net_shift,
        "transpose_stage": stage,
        "double_transpose_detected": abs(net_shift - t_req) > 1e-5,
    }


def _file_content_digest(path_str: str | Path | None) -> str:
    """Return a fast SHA-256 hex prefix of file contents so same-name replacements bust cache."""
    if not path_str:
        return ""
    try:
        p = Path(str(path_str)).expanduser().resolve()
        if not p.is_file():
            return ""
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while True:
                chunk = fh.read(262144)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()[:16]
    except Exception:
        return ""


# A local, worker-owned index. The key binds the request (including checkpoint/index
# contents); the digest binds the actual output. No path is accepted from JSON.
# Content-addressed audio lets a reader safely keep a verified clip while another
# render of this key publishes a different result (e.g. a test-mode bypass).
_REAL_RVC_BACKENDS = {
    "rvc_v2_nsf_hifigan_cpu_fp32", "rvc_v2_nsf_hifigan_mps_fp32",
    "rvc_v2_nsf_hifigan_cuda_fp16", "rvc_v2_nsf_hifigan_cuda_fp32",
}


def _wav_digest(path: Path) -> str:
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(256 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _phrase_artifact(base: Path, origin: dict[str, Any]) -> Path:
    # Bind producer fields as well as audio bytes to the published filename. An
    # interrupted or edited index cannot merely relabel a bypass as real RVC.
    identity = json.dumps(origin, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base.with_suffix(f".{hashlib.sha256(identity).hexdigest()}.wav")


def _publish_phrase_cache(
    base: Path, data: np.ndarray, *, key: str, checkpoint: str, guide: str,
    rvc: str, f0: str = "", features: str = "", device: str = "", precision: str = "",
) -> Path:
    with tempfile.TemporaryDirectory(dir=base.parent) as staging:
        wav = Path(staging) / "audio.wav"
        sf.write(str(wav), data, TARGET_SR, subtype="PCM_16")
        digest = _wav_digest(wav)
        origin = {
            "schema": 1, "key": key, "checkpoint": checkpoint, "wav_sha256": digest,
            "guide": guide, "rvc": rvc, "f0": f0, "features": features,
            "device": device, "precision": precision,
        }
        artifact = _phrase_artifact(base, origin)
        meta = Path(staging) / "origin.json"
        meta.write_text(json.dumps(origin), encoding="utf-8")
        os.replace(wav, artifact)
        os.replace(meta, base.with_suffix(".origin.json"))  # publish last
    return artifact


def _read_phrase_cache(
    base: Path, *, key: str, checkpoint: str, has_rvc: bool, require_rvc: bool, expected_guide: str,
) -> tuple[Path, dict[str, Any]] | None:
    try:
        meta = json.loads(base.with_suffix(".origin.json").read_text(encoding="utf-8"))
        if (not isinstance(meta, dict) or meta.get("schema") != 1
                or meta.get("key") != key or meta.get("checkpoint") != checkpoint):
            return None
        digest = meta["wav_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            return None
        if not all(isinstance(meta[k], str) for k in ("guide", "rvc", "f0", "features", "device", "precision")):
            return None
        if not meta["guide"] or (expected_guide and meta["guide"] != expected_guide):
            return None
        rvc = meta["rvc"]
        if rvc in _REAL_RVC_BACKENDS:
            if not has_rvc or not checkpoint or not meta["f0"] or not meta["features"]:
                return None
            if not _allow_test_fallback() and (
                meta["f0"] not in {"rmvpe_cpu", "rmvpe_cuda"}
                or meta["features"] not in {"contentvec_cpu", "contentvec_cuda"}
            ):
                return None
        elif rvc == "test_fallback_bypass":
            if require_rvc or not _allow_test_fallback() or not has_rvc:
                return None
        elif rvc != "bypass_no_rvc" or require_rvc or has_rvc:
            return None
        artifact = _phrase_artifact(base, meta)
        if _wav_digest(artifact) != digest:
            return None
        return artifact, meta
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _f0_values_digest(f0_values: Any) -> str:
    if f0_values is None:
        return ""
    try:
        arr = np.asarray(f0_values, dtype=np.float32).ravel()
        if arr.size == 0:
            return ""
        rounded = np.round(arr, 2)
        return hashlib.sha256(rounded.tobytes()).hexdigest()[:16]
    except Exception:
        return ""


def _slice_reference_vocal(ref_audio: np.ndarray, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    """Slice `[start_sec, end_sec]` from original dry vocal with smooth 15ms raised-cosine edge fades."""
    dur = max(0.10, float(end_sec) - float(start_sec))
    target_n = max(1, int(round(dur * sr)))
    s_idx = max(0, int(round(float(start_sec) * sr)))
    e_idx = min(len(ref_audio), s_idx + target_n)
    seg = np.zeros(target_n, dtype=np.float32)
    if e_idx > s_idx:
        copy_n = min(target_n, e_idx - s_idx)
        seg[:copy_n] = ref_audio[s_idx : s_idx + copy_n]
    fade = min(int(round(0.015 * sr)), target_n // 6)
    if fade > 1:
        t = np.linspace(0.0, np.pi, fade, dtype=np.float32)
        ramp = 0.5 * (1.0 - np.cos(t))
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
    return seg


def _apply_local_edge_cleanup(seg: np.ndarray, sr: int) -> np.ndarray:
    """Gentle non-destructive attenuation of very low-level residual noise/reverb at silent margins."""
    if len(seg) < int(sr * 0.06):
        return seg
    win = max(1, int(sr * 0.02))
    rms = np.sqrt(np.convolve(seg * seg, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-5:
        return seg
    # Attenuate only very quiet non-voiced floor (< 3% of phrase peak) by ~14 dB, preserving breaths/tails
    quiet_mask = rms < max(0.0025, peak_rms * 0.03)
    gain = np.where(quiet_mask, 0.20, 1.0).astype(np.float32)
    smooth_w = max(1, int(sr * 0.025))
    gain = np.convolve(gain, np.ones(smooth_w, dtype=np.float32) / smooth_w, mode="same").astype(np.float32)
    return (seg * gain).astype(np.float32)


def compute_phrase_cache_key(
    phrase: dict[str, Any],
    *,
    model_id: str,
    transpose_vocal_semitones: int,
    params: dict[str, Any],
    guide_ver: str | None = None,
    source_mode: str = "svs",
    phrase_action: str | None = None,
    reference_vocal_path: str = "",
    reference_vocal_digest: str | None = None,
    rvc_checkpoint_path: str = "",
    rvc_checkpoint_digest: str | None = None,
    rvc_index_path: str = "",
    rvc_index_digest: str | None = None,
    prompt_sample_path: str = "",
    prompt_sample_digest: str | None = None,
    model_version: str = "",
    f0_values: Any = None,
    f0_digest: str | None = None,
) -> str:
    """Compute deterministic SHA1 key isolating source content, interval, mode, weights, prompt, preset, notes, transpose, and F0."""
    ver = guide_ver or ("v4_soulx_legato" if _has_soulx_backend() else "v2_char_rb")
    ref_dig = reference_vocal_digest if reference_vocal_digest is not None else _file_content_digest(reference_vocal_path)
    ckpt_dig = rvc_checkpoint_digest if rvc_checkpoint_digest is not None else _file_content_digest(rvc_checkpoint_path)
    idx_dig = rvc_index_digest if rvc_index_digest is not None else _file_content_digest(rvc_index_path)
    prompt_dig = prompt_sample_digest if prompt_sample_digest is not None else _file_content_digest(prompt_sample_path)
    f0_dig = f0_digest if f0_digest is not None else _f0_values_digest(f0_values)

    canonical = {
        "guide_ver": ver,
        "rvc_timeline_version": ALGORITHM_VERSION,
        "source_mode": source_mode,
        "phrase_action": phrase_action or source_mode,
        "phrase_id": phrase.get("id"),
        "start": round(float(phrase.get("start") or 0.0), 4),
        "end": round(float(phrase.get("end") or 0.0), 4),
        "orig_lyrics": str(phrase.get("orig_lyrics") or ""),
        "new_lyrics": str(phrase.get("new_lyrics") or ""),
        "lyrics_source": str(phrase.get("lyrics_source") or ""),
        "lyrics_language": str(phrase.get("lyrics_language") or ""),
        "lyrics_confirmed": phrase.get("lyrics_confirmed"),
        "lyrics_revision": int(phrase.get("lyrics_revision") or 0),
        "notes": phrase.get("notes") or [],
        "model_id": model_id,
        "model_version": model_version,
        "rvc_checkpoint_digest": ckpt_dig,
        "rvc_index_digest": idx_dig,
        "reference_vocal_digest": ref_dig,
        "prompt_sample_digest": prompt_dig,
        "f0_digest": f0_dig,
        "transpose_vocal_semitones": int(transpose_vocal_semitones),
        "params": {
            "index_rate": round(float(params.get("index_rate", 0.70)), 4),
            "protect": round(float(params.get("protect", 0.33)), 4),
            "rms_mix_rate": round(float(params.get("rms_mix_rate", 0.80)), 4),
        },
    }
    if isinstance(phrase.get("_bounded_edit"), dict):
        eb = phrase["_bounded_edit"]
        canonical["bounded_edit"] = {
            "edit_start_sec": round(float(eb.get("edit_start_sec") or 0.0), 4),
            "edit_end_sec": round(float(eb.get("edit_end_sec") or 0.0), 4),
        }
    blob = json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def _build_phrase_ssml(lyric_chars: list[str]) -> str:
    from html import escape

    ssml_body = '<break time="140ms"/>'.join(escape(ch) for ch in lyric_chars)
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="zh-CN">'
        f"{ssml_body}"
        "</speak>"
    )


def _extract_lyric_chars(notes: list[dict[str, Any]]) -> list[str]:
    lyric_chars = [str(n.get("char") or "") for n in notes if n.get("type") != "rest" and n.get("type") != "slur"]
    return [c for c in lyric_chars if c and c != "-"]


def _trim_char_wav(wav: np.ndarray, sr: int) -> np.ndarray:
    """Trim leading/trailing silence conservatively to preserve consonant onsets (c/sh/zh/j/q/x)."""
    if len(wav) == 0:
        return wav
    win = max(1, int(sr * 0.010))
    rms = np.sqrt(np.convolve(wav * wav, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-5:
        return wav
    active = np.flatnonzero(rms > max(0.002, peak_rms * 0.015))
    if len(active) == 0:
        return wav
    s = max(0, int(active[0]) - int(sr * 0.020))
    e = min(len(wav), int(active[-1]) + int(sr * 0.015))
    return wav[s:e].copy() if e > s else wav


def _estimate_char_midi(wav: np.ndarray, sr: int, default_midi: float = 56.0) -> float:
    """Estimate median voiced MIDI pitch of a synthesized Chinese syllable using pure NumPy autocorrelation."""
    if len(wav) < int(sr * 0.04):
        return default_midi
    try:
        # Decimate to ~12kHz for fast, accurate pitch estimation without numba/librosa
        step = max(1, sr // 12000)
        y = wav[::step].astype(np.float64)
        eff_sr = sr / step
        frame_len = max(128, int(round(0.032 * eff_sr)))
        hop = max(32, int(round(0.010 * eff_sr)))
        if len(y) < frame_len:
            return default_midi

        min_lag = max(4, int(eff_sr / 480.0))
        max_lag = min(frame_len // 2, int(eff_sr / 95.0))
        if max_lag <= min_lag + 2:
            return default_midi

        frame_rms = []
        frame_hz = []
        global_peak = float(np.sqrt(np.mean(y * y)) + 1e-9)
        for st in range(0, len(y) - frame_len + 1, hop):
            seg = y[st : st + frame_len]
            seg = seg - np.mean(seg)
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms < max(0.005, global_peak * 0.35):
                continue
            acf = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
            if acf[0] <= 1e-9:
                continue
            acf_norm = acf[min_lag : max_lag + 1] / acf[0]
            best_idx = int(np.argmax(acf_norm))
            if acf_norm[best_idx] >= 0.45:
                lag = min_lag + best_idx
                hz = eff_sr / lag
                frame_rms.append(rms)
                frame_hz.append(hz)

        if frame_hz:
            med_hz = float(np.median(frame_hz))
            midi = 69.0 + 12.0 * float(np.log2(med_hz / 440.0))
            return float(np.clip(midi, 45.0, 72.0))
    except Exception:
        pass
    return default_midi


def _fit_chunk_to_note(
    chunk: np.ndarray,
    sr: int,
    seg_len: int,
    src_midi: float,
    target_midi: float,
) -> np.ndarray:
    """Formant-preserving time-stretch + pitch-shift of a syllable chunk to target note."""
    from worker.pipelines.auto_mix import time_stretch_and_pitch_shift_audio

    if len(chunk) <= 16 or seg_len <= 16:
        return np.zeros(seg_len, dtype=np.float32)

    tempo_ratio = float(len(chunk)) / float(seg_len)
    shift_st = float(np.clip(target_midi - src_midi, -14.0, 14.0))
    st_arr = np.stack([chunk, chunk], axis=0).astype(np.float32)
    proc = time_stretch_and_pitch_shift_audio(st_arr, sr, tempo_ratio, shift_st)[0]

    if len(proc) > seg_len:
        proc = proc[:seg_len]
    elif len(proc) < seg_len:
        proc = np.pad(proc, (0, seg_len - len(proc)))

    # Keep short attack (8ms) to preserve consonant onset clarity; longer release (18ms)
    fade_in = min(seg_len // 5, int(sr * 0.008))
    fade_out = min(seg_len // 4, int(sr * 0.018))
    if fade_in > 1:
        proc[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 1:
        proc[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    peak_c = float(np.max(np.abs(proc)) + 1e-8)
    return (proc / peak_c * 0.42).astype(np.float32)


def _align_tts_wav_to_notes(
    tts_wav: Path,
    notes: list[dict[str, Any]],
    lyric_chars: list[str],
    p_start: float,
    dur: float,
    *,
    sr: int = TARGET_SR,
    transpose_semitones: int = 0,
) -> np.ndarray | None:
    """Align a synthesized Mandarin TTS WAV file to target note timings and MIDI pitches."""
    try:
        if not tts_wav.is_file():
            return None
        wav, tts_sr = sf.read(str(tts_wav), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if tts_sr != sr:
            gcd = int(np.gcd(tts_sr, sr))
            wav = signal.resample_poly(wav, sr // gcd, tts_sr // gcd).astype(np.float32)

        # Split synthesized audio into syllable chunks by silence valleys
        win = max(1, int(sr * 0.015))
        rms = np.sqrt(np.convolve(wav * wav, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
        voiced = rms > max(0.006, float(np.max(rms)) * 0.025)
        spans: list[tuple[int, int]] = []
        i = 0
        min_gap = int(sr * 0.05)
        while i < len(voiced):
            if not voiced[i]:
                i += 1
                continue
            s = max(0, i - int(sr * 0.020))
            while i < len(voiced):
                if voiced[i]:
                    i += 1
                else:
                    # Bridge tiny intra-syllable dips < 50ms
                    j = i
                    while j < len(voiced) and not voiced[j] and (j - i) < min_gap:
                        j += 1
                    if j < len(voiced) and voiced[j]:
                        i = j
                    else:
                        break
            e = min(len(wav), i + int(sr * 0.015))
            if e - s > int(sr * 0.04):
                spans.append((s, e))

        if not spans:
            return None

        # Ensure span count matches lyric character count
        if len(spans) < len(lyric_chars):
            s0, s1 = spans[0][0], spans[-1][1]
            step = max(1, (s1 - s0) // len(lyric_chars))
            spans = [(s0 + k * step, min(s1, s0 + (k + 1) * step)) for k in range(len(lyric_chars))]

        n_samples = int(round(dur * sr))
        out = np.zeros(n_samples, dtype=np.float32)
        syllable_idx = 0
        last_chunk: np.ndarray | None = None
        last_src_midi = 56.0

        for note in notes:
            if note.get("type") == "rest":
                continue
            ns = max(0.0, float(note["start"]) - p_start)
            ne = min(dur, float(note["end"]) - p_start)
            if ne <= ns:
                continue
            i0 = int(round(ns * sr))
            i1 = min(n_samples, int(round(ne * sr)))
            seg_len = i1 - i0
            if seg_len <= 64:
                continue

            if note.get("type") == "slur" and last_chunk is not None:
                tail_start = min(len(last_chunk) - 32, max(0, int(len(last_chunk) * 0.35)))
                chunk = last_chunk[tail_start:].copy()
                src_midi = last_src_midi
            else:
                sp_s, sp_e = spans[min(syllable_idx, len(spans) - 1)]
                chunk = wav[sp_s:sp_e].copy()
                src_midi = _estimate_char_midi(chunk, sr)
                last_chunk = chunk
                last_src_midi = src_midi
                syllable_idx += 1

            target_midi = float(note.get("midi") or 60) + float(transpose_semitones)
            out[i0:i1] += _fit_chunk_to_note(chunk, sr, seg_len, src_midi, target_midi)

        return out.astype(np.float32)
    except Exception:
        return None


def _batch_synthesize_mandarin_char_wavs(
    chars: list[str] | set[str],
    out_dir: Path,
) -> dict[str, Path]:
    """Synthesize each unique Mandarin character cleanly to its own WAV in ONE PowerShell process."""
    if sys.platform != "win32":
        return {}
    unique_chars = sorted({ch for ch in chars if ch and ch != "-"})
    if not unique_chars:
        return {}

    manifest: list[dict[str, str]] = []
    for ch in unique_chars:
        key = hashlib.sha1(ch.encode("utf-8")).hexdigest()[:12]
        wav_file = out_dir / f"char_{key}.wav"
        manifest.append({"char": ch, "wav": str(wav_file)})

    manifest_file = out_dir / "char_manifest.json"
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female, "
        "[System.Speech.Synthesis.VoiceAge]::Adult, 0, "
        '[System.Globalization.CultureInfo]::GetCultureInfo("zh-CN")); '
        "$s.Rate = 0; "
        f'$items = Get-Content -Raw -Encoding UTF8 "{manifest_file}" | ConvertFrom-Json; '
        "foreach ($it in $items) { "
        "$s.SetOutputToWaveFile($it.wav); "
        "$s.Speak([string]$it.char); "
        "$s.SetOutputToNull(); "
        "}; "
        "$s.Dispose()"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            timeout=max(30, 15 + len(manifest) // 2),
        )
        if proc.returncode != 0:
            return {}
        return {
            it["char"]: Path(it["wav"])
            for it in manifest
            if Path(it["wav"]).is_file()
        }
    except Exception:
        return {}


def _align_char_wavs_to_notes(
    char_wavs: dict[str, Path],
    notes: list[dict[str, Any]],
    p_start: float,
    dur: float,
    *,
    sr: int = TARGET_SR,
    transpose_semitones: int = 0,
    char_cache: dict[str, tuple[np.ndarray, float]] | None = None,
) -> np.ndarray | None:
    """Align per-character TTS WAVs directly to target notes without silence-splitting ambiguity."""
    if not char_wavs:
        return None
    cache = char_cache if char_cache is not None else {}

    def _load_char(ch: str) -> tuple[np.ndarray, float] | None:
        if ch in cache:
            return cache[ch]
        wav_path = char_wavs.get(ch)
        if wav_path is None or not wav_path.is_file():
            return None
        wav, tts_sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if tts_sr != sr:
            gcd = int(np.gcd(tts_sr, sr))
            wav = signal.resample_poly(wav, sr // gcd, tts_sr // gcd).astype(np.float32)
        trimmed = _trim_char_wav(wav, sr)
        src_midi = _estimate_char_midi(trimmed, sr)
        cache[ch] = (trimmed, src_midi)
        return cache[ch]

    try:
        n_samples = int(round(dur * sr))
        out = np.zeros(n_samples, dtype=np.float32)
        last_chunk: np.ndarray | None = None
        last_src_midi = 56.0
        used_any = False

        for note in notes:
            if note.get("type") == "rest":
                continue
            ns = max(0.0, float(note["start"]) - p_start)
            ne = min(dur, float(note["end"]) - p_start)
            if ne <= ns:
                continue
            i0 = int(round(ns * sr))
            i1 = min(n_samples, int(round(ne * sr)))
            seg_len = i1 - i0
            if seg_len <= 64:
                continue

            if note.get("type") == "slur" and last_chunk is not None:
                tail_start = min(len(last_chunk) - 32, max(0, int(len(last_chunk) * 0.35)))
                chunk = last_chunk[tail_start:].copy()
                src_midi = last_src_midi
            else:
                ch = str(note.get("char") or "").strip()
                loaded = _load_char(ch)
                if loaded is None:
                    continue
                chunk, src_midi = loaded
                last_chunk = chunk
                last_src_midi = src_midi

            target_midi = float(note.get("midi") or 60) + float(transpose_semitones)
            out[i0:i1] += _fit_chunk_to_note(chunk, sr, seg_len, src_midi, target_midi)
            used_any = True

        return out.astype(np.float32) if used_any else None
    except Exception:
        return None


def _batch_synthesize_mandarin_tts_wavs(
    items: list[tuple[int, list[str]]],
    out_dir: Path,
) -> dict[int, Path]:
    """Synthesize multiple phrases' Windows TTS WAVs in ONE PowerShell process."""
    if sys.platform != "win32" or not items:
        return {}
    manifest: list[dict[str, str | int]] = []
    for idx, lyric_chars in items:
        if not lyric_chars:
            continue
        ssml_file = out_dir / f"speech_{idx}.ssml"
        wav_file = out_dir / f"tts_{idx}.wav"
        ssml_file.write_text(_build_phrase_ssml(lyric_chars), encoding="utf-8")
        manifest.append({"idx": idx, "ssml": str(ssml_file), "wav": str(wav_file)})

    if not manifest:
        return {}

    manifest_file = out_dir / "tts_manifest.json"
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female, "
        "[System.Speech.Synthesis.VoiceAge]::Adult, 0, "
        '[System.Globalization.CultureInfo]::GetCultureInfo("zh-CN")); '
        "$s.Rate = 0; "
        f'$items = Get-Content -Raw -Encoding UTF8 "{manifest_file}" | ConvertFrom-Json; '
        "foreach ($it in $items) { "
        "$s.SetOutputToWaveFile($it.wav); "
        "$s.SpeakSsml([System.IO.File]::ReadAllText($it.ssml, [System.Text.Encoding]::UTF8)); "
        "$s.SetOutputToNull(); "
        "}; "
        "$s.Dispose()"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            timeout=max(30, 10 + 3 * len(manifest)),
        )
        if proc.returncode != 0:
            return {}
        return {
            int(it["idx"]): Path(str(it["wav"]))
            for it in manifest
            if Path(str(it["wav"])).is_file()
        }
    except Exception:
        return {}


def _synthesize_mandarin_tts_guide(
    notes: list[dict[str, Any]],
    p_start: float,
    dur: float,
    *,
    sr: int = TARGET_SR,
    transpose_semitones: int = 0,
) -> np.ndarray | None:
    """Offline Mandarin singing guide via Windows SpeechSynthesizer + pitch/time alignment."""
    if sys.platform != "win32":
        return None
    lyric_chars = _extract_lyric_chars(notes)
    if not lyric_chars:
        return None

    try:
        with tempfile.TemporaryDirectory(prefix="vca_tts_") as td:
            td_path = Path(td)
            wav_map = _batch_synthesize_mandarin_tts_wavs([(0, lyric_chars)], td_path)
            tts_wav = wav_map.get(0)
            if tts_wav is None:
                return None
            return _align_tts_wav_to_notes(
                tts_wav,
                notes,
                lyric_chars,
                p_start,
                dur,
                sr=sr,
                transpose_semitones=transpose_semitones,
            )
    except Exception:
        return None


def _has_soulx_backend(models_cache_dir: str = "") -> bool:
    import importlib.util

    from worker.pipelines.soulx_bridge import resolve_soulx_paths

    if resolve_soulx_paths(models_cache_dir) is not None:
        return True
    if importlib.util.find_spec("soulx_singer") is not None:
        return True
    return False


def _synthesize_phrase_guide_vocal(
    phrase: dict[str, Any],
    *,
    sr: int = TARGET_SR,
    transpose_semitones: int = 0,
    models_cache_dir: str = "",
    device: str = "auto",
) -> tuple[np.ndarray, str]:
    """Synthesize phrase guide vocal using SoulX-Singer (Score MIDI mode) if available,
    else harmonic formant-shaped vocal guide synthesizer for local CPU/dev preview.
    """
    notes = phrase.get("notes") or []
    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or (p_start + 1.0))
    dur = max(0.1, p_end - p_start)

    # Attempt real SoulX-Singer Score-conditioned MIDI synthesis when installed
    # Path A: Python package `soulx_singer`
    try:
        import soulx_singer  # type: ignore

        dev = select_device(device)
        with VRAMGuard("soulx_singer_svs") as guard:
            engine = soulx_singer.ScoreSynthesizer(
                cache_dir=models_cache_dir or None,
                device=dev,
            )
            guard.track(engine)
            wav = engine.synthesize_phrase(
                notes=notes,
                transpose=transpose_semitones,
                sample_rate=sr,
                context_sec=BREATH_CONTEXT_SEC,
            )
            arr = np.asarray(wav, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=-1)
            return arr, "soulx_singer"
    except Exception:
        pass

    # Path B: Local/Colab Soul-AILab/SoulX-Singer checkout via isolated subprocess bridge
    try:
        from worker.pipelines.soulx_bridge import run_soulx_batch_subprocess

        res = run_soulx_batch_subprocess(
            [(0, phrase)],
            models_cache_dir=models_cache_dir,
            device=device,
            transpose_semitones=transpose_semitones,
            target_sr=sr,
        )
        if res and 0 in res:
            return res[0], "soulx_singer"
    except Exception:
        pass

    # Path C: Offline Windows Mandarin TTS + Pitch-Aligned Singing Guide (gives clear Chinese lyrics!)
    tts_guide = _synthesize_mandarin_tts_guide(
        notes, p_start, dur, sr=sr, transpose_semitones=transpose_semitones
    )
    if tts_guide is not None:
        return tts_guide, "mandarin_tts_pitch_guide"

    # Path D: Deterministic formant-filtered harmonic guide synthesizer (cross-platform fallback)
    n_samples = int(round(dur * sr))
    out = np.zeros(n_samples, dtype=np.float32)
    phase = 0.0
    for note in notes:
        if note.get("type") == "rest":
            continue
        ns = max(0.0, float(note["start"]) - p_start)
        ne = min(dur, float(note["end"]) - p_start)
        if ne <= ns:
            continue
        i0 = int(round(ns * sr))
        i1 = min(n_samples, int(round(ne * sr)))
        seg_len = i1 - i0
        if seg_len <= 1:
            continue

        hz = _midi_to_hz(float(note.get("midi") or 60) + float(transpose_semitones))
        t = np.arange(seg_len, dtype=np.float32) / sr
        # Gentle singing vibrato (5.5 Hz, ±15 cents)
        vibrato = 1.0 + 0.008 * np.sin(2.0 * np.pi * 5.5 * t)
        inst_phase = phase + 2.0 * np.pi * np.cumsum(hz * vibrato) / sr
        phase = float(inst_phase[-1] % (2.0 * np.pi))

        # Vocal-like harmonic series (fundamental + 2nd + 3rd + 4th)
        sig = (
            0.55 * np.sin(inst_phase)
            + 0.25 * np.sin(2.0 * inst_phase)
            + 0.12 * np.sin(3.0 * inst_phase)
            + 0.06 * np.sin(4.0 * inst_phase)
        ).astype(np.float32)

        # Smooth ADSR envelope to prevent boundary clicks
        env = np.ones(seg_len, dtype=np.float32)
        att = min(seg_len // 4, int(sr * 0.025))
        rel = min(seg_len // 4, int(sr * 0.030))
        if att > 1:
            env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
        if rel > 1:
            env[-rel:] = np.linspace(1.0, 0.0, rel, dtype=np.float32)
        out[i0:i1] += 0.35 * sig * env

    return out, "harmonic_guide_fallback"


def stitch_phrases_on_timeline(
    phrase_clips: list[tuple[float, float, Path]],
    output_path: Path,
    *,
    sr: int = TARGET_SR,
    crossfade_ms: float = 15.0,
) -> Path:
    """Place phrase WAVs onto the absolute timeline with smooth raised-cosine edge fades."""
    if not phrase_clips:
        raise ValueError("没有可拼接的乐句音频。")

    total_sec = max(end for _, end, _ in phrase_clips) + 0.25
    total_samples = int(round(total_sec * sr))
    canvas = np.zeros(total_samples, dtype=np.float32)
    fade_samples = max(8, int(round(sr * (crossfade_ms / 1000.0))))

    for p_start, _, clip_path in sorted(phrase_clips, key=lambda x: x[0]):
        wav, clip_sr = sf.read(str(clip_path), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if clip_sr != sr:
            gcd = int(np.gcd(clip_sr, sr))
            wav = signal.resample_poly(wav, sr // gcd, clip_sr // gcd).astype(np.float32)
        if len(wav) == 0:
            continue

        # Apply smooth raised-cosine fade-in & fade-out at clip boundaries
        f = min(fade_samples, len(wav) // 3)
        if f > 1:
            win = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
            wav[:f] *= win
            wav[-f:] *= win[::-1]

        start_idx = max(0, int(round(p_start * sr)))
        end_idx = start_idx + len(wav)
        if end_idx > len(canvas):
            canvas = np.pad(canvas, (0, end_idx - len(canvas)))
        canvas[start_idx:end_idx] += wav

    peak = float(np.max(np.abs(canvas)) + 1e-9)
    if peak > 0.98:
        canvas = (canvas / peak * 0.98).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp.wav")
    try:
        sf.write(str(tmp_path), canvas, sr, subtype="PCM_16")
        os.replace(str(tmp_path), str(output_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return output_path


def _extract_phrase_f0_slice(score: dict[str, Any], start_sec: float, end_sec: float) -> list[float] | None:
    f0_ref = score.get("f0_reference")
    if not isinstance(f0_ref, dict):
        return None
    hz = f0_ref.get("hz")
    if not isinstance(hz, list) or not hz:
        return None
    hop = float(f0_ref.get("hop_sec") or 0.01)
    if hop <= 0:
        return None
    i0 = max(0, int(round(start_sec / hop)))
    i1 = min(len(hz), max(i0 + 1, int(round(end_sec / hop))))
    return [float(x) for x in hz[i0:i1]]


def _synthesize_phrase_f0_guide_vocal(
    phrase: dict[str, Any],
    f0_reference: dict[str, Any],
    *,
    sr: int = TARGET_SR,
    transpose_semitones: int = 0,
) -> tuple[np.ndarray, str]:
    """Deterministic F0-driven harmonic guide synthesizer for offline unit tests (respects unvoiced=0)."""
    from worker.pipelines.soulx_bridge import resample_f0_to_timeline

    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or (p_start + 1.0))
    dur = max(0.1, p_end - p_start)
    src_hop = float(f0_reference.get("hop_sec") or 0.01)
    src_offset = float(f0_reference.get("start_offset_sec") or 0.0)
    hop_sec = 0.02
    f0_20ms = resample_f0_to_timeline(
        f0_reference.get("hz") or [],
        src_hop_sec=src_hop,
        phrase_start_sec=p_start,
        phrase_end_sec=p_end,
        target_hop_sec=hop_sec,
        src_start_offset_sec=src_offset,
        semitone_shift=float(transpose_semitones),
    )
    n_samples = int(round(dur * sr))
    out = np.zeros(n_samples, dtype=np.float32)
    if f0_20ms.size == 0 or not np.any(f0_20ms > 0.0):
        return out, "f0_harmonic_guide_fallback"

    frame_samples = max(1, int(round(hop_sec * sr)))
    phase = 0.0
    for fi, hz in enumerate(f0_20ms.tolist()):
        s0 = fi * frame_samples
        s1 = min(n_samples, s0 + frame_samples)
        if s1 <= s0:
            break
        if hz <= 0.0:
            continue
        seg_n = s1 - s0
        inst_phase = phase + 2.0 * np.pi * hz * np.arange(1, seg_n + 1, dtype=np.float64) / sr
        phase = float(inst_phase[-1] % (2.0 * np.pi))
        sig = (
            0.55 * np.sin(inst_phase)
            + 0.25 * np.sin(2.0 * inst_phase)
            + 0.12 * np.sin(3.0 * inst_phase)
        ).astype(np.float32)
        out[s0:s1] = 0.35 * sig
    return out, "f0_harmonic_guide_fallback"


def _has_valid_phrase_f0(score: dict[str, Any], start_sec: float, end_sec: float) -> bool:
    f0_slice = _extract_phrase_f0_slice(score, start_sec, end_sec)
    if not f0_slice:
        return False
    arr = np.asarray(f0_slice, dtype=np.float64)
    return bool(np.any(np.isfinite(arr) & (arr > 40.0)))


def _slice_phrase_for_bounded_edit(
    phrase: dict[str, Any],
    bounded_edit: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a scoped phrase copy strictly clipped to `[edit_start_sec, edit_end_sec]` for bounded rendering."""
    p_start = float(phrase.get("start") or 0.0)
    p_end = float(phrase.get("end") or p_start)
    try:
        eb_start = float(bounded_edit["edit_start_sec"])
        eb_end = float(bounded_edit["edit_end_sec"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"bounded_edit 缺少有效的 edit_start_sec / edit_end_sec: {bounded_edit}") from exc
    if not (np.isfinite(eb_start) and np.isfinite(eb_end)) or eb_end <= eb_start + 1e-4:
        raise ValueError(f"bounded_edit 区间无效: [{eb_start}, {eb_end}]")
    if eb_start < p_start - 1e-3 or eb_end > p_end + 1e-3:
        raise ValueError(
            f"bounded_edit 区间 [{eb_start:.4f}s, {eb_end:.4f}s] 超出乐句范围 [{p_start:.4f}s, {p_end:.4f}s]"
        )
    eb_start = max(p_start, eb_start)
    eb_end = min(p_end, eb_end)

    sub = copy.deepcopy(phrase)
    sub["start"] = eb_start
    sub["end"] = eb_end

    raw_notes = phrase.get("notes") or []
    sel_notes: list[dict[str, Any]] = []
    for n in raw_notes:
        ns = float(n.get("start") if n.get("start") is not None else p_start)
        ne = float(n.get("end") if n.get("end") is not None else ns)
        mid = 0.5 * (ns + ne)
        if eb_start - 1e-4 <= mid <= eb_end + 1e-4:
            nc = copy.deepcopy(n)
            nc["start"] = round(max(eb_start, ns), 4)
            nc["end"] = round(min(eb_end, ne), 4)
            if nc["end"] > nc["start"] + 1e-5:
                sel_notes.append(nc)

    sub["notes"] = sel_notes
    lyric_chars = "".join(
        str(n.get("char") or "").strip()
        for n in sel_notes
        if n.get("type") not in ("rest", "slur") and str(n.get("char") or "").strip() not in ("", "-")
    )
    if lyric_chars:
        sub["new_lyrics"] = lyric_chars
        sub["orig_lyrics"] = lyric_chars

    norm_eb = {
        **bounded_edit,
        "edit_start_sec": round(eb_start, 4),
        "edit_end_sec": round(eb_end, 4),
        "phrase_start_sec": round(p_start, 4),
        "phrase_end_sec": round(p_end, 4),
    }
    sub["_bounded_edit"] = norm_eb
    return sub, norm_eb


def run_svs_render_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Incrementally render dirty/uncached phrases via SoulX-Singer (score/melody) + RVC 48k, then stitch."""
    score = copy.deepcopy(payload.get("score") or {})
    phrases = score.get("phrases") or []
    if not phrases:
        raise ValueError("乐谱中没有任何乐句（phrases），无法执行改词渲染。")

    cache_dir = Path(str(payload.get("cache_dir") or (Path(payload.get("work_dir", ".")) / "phrase_caches"))).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_vocal_path = Path(
        str(payload.get("output_vocal_path") or (Path(payload.get("work_dir", ".")) / "rendered_lead_vocal.wav"))
    ).expanduser().resolve()

    target_ids = set(payload["phrase_ids"]) if payload.get("phrase_ids") else None
    payload_actions = payload.get("phrase_actions") if isinstance(payload.get("phrase_actions"), dict) else None
    force_resing = bool(payload.get("force_resing", False))
    candidate_only = bool(payload.get("candidate_only", False))
    fallback_to_keep_direct = bool(payload.get("fallback_to_keep_direct_on_error", False))

    # P0-02: Parse optional bounded_edit sub-phrase interval (strictly scoped to ONE target phrase)
    raw_bounded_edit = payload.get("bounded_edit")
    bounded_edit_cfg: dict[str, Any] | None = None
    if isinstance(raw_bounded_edit, dict) and (
        raw_bounded_edit.get("edit_start_sec") is not None or raw_bounded_edit.get("edit_end_sec") is not None
    ):
        if target_ids is None or len(target_ids) != 1:
            raise ValueError("bounded_edit 仅支持单句渲染，请指定唯一的 phrase_ids。")
        bounded_edit_cfg = dict(raw_bounded_edit)

    model_id = str(payload.get("model_id") or "default")
    model_version = str(payload.get("model_version") or "")
    rvc_ckpt = str(payload.get("rvc_checkpoint_path") or "").strip()
    rvc_index = str(payload.get("rvc_index_path") or "").strip()
    require_rvc = bool(payload.get("require_rvc", False))
    require_real_svs = bool(payload.get("require_real_svs", False))
    allow_svs_fallback = _allow_test_fallback() and not require_real_svs
    has_rvc = bool(rvc_ckpt and Path(rvc_ckpt).is_file() and Path(rvc_ckpt).stat().st_size > 0)
    if require_rvc and not has_rvc:
        raise FileNotFoundError(
            f"已要求强制经过 RVC 音色转换，但 RVC 权重文件不存在或为空: {rvc_ckpt or '<未指定>'}"
        )
    transpose_vocal = int(score.get("transpose_vocal_semitones") or 0)
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = str(payload.get("device") or "auto")
    rvc_params = {
        "index_rate": float(payload.get("index_rate", 0.70)),
        "protect": float(payload.get("protect", 0.33)),
        "rms_mix_rate": float(payload.get("rms_mix_rate", 0.80)),
    }

    rvc_backends_used: set[str] = set()
    f0_backends_used: set[str] = set()
    feature_backends_used: set[str] = set()
    cached_devices: set[str] = set()
    cached_precisions: set[str] = set()
    cache_hits = 0
    rendered_count = 0
    backends_used: set[str] = set()
    clips_for_stitch: list[tuple[float, float, Path]] = []
    candidate_manifest: dict[str, dict[str, Any]] = {}
    skipped_reasons: dict[str, str] = {}
    phrase_checks: dict[str, dict[str, Any]] = {}
    diagnostics_trace = is_diagnostics_trace_enabled(payload.get("diagnostics_trace"))
    trace_dir = Path(str(payload.get("trace_dir") or (cache_dir / "_trace"))).expanduser().resolve()
    phrase_traces: dict[str, dict[str, Any]] = {}

    def _ensure_phrase_trace(phrase_obj: dict[str, Any], action_name: str) -> dict[str, Any]:
        pid_key = str(phrase_obj.get("id") or "")
        tr = phrase_traces.get(pid_key)
        if tr is None:
            l_text = str(phrase_obj.get("new_lyrics") or phrase_obj.get("orig_lyrics") or "")
            tr = {
                "phrase_id": pid_key,
                "action": action_name,
                "start": float(phrase_obj.get("start") or 0.0),
                "end": float(phrase_obj.get("end") or 0.0),
                "lyrics": {
                    "source": str(phrase_obj.get("lyrics_source") or ""),
                    "text": l_text,
                },
                "checkpoints": {},
            }
            phrase_traces[pid_key] = tr
        return tr

    reference_vocal_raw = str(payload.get("reference_vocal_path") or "").strip()
    ref_audio: np.ndarray | None = None
    if reference_vocal_raw and Path(reference_vocal_raw).is_file():
        r_wav, r_sr = sf.read(reference_vocal_raw, dtype="float32")
        if r_wav.ndim > 1:
            r_wav = np.mean(r_wav, axis=1)
        if r_sr != TARGET_SR:
            gcd = int(np.gcd(r_sr, TARGET_SR))
            r_wav = signal.resample_poly(r_wav, TARGET_SR // gcd, r_sr // gcd).astype(np.float32)
        ref_audio = r_wav.astype(np.float32)

    # Precompute content digests once so same-name replacements invalidate caches cleanly
    ref_digest = _file_content_digest(reference_vocal_raw)
    ckpt_digest = _file_content_digest(rvc_ckpt)
    idx_digest = _file_content_digest(rvc_index)
    prompt_sample_path = str(payload.get("prompt_sample_path") or "").strip()
    if not prompt_sample_path:
        try:
            from worker.pipelines.soulx_bridge import resolve_soulx_paths

            s_paths = resolve_soulx_paths(models_cache_dir)
            if s_paths and s_paths.get("prompt_wav_path"):
                prompt_sample_path = str(s_paths["prompt_wav_path"])
        except Exception:
            prompt_sample_path = ""
    prompt_digest = _file_content_digest(prompt_sample_path)

    guide_ver = "v4_soulx_legato" if _has_soulx_backend(models_cache_dir) else "v2_char_rb"

    # Stage 1: Resolve explicit phrase action, compute content-bound cache key, respect target_ids
    to_render: list[tuple[int, dict[str, Any], Path, str, str, dict[str, Any]]] = []
    for idx, phrase in enumerate(phrases):
        pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
        selected = (target_ids is None) or (pid in target_ids)
        render_phrase = phrase
        phrase_bounded_eb: dict[str, Any] | None = None
        if selected and bounded_edit_cfg is not None:
            render_phrase, phrase_bounded_eb = _slice_phrase_for_bounded_edit(phrase, bounded_edit_cfg)

        action = resolve_phrase_action(
            render_phrase,
            payload_actions=payload_actions,
            force_resing=force_resing and selected,
            has_reference=(ref_audio is not None),
        )
        p_start = float(render_phrase.get("start") or 0.0)
        p_end = float(render_phrase.get("end") or (p_start + 1.0))

        if selected and action == "resing_f0" and not _has_valid_phrase_f0(score, p_start, p_end):
            reason = f"乐句 {pid} 缺少有效 F0 音高曲线（区间 {p_start:.2f}s–{p_end:.2f}s），无法执行 resing_f0 (melody) 推理"
            if fallback_to_keep_direct and ref_audio is not None:
                skipped_reasons[pid] = reason
                action = "keep_direct"
            else:
                raise ValueError(reason)

        phrase_override_params = (
            render_phrase.get("rvc_params_override")
            if isinstance(render_phrase.get("rvc_params_override"), dict)
            else {}
        )
        eff_params = {
            "index_rate": float(phrase_override_params.get("index_rate", rvc_params["index_rate"])),
            "protect": float(phrase_override_params.get("protect", rvc_params["protect"])),
            "rms_mix_rate": float(phrase_override_params.get("rms_mix_rate", rvc_params["rms_mix_rate"])),
        }

        phrase_ref_override = str(render_phrase.get("reference_vocal_override") or "").strip()
        has_phrase_override = bool(phrase_ref_override and Path(phrase_ref_override).is_file())
        eff_ref_digest = _file_content_digest(phrase_ref_override) if has_phrase_override else ref_digest
        phrase_source_tag = str(render_phrase.get("source_tag") or ("lead_raw" if has_phrase_override else "lead_dry"))

        use_orig_hybrid = ((ref_audio is not None) or has_phrase_override) and (action in _DIRECT_ACTIONS)
        source_mode = f"orig_{phrase_source_tag}" if use_orig_hybrid else action
        f0_slice = _extract_phrase_f0_slice(score, p_start, p_end) if action == "resing_f0" else None

        sha = compute_phrase_cache_key(
            render_phrase,
            model_id=model_id,
            model_version=model_version,
            transpose_vocal_semitones=transpose_vocal,
            params=eff_params,
            guide_ver=guide_ver,
            source_mode=source_mode,
            phrase_action=action,
            reference_vocal_digest=eff_ref_digest,
            rvc_checkpoint_digest=ckpt_digest,
            rvc_index_digest=idx_digest,
            prompt_sample_digest=prompt_digest,
            f0_values=f0_slice,
        )
        cache_wav = cache_dir / f"{pid}_{sha}.wav"
        is_dirty = bool(render_phrase.get("dirty", False))

        cached = None if selected and is_dirty else _read_phrase_cache(
            cache_wav, key=sha, checkpoint=ckpt_digest, has_rvc=has_rvc, require_rvc=require_rvc,
            expected_guide=(
                ("soulx_singer_melody" if action == "resing_f0" else "soulx_singer")
                if not use_orig_hybrid and not allow_svs_fallback else ""
            ),
        )
        if cached is not None:
            cache_wav, origin = cached
            cache_hits += 1
            # A targeted audition reports its candidates, not unrelated clips
            # that would only contribute to a full timeline export.
            if selected or (not candidate_only and bounded_edit_cfg is None):
                backends_used.add(origin["guide"])
                rvc_backends_used.add(origin["rvc"])
                if origin["f0"]:
                    f0_backends_used.add(origin["f0"])
                if origin["features"]:
                    feature_backends_used.add(origin["features"])
                if origin["device"]:
                    cached_devices.add(origin["device"])
                if origin["precision"]:
                    cached_precisions.add(origin["precision"])
            if not candidate_only and phrase_bounded_eb is None:
                phrase["rendered_wav"] = str(cache_wav)
                phrase["dirty"] = False
            clips_for_stitch.append((p_start, p_end, cache_wav))
            if not selected:
                continue
            cand_entry: dict[str, Any] = {
                "phrase_id": pid,
                "action": action,
                "cache_key": sha,
                "wav_path": str(cache_wav),
                "cache_hit": True,
                "backend": origin["guide"],
                "rvc_backend": origin["rvc"],
                "rvc_device": origin["device"],
                "rvc_precision": origin["precision"],
                "source_tag": phrase_source_tag,
                "start": p_start,
                "end": p_end,
            }
            if phrase_bounded_eb is not None:
                cand_entry["bounded_edit"] = True
                cand_entry["effective_boundary"] = phrase_bounded_eb
            candidate_manifest[pid] = cand_entry
            tr = _ensure_phrase_trace(render_phrase, action)
            tr["checkpoints"]["pre_rvc_guide"] = build_not_applicable_checkpoint(
                "pre_rvc_guide", reason="cache_hit", backend="cache_hit"
            )
            tr["checkpoints"]["candidate_b"] = build_audio_checkpoint(
                "candidate_b",
                wav_path=cache_wav,
                start_sec=p_start,
                end_sec=p_end,
                backend=origin["rvc"],
                elapsed_ms=0.0,
                is_phrase_clip=True,
            )
            continue
        if not selected:
            # Never use a stale score pointer to bypass a failed origin check. In
            # non-strict legacy projects preserve explicitly supplied external clips.
            if (require_rvc or require_real_svs) and not candidate_only and bounded_edit_cfg is None:
                raise ValueError(f"乐句 {pid} 的推理缓存缺失或来源未通过验证；请全量渲染后再导出。")
            existing = Path(phrase["rendered_wav"]) if phrase.get("rendered_wav") else None
            if (not require_rvc and existing and existing.is_file()
                    and not existing.resolve().is_relative_to(cache_dir)):
                clips_for_stitch.append((p_start, p_end, existing))
                rvc_backends_used.add("unverified_existing_wav")
            continue

        to_render.append((idx, render_phrase, cache_wav, action, sha, eff_params))

    pending_items: list[tuple[int, dict[str, Any], Path, np.ndarray, str, str, str, dict[str, Any]]] = []
    phrase_octave_shifts: dict[int, int] = {}
    orig_phrase_indices: set[int] = set()
    alt_ref_cache: dict[str, np.ndarray] = {}

    def _load_alt_ref(path_s: str) -> np.ndarray | None:
        if path_s in alt_ref_cache:
            return alt_ref_cache[path_s]
        p = Path(path_s)
        if not p.is_file():
            return None
        w, w_sr = sf.read(str(p), dtype="float32")
        if w.ndim > 1:
            w = np.mean(w, axis=1)
        if w_sr != TARGET_SR:
            gcd = int(np.gcd(w_sr, TARGET_SR))
            w = signal.resample_poly(w, TARGET_SR // gcd, w_sr // gcd).astype(np.float32)
        alt_ref_cache[path_s] = w.astype(np.float32)
        return alt_ref_cache[path_s]

    if to_render:
        orig_render_items = [
            item
            for item in to_render
            if (
                (ref_audio is not None or bool(str(item[1].get("reference_vocal_override") or "").strip()))
                and item[3] in _DIRECT_ACTIONS
            )
        ]
        svs_render_items = [item for item in to_render if item not in orig_render_items]

        # Hybrid preservation (B-06) + clean_local / rvc_retry direct paths (with Q06 per-phrase source override)
        if orig_render_items:
            if progress_cb:
                progress_cb(
                    "svs_guide",
                    4.0,
                    f"原唱混合保真：{len(orig_render_items)} 句使用原唱干声切片送入 RVC 48k...",
                    "info",
                )
            for idx, phrase, cache_wav, action, sha, eff_params in orig_render_items:
                p_start = float(phrase.get("start") or 0.0)
                p_end = float(phrase.get("end") or (p_start + 1.0))
                p_override = str(phrase.get("reference_vocal_override") or "").strip()
                src_tag = str(phrase.get("source_tag") or ("lead_raw" if p_override else "lead_dry"))
                active_ref = _load_alt_ref(p_override) if p_override else ref_audio
                if active_ref is None:
                    active_ref = ref_audio
                assert active_ref is not None
                align_meta = phrase.get("source_alignment") if isinstance(phrase.get("source_alignment"), dict) else {}
                lag_sec = float(align_meta.get("lag_ms") or 0.0) / 1000.0 if p_override else 0.0
                orig_seg = _slice_reference_vocal(active_ref, TARGET_SR, max(0.0, p_start + lag_sec), max(0.1, p_end + lag_sec))
                if p_override and align_meta.get("gain_scale"):
                    g = float(np.clip(float(align_meta["gain_scale"]), 0.25, 4.0))
                    orig_seg = np.clip(orig_seg * g, -0.98, 0.98).astype(np.float32)
                if action == "clean_local":
                    orig_seg = _apply_local_edge_cleanup(orig_seg, TARGET_SR)
                    backend_name = f"orig_{src_tag}_clean_local"
                elif action == "rvc_retry":
                    backend_name = f"orig_{src_tag}_rvc_retry"
                else:
                    backend_name = f"orig_{src_tag}_hybrid"
                orig_phrase_indices.add(idx)
                backends_used.add(backend_name)
                tr = _ensure_phrase_trace(phrase, action)
                tr["source_tag"] = src_tag
                tr["checkpoints"]["pre_rvc_guide"] = build_not_applicable_checkpoint(
                    "pre_rvc_guide", reason="direct_path_no_guide", backend=backend_name
                )
                pending_items.append((idx, phrase, cache_wav, orig_seg, action, sha, backend_name, eff_params))

        if svs_render_items:
            if progress_cb:
                progress_cb("svs_guide", 5.0, f"准备合成 {len(svs_render_items)} 句重唱导唱...", "info")

            control_modes = {
                idx: ("melody" if action == "resing_f0" else "score")
                for idx, _, _, action, _, _ in svs_render_items
            }
            f0_ref = score.get("f0_reference") if isinstance(score.get("f0_reference"), dict) else None

            soulx_results: dict[int, tuple[np.ndarray, int]] | None = None
            if _has_soulx_backend(models_cache_dir):
                from worker.pipelines.soulx_bridge import run_soulx_batch_subprocess

                try:
                    soulx_results = run_soulx_batch_subprocess(
                        [(idx, phrase) for idx, phrase, _, _, _, _ in svs_render_items],
                        models_cache_dir=models_cache_dir,
                        device=device,
                        transpose_semitones=transpose_vocal,
                        target_sr=TARGET_SR,
                        progress_cb=progress_cb,
                        return_shifts=True,
                        control_modes=control_modes,
                        f0_reference=f0_ref,
                    )
                except Exception as exc:
                    if not allow_svs_fallback:
                        if fallback_to_keep_direct and ref_audio is not None:
                            for idx, phrase, cache_wav, action, sha, eff_params in svs_render_items:
                                pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
                                skipped_reasons[pid] = f"SoulX-Singer 合成失败，保留 A 版: {exc}"
                            soulx_results = {}
                        else:
                            raise RuntimeError(f"SoulX-Singer 歌声合成失败: {exc}") from exc
                    else:
                        soulx_results = None
            elif not allow_svs_fallback:
                err_msg = "未检测到 SoulX-Singer 外置代码或权重，请先运行 scripts/setup_soulx_singer.ps1 完成部署。"
                if fallback_to_keep_direct and ref_audio is not None:
                    for idx, phrase, _, _, _, _ in svs_render_items:
                        pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
                        skipped_reasons[pid] = err_msg
                    soulx_results = {}
                else:
                    raise FileNotFoundError(err_msg)

            missing_items = [
                (idx, phrase, cache_wav)
                for idx, phrase, cache_wav, _, _, _ in svs_render_items
                if not (soulx_results and idx in soulx_results)
                and str(phrase.get("id") or f"phr_{idx + 1:03d}") not in skipped_reasons
            ]
            if missing_items and not allow_svs_fallback:
                if not (fallback_to_keep_direct and ref_audio is not None):
                    raise RuntimeError(f"SoulX-Singer 未能生成 {len(missing_items)} 句，请检查歌词、音素和音符。")
                for idx, phrase, _ in missing_items:
                    pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
                    skipped_reasons[pid] = "缺少可用的重唱结果，请检查歌词、音素和音符，已保留 A。"
                missing_items = []

            use_batch_win_tts = sys.platform == "win32" and bool(missing_items)
            with tempfile.TemporaryDirectory(prefix="vca_tts_batch_") as batch_td:
                char_wavs: dict[str, Path] = {}
                char_cache: dict[str, tuple[np.ndarray, float]] = {}
                if use_batch_win_tts:
                    all_chars = [
                        ch
                        for _, phrase, _ in missing_items
                        for ch in _extract_lyric_chars(phrase.get("notes") or [])
                    ]
                    char_wavs = _batch_synthesize_mandarin_char_wavs(all_chars, Path(batch_td))

                for k_item, (idx, phrase, cache_wav, action, sha, eff_params) in enumerate(svs_render_items):
                    pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
                    if pid in skipped_reasons:
                        continue
                    t_guide0 = time.perf_counter()
                    guide_wav: np.ndarray | None = None
                    backend = ""
                    if soulx_results and idx in soulx_results:
                        guide_wav, oct_shift = soulx_results[idx]
                        phrase_octave_shifts[idx] = oct_shift
                        backend = "soulx_singer_melody" if action == "resing_f0" else "soulx_singer"
                    elif action == "resing_f0" and f0_ref is not None:
                        guide_wav, backend = _synthesize_phrase_f0_guide_vocal(
                            phrase,
                            f0_ref,
                            sr=TARGET_SR,
                            transpose_semitones=transpose_vocal,
                        )
                    elif char_wavs:
                        notes = phrase.get("notes") or []
                        p_start = float(phrase.get("start") or 0.0)
                        p_end = float(phrase.get("end") or (p_start + 1.0))
                        dur = max(0.1, p_end - p_start)
                        guide_wav = _align_char_wavs_to_notes(
                            char_wavs,
                            notes,
                            p_start,
                            dur,
                            sr=TARGET_SR,
                            transpose_semitones=transpose_vocal,
                            char_cache=char_cache,
                        )
                        if guide_wav is not None:
                            backend = "mandarin_tts_pitch_guide"

                    if guide_wav is None:
                        guide_wav, backend = _synthesize_phrase_guide_vocal(
                            phrase,
                            sr=TARGET_SR,
                            transpose_semitones=transpose_vocal,
                            models_cache_dir=models_cache_dir,
                            device=device,
                        )

                    guide_elapsed_ms = round((time.perf_counter() - t_guide0) * 1000.0, 3)
                    p_start = float(phrase.get("start") or 0.0)
                    p_end = float(phrase.get("end") or (p_start + 1.0))
                    slice_p = ""
                    if diagnostics_trace:
                        slice_p = save_local_trace_slice(
                            guide_wav,
                            TARGET_SR,
                            trace_dir / f"{pid}_{sha}_pre_rvc_guide.wav",
                        )
                    tr = _ensure_phrase_trace(phrase, action)
                    tr["checkpoints"]["pre_rvc_guide"] = build_audio_checkpoint(
                        "pre_rvc_guide",
                        samples=guide_wav,
                        sample_rate=TARGET_SR,
                        start_sec=p_start,
                        end_sec=p_end,
                        backend=backend,
                        elapsed_ms=guide_elapsed_ms,
                        is_phrase_clip=True,
                        slice_path=slice_p,
                    )

                    # Q03: If the guide vocal already failed (silent/empty/corrupt/bad duration),
                    # skip downstream RMVPE/ContentVec/FAISS/RVC compute immediately!
                    if candidate_only or fallback_to_keep_direct:
                        g_check = evaluate_guide_audio(
                            guide_wav,
                            TARGET_SR,
                            expected_duration=max(0.1, p_end - p_start),
                            start=p_start,
                        )
                        if not g_check["ok"]:
                            skipped_reasons[pid] = str(g_check["message"])
                            phrase_checks[pid] = g_check
                            tr["candidate_check"] = g_check
                            continue

                    backends_used.add(backend)
                    pending_items.append((idx, phrase, cache_wav, guide_wav, action, sha, backend, eff_params))
                    if progress_cb and not backend.startswith("soulx_singer"):
                        pct = 6.0 + 17.0 * ((k_item + 1) / len(svs_render_items))
                        progress_cb(
                            "svs_guide",
                            pct,
                            f"生成导唱音轨 {phrase.get('id') or idx + 1} ({k_item + 1}/{len(svs_render_items)})...",
                            "info",
                        )

        pending_items.sort(key=lambda item: item[0])

    if not clips_for_stitch and not pending_items:
        if (candidate_only or fallback_to_keep_direct) and skipped_reasons:
            return {
                "output_vocal_path": "",
                "is_partial_preview": True,
                "candidate_only": candidate_only,
                "candidate_manifest": candidate_manifest,
                "skipped_reasons": skipped_reasons,
                "phrase_traces": phrase_traces,
                "phrase_checks": phrase_checks,
                "score": score,
                "rendered_phrases": 0,
                "cache_hits": cache_hits,
                "svs_backends": sorted(backends_used),
                "rvc_applied": False,
                "rvc_backends": [],
                "rvc_device": "",
                "rvc_precision": "",
                "peak_vram_gb": 0.0,
                "f0_backends": [],
                "feature_backends": [],
            }
        raise ValueError("未找到需要渲染的目标乐句。")

    # Stage 2: Batch-run RVC v2 (48k) across all pending phrases loading each model ONCE (Red Line #1)
    rvc_device = next(iter(cached_devices)) if len(cached_devices) == 1 else ""
    rvc_precision = next(iter(cached_precisions)) if len(cached_precisions) == 1 else ""
    peak_vram_gb = 0.0

    if pending_items:
        if not has_rvc:
            rvc_backends_used.add("bypass_no_rvc")
            for idx, phrase, cache_wav, guide_wav, action, sha, backend_name, _ in pending_items:
                t_b0 = time.perf_counter()
                out_g = guide_wav
                shift_semi = float(transpose_vocal) if idx in orig_phrase_indices else -float(phrase_octave_shifts.get(idx, 0))
                if abs(shift_semi) > 1e-4:
                    from worker.pipelines.auto_mix import pitch_shift_audio

                    st_arr = np.stack([out_g, out_g], axis=0)
                    out_g = pitch_shift_audio(st_arr, TARGET_SR, shift_semi)[0][: len(guide_wav)]
                cache_wav = _publish_phrase_cache(
                    cache_wav, out_g, key=sha, checkpoint=ckpt_digest, guide=backend_name, rvc="bypass_no_rvc",
                )
                b_elapsed_ms = round((time.perf_counter() - t_b0) * 1000.0, 3)
                pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
                p_bounded_eb = phrase.get("_bounded_edit") if isinstance(phrase.get("_bounded_edit"), dict) else None
                if not candidate_only and p_bounded_eb is None:
                    phrase["rendered_wav"] = str(cache_wav)
                    phrase["dirty"] = False
                b_cand_entry: dict[str, Any] = {
                    "phrase_id": pid,
                    "action": action,
                    "cache_key": sha,
                    "wav_path": str(cache_wav),
                    "backend": backend_name,
                    "rvc_backend": "bypass_no_rvc",
                    "source_tag": str(phrase.get("source_tag") or ("lead_raw" if phrase.get("reference_vocal_override") else "lead_dry")),
                    "start": float(phrase["start"]),
                    "end": float(phrase["end"]),
                }
                if p_bounded_eb is not None:
                    b_cand_entry["bounded_edit"] = True
                    b_cand_entry["effective_boundary"] = p_bounded_eb
                candidate_manifest[pid] = b_cand_entry
                tr = _ensure_phrase_trace(phrase, action)
                tr["checkpoints"]["candidate_b"] = build_audio_checkpoint(
                    "candidate_b",
                    wav_path=cache_wav,
                    start_sec=float(phrase["start"]),
                    end_sec=float(phrase["end"]),
                    backend="bypass_no_rvc",
                    elapsed_ms=b_elapsed_ms,
                    is_phrase_clip=True,
                )
                rendered_count += 1
                clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
        else:
            from worker.pipelines.rvc_core.f0_rmvpe import extract_f0_rmvpe_batch
            from worker.pipelines.rvc_core.faiss_index import retrieve_batch_with_faiss_index
            from worker.pipelines.rvc_core.features import FEATURE_DIM, extract_768_features_batch
            from worker.pipelines.rvc_core.infer import (
                _synthesize_with_rvc_v2_net,
                describe_rvc_backend,
                match_rms_envelope,
            )

            guide_audios = [it[3] for it in pending_items]
            if progress_cb:
                progress_cb("svs_rvc_f0", 25.0, f"批量 RMVPE 提取 {len(guide_audios)} 句音高（单次加载 GPU）...", "info")
            f0_list, f0_backend_name = extract_f0_rmvpe_batch(
                guide_audios, TARGET_SR, models_cache_dir=models_cache_dir, device=device, filter_radius=3
            )
            if f0_backend_name:
                f0_backends_used.add(str(f0_backend_name))
            # Apply per-phrase pitch adjustment via single-transposition plan:
            # - Original lead_dry slices need `transpose_vocal` semitones applied in RVC.
            # - SoulX slices already sang at target key (restore octave_shift if any).
            transpose_plans: dict[int, dict[str, Any]] = {}
            for (idx, *_), f0 in zip(pending_items, f0_list):
                plan = compute_net_transpose_plan(
                    is_direct_path=(idx in orig_phrase_indices),
                    transpose_vocal=float(transpose_vocal),
                    octave_shift=float(phrase_octave_shifts.get(idx, 0)),
                )
                transpose_plans[idx] = plan
                shift_semi = float(plan["rvc_shift_semitones"])
                if abs(shift_semi) > 1e-4:
                    voiced = f0 > 0
                    if np.any(voiced):
                        f0[voiced] = np.clip(f0[voiced] * (2.0 ** (shift_semi / 12.0)), 40.0, 1100.0)

            if progress_cb:
                progress_cb("svs_rvc_feat", 45.0, f"批量 ContentVec 提取 {len(guide_audios)} 句 768 维特征（单次加载 GPU）...", "info")
            feature_info_list: list[dict] = []
            orig_feats_list, feat_backend_name = extract_768_features_batch(
                guide_audios, TARGET_SR, models_cache_dir=models_cache_dir, device=device, timeline_meta=feature_info_list
            )
            if feat_backend_name:
                feature_backends_used.add(str(feat_backend_name))

            if len(f0_list) != len(guide_audios) or len(orig_feats_list) != len(guide_audios) or (
                    feature_info_list and len(feature_info_list) != len(guide_audios)):
                raise TimelineError("RVC batch lost one or more phrase conditioning streams")
            blended_feats_list = list(orig_feats_list)
            if rvc_index and Path(rvc_index).is_file():
                if progress_cb:
                    progress_cb("svs_rvc_faiss", 60.0, f"单次加载 FAISS 索引并批量检索 {len(guide_audios)} 句...", "info")
                # Group by index_rate so rvc_retry overrides honor custom index_rate
                rate_groups: dict[float, list[int]] = {}
                for i_item, item in enumerate(pending_items):
                    rate = round(float(item[7]["index_rate"]), 4)
                    rate_groups.setdefault(rate, []).append(i_item)
                for rate, idxs in rate_groups.items():
                    sub_feats = [orig_feats_list[i] for i in idxs]
                    sub_blended, _ = retrieve_batch_with_faiss_index(
                        sub_feats,
                        rvc_index,
                        index_rate=rate,
                        k=8,
                        expected_dim=FEATURE_DIM,
                        log_fn=(lambda m: progress_cb("svs_rvc_faiss", 62.0, m, "info")) if progress_cb else None,
                    )
                    if len(sub_blended) != len(idxs):
                        raise TimelineError("RVC FAISS batch returned an incomplete phrase group")
                    for i_orig, b_feat in zip(idxs, sub_blended):
                        blended_feats_list[i_orig] = b_feat

            if progress_cb:
                progress_cb("svs_rvc_synth", 72.0, f"单次加载 RVC v2 声码器批量合成 {len(guide_audios)} 句...", "info")
            import torch

            dev = select_device(device)
            use_fp16 = str(dev).startswith("cuda")
            rvc_meta = describe_rvc_backend(dev, use_fp16)
            rvc_device = rvc_meta["device"]
            rvc_precision = rvc_meta["precision"]
            ckpt = torch.load(rvc_ckpt, map_location="cpu", weights_only=False)
            for i_item, ((idx, phrase, cache_wav, guide_wav, action, sha, backend_name, eff_params), f0, orig_f50, blend_f50) in enumerate(
                zip(pending_items, f0_list, orig_feats_list, blended_feats_list)
            ):
                t_rvc0 = time.perf_counter()
                pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
                try:
                    feats_100, f0_100, timeline = align_conditioning(
                        orig_f50, blend_f50, f0, source_samples=len(guide_wav), source_sr=TARGET_SR,
                        protect=eff_params["protect"], feature_backend=feat_backend_name, f0_backend=f0_backend_name,
                        feature_info=feature_info_list[i_item] if feature_info_list else None,
                    )

                    p_start_f = float(phrase.get("start") or 0.0)
                    p_end_f = float(phrase.get("end") or (p_start_f + len(guide_wav) / float(TARGET_SR)))
                    aligned_span: dict[str, Any] = {}
                    if isinstance(ckpt, dict) and ("weight" in ckpt or "model" in ckpt):
                        synth, model_sr, phrase_peak_vram_gb = _synthesize_with_rvc_v2_net(
                            ckpt, feats_100, f0_100, device=dev, use_fp16=use_fp16
                        )
                        peak_vram_gb = max(peak_vram_gb, float(phrase_peak_vram_gb or 0.0))
                        rvc_b = rvc_meta["backend"]
                        synth = finish_synthesis(synth, int(model_sr), timeline)
                        start_sample = round(p_start_f * TARGET_SR)
                        end_sample = round(p_end_f * TARGET_SR)
                        span_n = end_sample - start_sample
                        # The guide producer and phrase boundary independently round time.
                        # Larger discrepancies are not an invitation to silence-pad a phrase.
                        if span_n <= 0 or abs(span_n - len(guide_wav)) > 1:
                            raise TimelineError(f"RVC phrase/guide duration mismatch: {span_n} vs {len(guide_wav)} samples")
                        aligned_span = {"sr": TARGET_SR, "start_sample": start_sample,
                                        "end_sample_exclusive": end_sample, "frames": span_n, "rvc_timeline": timeline}
                    elif _allow_test_fallback() and not require_rvc:
                        synth = guide_wav
                        rvc_b = "test_fallback_bypass"
                    else:
                        raise ValueError(f"无效的 RVC v2 权重文件，无法执行声码器合成: {rvc_ckpt}")

                    synth = match_rms_envelope(guide_wav, synth, TARGET_SR, rms_mix_rate=eff_params["rms_mix_rate"])
                    if aligned_span:
                        if len(synth) < span_n:  # one physical-end sample from independent rounding
                            synth = np.pad(synth, (0, 1), mode="edge")
                        synth = synth[:span_n]
                    peak = float(np.max(np.abs(synth)) + 1e-9)
                    if peak > 0.98:
                        synth = (synth / peak * 0.98).astype(np.float32)
                    cache_wav = _publish_phrase_cache(
                        cache_wav, synth, key=sha, checkpoint=ckpt_digest, guide=backend_name, rvc=rvc_b,
                        f0=f0_backend_name, features=feat_backend_name, device=rvc_device, precision=rvc_precision,
                    )
                    rvc_backends_used.add(rvc_b)
                    rvc_elapsed_ms = round((time.perf_counter() - t_rvc0) * 1000.0, 3)
                    p_bounded_eb = phrase.get("_bounded_edit") if isinstance(phrase.get("_bounded_edit"), dict) else None
                    if not candidate_only and p_bounded_eb is None:
                        phrase["rendered_wav"] = str(cache_wav)
                        phrase["dirty"] = False
                    pitch_timeline = {
                        **transpose_plans.get(idx, {}),
                        "sample_rate": TARGET_SR,
                        "hop_sec": 0.01,
                        "start_sec": p_start_f,
                        "end_sec": p_end_f,
                        **aligned_span,
                    }
                    r_cand_entry: dict[str, Any] = {
                        "phrase_id": pid,
                        "action": action,
                        "cache_key": sha,
                        "wav_path": str(cache_wav),
                        "backend": backend_name,
                        "rvc_backend": rvc_b,
                        "rvc_device": rvc_device,
                        "rvc_precision": rvc_precision,
                        "peak_vram_gb": round(peak_vram_gb, 3),
                        "source_tag": str(phrase.get("source_tag") or ("lead_raw" if phrase.get("reference_vocal_override") else "lead_dry")),
                        "start": p_start_f,
                        "end": p_end_f,
                        "pitch_timeline": pitch_timeline,
                    }
                    if p_bounded_eb is not None:
                        r_cand_entry["bounded_edit"] = True
                        r_cand_entry["effective_boundary"] = p_bounded_eb
                    candidate_manifest[pid] = r_cand_entry
                    tr = _ensure_phrase_trace(phrase, action)
                    tr["pitch_timeline"] = pitch_timeline
                    tr["checkpoints"]["candidate_b"] = build_audio_checkpoint(
                        "candidate_b",
                        wav_path=cache_wav,
                        start_sec=p_start_f,
                        end_sec=p_end_f,
                        backend=rvc_b,
                        elapsed_ms=rvc_elapsed_ms,
                        is_phrase_clip=True,
                    )
                    rendered_count += 1
                    clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
                except Exception as exc:
                    if not fallback_to_keep_direct:
                        raise
                    skipped_reasons[pid] = f"RVC 单句合成失败（已隔离并保留直出 A）: {exc}"
                if progress_cb:
                    pct = 72.0 + 18.0 * ((i_item + 1) / len(pending_items))
                    progress_cb("svs_render_phrase", pct, f"合成乐句 {phrase.get('id')} ({i_item + 1}/{len(pending_items)})...", "info")

    all_phrases_ready = len(phrases) > 0 and len(clips_for_stitch) == len(phrases)
    is_partial_preview = candidate_only or (bounded_edit_cfg is not None) or ((target_ids is not None) and (not all_phrases_ready))

    stitched_str = ""
    if not is_partial_preview:
        if progress_cb:
            progress_cb("svs_stitch", 92.0, f"交叉淡化拼接 {len(clips_for_stitch)} 句（命中缓存 {cache_hits} 句）...", "info")
        stitched = stitch_phrases_on_timeline(clips_for_stitch, output_vocal_path, sr=TARGET_SR)
        stitched_str = str(stitched)
    elif progress_cb:
        progress_cb("svs_stitch", 92.0, f"候选/单句试听完成：已更新 {rendered_count} 句缓存（完整直出 A 保持只读）...", "info")

    if progress_cb:
        progress_cb("svs_done", 100.0, f"句级渲染完成：重渲染 {rendered_count} 句，缓存命中 {cache_hits} 句", "info")

    return {
        "output_vocal_path": stitched_str,
        "is_partial_preview": is_partial_preview,
        "candidate_only": candidate_only,
        "candidate_manifest": candidate_manifest,
        "skipped_reasons": skipped_reasons,
        "phrase_traces": phrase_traces,
        "phrase_checks": phrase_checks,
        "score": score,
        "rendered_phrases": rendered_count,
        "cache_hits": cache_hits,
        "svs_backends": sorted(backends_used),
        "rvc_applied": bool(rvc_backends_used) and rvc_backends_used <= _REAL_RVC_BACKENDS,
        "rvc_backends": sorted(rvc_backends_used),
        "rvc_device": rvc_device,
        "rvc_precision": rvc_precision,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "f0_backends": sorted(f0_backends_used),
        "feature_backends": sorted(feature_backends_used),
    }
