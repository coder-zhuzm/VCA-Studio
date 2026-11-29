"""Phrase-level SoulX-Singer SVS + RVC v2 (48k) incremental renderer & SHA1 cache stitcher (Section 4.5).

Enforces Red Line #9:
  Every phrase computes a deterministic SHA1 from `(notes, model_id, params, transpose)`.
  Unmodified (`dirty == False`) phrases with an existing cache file are reused instantly;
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
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from worker.pipelines.rvc_core.infer import run_rvc_infer_pipeline
from worker.vram_guard import VRAMGuard, select_device

ProgressCallback = Callable[[str, float, str, str], None]

TARGET_SR = 48000
BREATH_CONTEXT_SEC = 0.30


def compute_phrase_cache_key(
    phrase: dict[str, Any],
    *,
    model_id: str,
    transpose_vocal_semitones: int,
    params: dict[str, Any],
    guide_ver: str | None = None,
) -> str:
    """Compute deterministic SHA1 key for a phrase's rendered audio cache."""
    ver = guide_ver or ("v4_soulx_legato" if _has_soulx_backend() else "v2_char_rb")
    canonical = {
        "guide_ver": ver,
        "phrase_id": phrase.get("id"),
        "notes": phrase.get("notes") or [],
        "model_id": model_id,
        "transpose_vocal_semitones": int(transpose_vocal_semitones),
        "params": {
            "index_rate": round(float(params.get("index_rate", 0.70)), 4),
            "protect": round(float(params.get("protect", 0.33)), 4),
            "rms_mix_rate": round(float(params.get("rms_mix_rate", 0.80)), 4),
        },
    }
    blob = json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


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
    sf.write(str(output_path), canvas, sr, subtype="PCM_16")
    return output_path


def run_svs_render_pipeline(
    payload: dict[str, Any],
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Incrementally render dirty/uncached phrases via SoulX-Singer + RVC 48k, then stitch."""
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
    model_id = str(payload.get("model_id") or "default")
    rvc_ckpt = str(payload.get("rvc_checkpoint_path") or "").strip()
    rvc_index = str(payload.get("rvc_index_path") or "").strip()
    transpose_vocal = int(score.get("transpose_vocal_semitones") or 0)
    models_cache_dir = str(payload.get("models_cache_dir") or "")
    device = str(payload.get("device") or "auto")
    rvc_params = {
        "index_rate": float(payload.get("index_rate", 0.70)),
        "protect": float(payload.get("protect", 0.33)),
        "rms_mix_rate": float(payload.get("rms_mix_rate", 0.80)),
    }

    cache_hits = 0
    rendered_count = 0
    backends_used: set[str] = set()
    clips_for_stitch: list[tuple[float, float, Path]] = []

    guide_ver = "v4_soulx_legato" if _has_soulx_backend(models_cache_dir) else "v2_char_rb"
    # Stage 1: Check SHA1 cache & respect phrase_ids selection; only render target phrases
    to_render: list[tuple[int, dict[str, Any], Path]] = []
    for idx, phrase in enumerate(phrases):
        pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
        sha = compute_phrase_cache_key(
            phrase,
            model_id=model_id,
            transpose_vocal_semitones=transpose_vocal,
            params=rvc_params,
            guide_ver=guide_ver,
        )
        cache_wav = cache_dir / f"{pid}_{sha}.wav"
        is_dirty = bool(phrase.get("dirty", False))
        selected = (target_ids is None) or (pid in target_ids)

        if not selected:
            if cache_wav.is_file():
                cache_hits += 1
                phrase["rendered_wav"] = str(cache_wav)
                phrase["dirty"] = False
                clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
            else:
                existing_wav = str(phrase.get("rendered_wav") or "").strip()
                if existing_wav and Path(existing_wav).is_file():
                    clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), Path(existing_wav)))
            continue

        if cache_wav.is_file() and not is_dirty:
            cache_hits += 1
            phrase["rendered_wav"] = str(cache_wav)
            phrase["dirty"] = False
            clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
            continue

        to_render.append((idx, phrase, cache_wav))

    pending_items: list[tuple[int, dict[str, Any], Path, np.ndarray]] = []
    phrase_octave_shifts: dict[int, int] = {}
    if to_render:
        if progress_cb:
            progress_cb("svs_guide", 5.0, f"准备合成 {len(to_render)} 句中文导唱...", "info")

        soulx_results: dict[int, tuple[np.ndarray, int]] | None = None
        if _has_soulx_backend(models_cache_dir):
            try:
                from worker.pipelines.soulx_bridge import run_soulx_batch_subprocess

                soulx_results = run_soulx_batch_subprocess(
                    [(idx, phrase) for idx, phrase, _ in to_render],
                    models_cache_dir=models_cache_dir,
                    device=device,
                    transpose_semitones=transpose_vocal,
                    target_sr=TARGET_SR,
                    progress_cb=progress_cb,
                    return_shifts=True,
                )
            except Exception:
                soulx_results = None

        missing_items = [
            (idx, phrase, cache_wav)
            for idx, phrase, cache_wav in to_render
            if not (soulx_results and idx in soulx_results)
        ]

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

            for k_item, (idx, phrase, cache_wav) in enumerate(to_render):
                guide_wav: np.ndarray | None = None
                backend = ""
                if soulx_results and idx in soulx_results:
                    guide_wav, oct_shift = soulx_results[idx]
                    phrase_octave_shifts[idx] = oct_shift
                    backend = "soulx_singer"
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

                backends_used.add(backend)
                pending_items.append((idx, phrase, cache_wav, guide_wav))
                if progress_cb and backend != "soulx_singer":
                    pct = 6.0 + 17.0 * ((k_item + 1) / len(to_render))
                    progress_cb(
                        "svs_guide",
                        pct,
                        f"生成导唱音轨 {phrase.get('id') or idx + 1} ({k_item + 1}/{len(to_render)})...",
                        "info",
                    )

    if not clips_for_stitch and not pending_items:
        raise ValueError("未找到需要渲染的目标乐句。")

    # Stage 2: Batch-run RVC v2 (48k) across all pending phrases loading each model ONCE (Red Line #1)
    if pending_items:
        has_rvc = bool(rvc_ckpt and Path(rvc_ckpt).is_file())
        if not has_rvc:
            for idx, phrase, cache_wav, guide_wav in pending_items:
                out_g = guide_wav
                oct_shift = phrase_octave_shifts.get(idx, 0)
                if oct_shift != 0:
                    from worker.pipelines.auto_mix import pitch_shift_audio

                    st_arr = np.stack([out_g, out_g], axis=0)
                    out_g = pitch_shift_audio(st_arr, TARGET_SR, -float(oct_shift))[0][: len(guide_wav)]
                sf.write(str(cache_wav), out_g, TARGET_SR, subtype="PCM_16")
                phrase["rendered_wav"] = str(cache_wav)
                phrase["dirty"] = False
                rendered_count += 1
                clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
        else:
            from worker.pipelines.rvc_core.f0_rmvpe import extract_f0_rmvpe_batch
            from worker.pipelines.rvc_core.faiss_index import retrieve_batch_with_faiss_index
            from worker.pipelines.rvc_core.features import FEATURE_DIM, extract_768_features_batch
            from worker.pipelines.rvc_core.infer import (
                _apply_protect_blend,
                _synthesize_with_rvc_v2_net,
                match_rms_envelope,
            )

            guide_audios = [it[3] for it in pending_items]
            if progress_cb:
                progress_cb("svs_rvc_f0", 25.0, f"批量 RMVPE 提取 {len(guide_audios)} 句音高（单次加载 GPU）...", "info")
            f0_list, _ = extract_f0_rmvpe_batch(
                guide_audios, TARGET_SR, models_cache_dir=models_cache_dir, device=device, filter_radius=3
            )
            # Restore exact target octave when SoulX sang in comfortable octave-shifted register
            for (idx, _, _, _), f0 in zip(pending_items, f0_list):
                oct_shift = phrase_octave_shifts.get(idx, 0)
                if oct_shift != 0:
                    voiced = f0 > 0
                    if np.any(voiced):
                        f0[voiced] = np.clip(f0[voiced] * (2.0 ** (-float(oct_shift) / 12.0)), 40.0, 1100.0)

            if progress_cb:
                progress_cb("svs_rvc_feat", 45.0, f"批量 ContentVec 提取 {len(guide_audios)} 句 768 维特征（单次加载 GPU）...", "info")
            orig_feats_list, _ = extract_768_features_batch(
                guide_audios, TARGET_SR, models_cache_dir=models_cache_dir, device=device
            )

            blended_feats_list = orig_feats_list
            if rvc_index and Path(rvc_index).is_file():
                if progress_cb:
                    progress_cb("svs_rvc_faiss", 60.0, f"单次加载 FAISS 索引并批量检索 {len(guide_audios)} 句...", "info")
                blended_feats_list, _ = retrieve_batch_with_faiss_index(
                    orig_feats_list,
                    rvc_index,
                    index_rate=rvc_params["index_rate"],
                    k=8,
                    expected_dim=FEATURE_DIM,
                    log_fn=(lambda m: progress_cb("svs_rvc_faiss", 62.0, m, "info")) if progress_cb else None,
                )

            if progress_cb:
                progress_cb("svs_rvc_synth", 72.0, f"单次加载 RVC v2 声码器批量合成 {len(guide_audios)} 句...", "info")
            import torch

            dev = select_device(device)
            use_fp16 = str(dev).startswith("cuda")
            ckpt = torch.load(rvc_ckpt, map_location="cpu", weights_only=False)
            for i_item, ((_, phrase, cache_wav, guide_wav), f0, orig_f50, blend_f50) in enumerate(
                zip(pending_items, f0_list, orig_feats_list, blended_feats_list)
            ):
                orig_f100 = np.repeat(orig_f50, 2, axis=0)
                blend_f100 = np.repeat(blend_f50, 2, axis=0)
                n_align = max(4, min(len(blend_f100), len(f0)))
                if len(blend_f100) < n_align:
                    blend_f100 = np.pad(blend_f100, ((0, n_align - len(blend_f100)), (0, 0)), mode="edge")
                    orig_f100 = np.pad(orig_f100, ((0, n_align - len(orig_f100)), (0, 0)), mode="edge")
                if len(f0) < n_align:
                    f0 = np.pad(f0, (0, n_align - len(f0)), mode="edge")
                feats_100 = _apply_protect_blend(orig_f100, blend_f100, f0, protect=rvc_params["protect"])
                f0_100 = f0[: len(feats_100)]

                if isinstance(ckpt, dict) and ("weight" in ckpt or "model" in ckpt):
                    synth, model_sr, _ = _synthesize_with_rvc_v2_net(
                        ckpt, feats_100, f0_100, device=dev, use_fp16=use_fp16
                    )
                    if model_sr != TARGET_SR:
                        gcd = int(np.gcd(model_sr, TARGET_SR))
                        synth = signal.resample_poly(synth, TARGET_SR // gcd, model_sr // gcd).astype(np.float32)
                else:
                    synth = guide_wav

                if len(synth) > len(guide_wav):
                    synth = synth[: len(guide_wav)]
                elif len(synth) < len(guide_wav):
                    synth = np.pad(synth, (0, len(guide_wav) - len(synth)))
                synth = match_rms_envelope(guide_wav, synth, TARGET_SR, rms_mix_rate=rvc_params["rms_mix_rate"])
                peak = float(np.max(np.abs(synth)) + 1e-9)
                if peak > 0.98:
                    synth = (synth / peak * 0.98).astype(np.float32)
                sf.write(str(cache_wav), synth, TARGET_SR, subtype="PCM_16")
                phrase["rendered_wav"] = str(cache_wav)
                phrase["dirty"] = False
                rendered_count += 1
                clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
                if progress_cb:
                    pct = 72.0 + 18.0 * ((i_item + 1) / len(pending_items))
                    progress_cb("svs_render_phrase", pct, f"合成乐句 {phrase.get('id')} ({i_item + 1}/{len(pending_items)})...", "info")

    if progress_cb:
        progress_cb("svs_stitch", 92.0, f"交叉淡化拼接 {len(clips_for_stitch)} 句（命中缓存 {cache_hits} 句）...", "info")
    stitched = stitch_phrases_on_timeline(clips_for_stitch, output_vocal_path, sr=TARGET_SR)

    if progress_cb:
        progress_cb("svs_done", 100.0, f"句级渲染完成：重渲染 {rendered_count} 句，缓存命中 {cache_hits} 句", "info")

    return {
        "output_vocal_path": str(stitched),
        "score": score,
        "rendered_phrases": rendered_count,
        "cache_hits": cache_hits,
        "svs_backends": sorted(backends_used),
    }
