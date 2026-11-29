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
) -> str:
    """Compute deterministic SHA1 key for a phrase's rendered audio cache."""
    canonical = {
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

    # Path B: Local/Colab Soul-AILab/SoulX-Singer checkout via `VCA_SOULX_REPO`
    soulx_repo_env = os.environ.get("VCA_SOULX_REPO", "").strip()
    soulx_repo = Path(soulx_repo_env).expanduser().resolve() if soulx_repo_env else None
    if soulx_repo and (soulx_repo / "cli" / "inference.py").is_file():
        with VRAMGuard("soulx_singer_cli"):
            try:
                with tempfile.TemporaryDirectory(prefix="vca_soulx_") as td:
                    td_path = Path(td)
                    meta_json = td_path / "phrase_score.json"
                    out_wav = td_path / "soulx_out.wav"
                    shifted_notes = []
                    for n in notes:
                        if n.get("type") == "rest":
                            continue
                        shifted_notes.append(
                            {
                                "start": round(max(0.0, float(n["start"]) - p_start), 4),
                                "end": round(max(0.0, float(n["end"]) - p_start), 4),
                                "midi": int(round(float(n.get("midi") or 60) + float(transpose_semitones))),
                                "char": str(n.get("char") or "-"),
                                "pinyin": str(n.get("pinyin") or "-"),
                            }
                        )
                    meta_json.write_text(
                        json.dumps({"notes": shifted_notes, "duration": dur}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    cmd = [
                        sys.executable,
                        str(soulx_repo / "cli" / "inference.py"),
                        "--mode",
                        "score",
                        "--score_json",
                        str(meta_json),
                        "--output",
                        str(out_wav),
                        "--device",
                        select_device(device),
                    ]
                    if models_cache_dir:
                        cmd.extend(["--model_dir", str(Path(models_cache_dir) / "soulx_singer")])
                    proc = subprocess.run(cmd, cwd=str(soulx_repo), capture_output=True, text=True, timeout=300)
                    if proc.returncode == 0 and out_wav.is_file():
                        arr, w_sr = sf.read(str(out_wav), dtype="float32")
                        if arr.ndim > 1:
                            arr = np.mean(arr, axis=1)
                        if w_sr != sr:
                            gcd = int(np.gcd(w_sr, sr))
                            arr = signal.resample_poly(arr, sr // gcd, w_sr // gcd).astype(np.float32)
                        return arr.astype(np.float32), "soulx_singer_cli"
            except Exception:
                pass

    # Deterministic formant-filtered harmonic guide synthesizer (produces clean pitched vocal guide)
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
    sf.write(str(output_path), canvas, sr, subtype="PCM_24")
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

    total = len(phrases)
    for idx, phrase in enumerate(phrases):
        pid = str(phrase.get("id") or f"phr_{idx + 1:03d}")
        sha = compute_phrase_cache_key(
            phrase,
            model_id=model_id,
            transpose_vocal_semitones=transpose_vocal,
            params=rvc_params,
        )
        cache_wav = cache_dir / f"{pid}_{sha}.wav"
        is_dirty = bool(phrase.get("dirty", False))
        selected = (target_ids is None) or (pid in target_ids)

        if cache_wav.is_file() and not is_dirty:
            cache_hits += 1
            phrase["rendered_wav"] = str(cache_wav)
            phrase["dirty"] = False
            clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
            continue

        if not selected and cache_wav.is_file():
            cache_hits += 1
            phrase["rendered_wav"] = str(cache_wav)
            clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))
            continue

        if progress_cb:
            pct = 10.0 + 75.0 * (idx / max(1, total))
            progress_cb("svs_render_phrase", pct, f"渲染乐句 {pid} ({idx + 1}/{total})...", "info")

        guide_wav, backend = _synthesize_phrase_guide_vocal(
            phrase,
            sr=TARGET_SR,
            transpose_semitones=transpose_vocal,
            models_cache_dir=models_cache_dir,
            device=device,
        )
        backends_used.add(backend)

        tmp_guide = cache_dir / f".{pid}_{sha}_guide.wav"
        sf.write(str(tmp_guide), guide_wav, TARGET_SR, subtype="FLOAT")

        if rvc_ckpt and Path(rvc_ckpt).is_file():
            run_rvc_infer_pipeline(
                {
                    "input_path": str(tmp_guide),
                    "output_path": str(cache_wav),
                    "checkpoint_path": rvc_ckpt,
                    "index_path": rvc_index,
                    "f0_up_key": 0.0,  # Pitch already applied in Score MIDI synthesis
                    "index_rate": rvc_params["index_rate"],
                    "protect": rvc_params["protect"],
                    "rms_mix_rate": rvc_params["rms_mix_rate"],
                    "models_cache_dir": models_cache_dir,
                    "device": device,
                    "sample_rate": TARGET_SR,
                }
            )
            tmp_guide.unlink(missing_ok=True)
        else:
            tmp_guide.replace(cache_wav)

        phrase["rendered_wav"] = str(cache_wav)
        phrase["dirty"] = False
        rendered_count += 1
        clips_for_stitch.append((float(phrase["start"]), float(phrase["end"]), cache_wav))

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
