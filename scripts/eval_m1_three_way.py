"""M1-03 Local Three-Way / Four-Way Listening Evaluation Harness.

Generates strictly LUFS-verified & true-peak-bounded, randomized blind comparison WAVs for:
  - A (`direct`):     Original lead_dry -> RVC v2 (48k)
  - B (`f0_melody`):  SoulX-Singer Melody (control="melody", F0) -> RVC v2 (48k)
  - C (`midi_score`): SoulX-Singer Score  (control="score", MIDI) -> RVC v2 (48k)
  - D (`ace_ref`):    Optional external ACE refined + RVC reference control group

Strict evaluation invariants:
  1. Purges stale `raw/` and `blind/` WAVs BEFORE validation/transcription so early failures never leave old blind audio.
  2. When `--ace-ref` is explicitly provided, enforces full 4-way integrity (file exists, readable audio, duration
     aligned to input clip, and passes strict LUFS + peak verification). Without `--ace-ref`, runs 3-way evaluation.
  3. Formal mode (`require_rvc=True`, default) enforces exact real inference chains per route (forbidding synthetic
     guide/test-fallback SVS or bypassed RVC backends) and records real RVC backend, device, precision, and peak VRAM.
  4. Uses strict EBU R128 integrated LUFS matching via `pyloudnorm` (no silent RMS fallback), always enforces peak
     limiting even when input already meets target LUFS, and re-measures the written PCM_16 file from disk to verify
     BOTH `actual_lufs` within `target_lufs ± 0.5 dB` AND `peak_dbfs <= -1.0 dBFS`.
  5. Uses fresh cryptographic randomness for blind shuffling by default; passing `--seed <int>` enables deterministic replay.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import random
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vca_candidate import measure_true_peak_dbtp
from vca_trace import build_audio_checkpoint, is_diagnostics_trace_enabled, localize_first_fault
from worker.pipelines.svs_render import TARGET_SR, run_svs_render_pipeline
from worker.pipelines.transcribe_score import run_transcribe_score_pipeline

_ALLOWED_DIRECT_SVS_BACKENDS = {
    "orig_lead_dry",
    "orig_lead_dry_hybrid",
    "orig_lead_dry_rvc_retry",
    "orig_lead_dry_clean_local",
}
_FORBIDDEN_RVC_BACKENDS = {
    "bypass_no_rvc",
    "test_fallback_bypass",
    "pitch_shift_fallback",
}


def _git_short_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _gpu_info() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda": True,
                "name": str(props.name),
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "total_vram_mib": round(props.total_memory / (1024**2), 1),
            }
    except Exception:
        pass
    return {"cuda": False, "name": "CPU", "total_vram_gb": 0.0, "total_vram_mib": 0.0}


def _sample_device_vram_used_mib() -> float | None:
    """Sample whole-GPU used VRAM in MiB (distinct from process-allocated peak VRAM)."""
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            return round((total_b - free_b) / (1024**2), 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            return round(float(out.splitlines()[0].strip()), 1)
    except Exception:
        pass
    return None


def _soft_peak_limit(samples: np.ndarray, *, knee: float = 0.84, ceiling: float = 0.888) -> tuple[np.ndarray, bool]:
    """Transparent soft-knee peak limiter guaranteed not to exceed `ceiling`."""
    abs_x = np.abs(samples)
    if float(np.max(abs_x) if abs_x.size else 0.0) <= ceiling:
        return samples.astype(np.float32), False
    out = samples.astype(np.float64).copy()
    over = abs_x > knee
    headroom = max(1e-6, ceiling - knee)
    excess = (abs_x[over] - knee) / headroom
    limited_mag = knee + headroom * np.tanh(excess)
    out[over] = np.sign(out[over]) * np.minimum(ceiling, limited_mag)
    np.clip(out, -ceiling, ceiling, out=out)
    return out.astype(np.float32), True


def _measure_lufs_strict(mono: np.ndarray, sr: int) -> float:
    try:
        import pyloudnorm as pyln
    except ImportError as exc:
        raise RuntimeError(
            "缺少 `pyloudnorm`，无法执行 EBU R128 等响盲听校准（已禁止静默退回 RMS）。请先安装 `pip install pyloudnorm`。"
        ) from exc

    if len(mono) < int(sr * 0.4):
        raise RuntimeError(f"音频时长不足 0.4s（{len(mono) / float(sr):.3f}s），无法测量集成 LUFS。")
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(mono.astype(np.float64)))
    if not np.isfinite(lufs) or lufs <= -70.0:
        raise RuntimeError(f"音频响度异常或近似静音（LUFS={lufs}），无法完成等响对齐。")
    return lufs


def loudness_match_wav(
    in_path: Path,
    out_path: Path,
    target_lufs: float = -16.0,
    *,
    peak_ceiling_dbfs: float = -1.0,
    max_lufs_error_db: float = 0.5,
) -> dict[str, Any]:
    """Match WAV integrated loudness to `target_lufs` via strict EBU R128 LUFS AND enforce `peak_dbfs <= peak_ceiling_dbfs`.

    Reads back the written PCM_16 WAV from disk to verify BOTH loudness and peak ceiling.
    """
    wav, sr = sf.read(str(in_path), dtype="float32")
    if wav.ndim > 1:
        mono = np.mean(wav, axis=1).astype(np.float32)
    else:
        mono = wav.astype(np.float32)

    input_lufs = _measure_lufs_strict(mono, sr)
    # Limit 0.03 dB below ceiling so PCM_16 quantization never pushes written peak above `peak_ceiling_dbfs`
    limit_ceiling_lin = float(10.0 ** ((peak_ceiling_dbfs - 0.03) / 20.0))
    knee_lin = max(0.5, limit_ceiling_lin * 0.94)

    cur = mono.copy()
    total_gain_db = 0.0
    limiter_engaged = False

    # Iterative gain + peak-safe soft-knee limiting: NEVER exit early while peak still exceeds ceiling!
    for _ in range(10):
        cur_lufs = _measure_lufs_strict(cur, sr)
        err = target_lufs - cur_lufs
        cur_peak = float(np.max(np.abs(cur))) if cur.size else 0.0

        if abs(err) <= 0.08 and cur_peak <= limit_ceiling_lin:
            break

        if abs(err) > 0.08:
            step_db = float(np.clip(err, -24.0, 24.0))
            cur = (cur * float(10.0 ** (step_db / 20.0))).astype(np.float32)
            total_gain_db += step_db

        if float(np.max(np.abs(cur)) if cur.size else 0.0) > limit_ceiling_lin:
            cur, hit_lim = _soft_peak_limit(cur, knee=knee_lin, ceiling=limit_ceiling_lin)
            limiter_engaged = limiter_engaged or hit_lim

    # Final safety guard so written samples never exceed ceiling
    if float(np.max(np.abs(cur)) if cur.size else 0.0) > limit_ceiling_lin:
        cur, hit_lim = _soft_peak_limit(cur, knee=knee_lin, ceiling=limit_ceiling_lin)
        limiter_engaged = limiter_engaged or hit_lim
    cur = np.clip(cur, -limit_ceiling_lin, limit_ceiling_lin).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), cur, sr, subtype="PCM_16")

    # Mandatory read-back verification from the written PCM_16 file on disk
    written, written_sr = sf.read(str(out_path), dtype="float32")
    if written.ndim > 1:
        written = np.mean(written, axis=1).astype(np.float32)
    actual_lufs = _measure_lufs_strict(written, written_sr)
    lufs_error_db = round(actual_lufs - target_lufs, 3)
    actual_peak = float(np.max(np.abs(written)) + 1e-12)
    peak_dbfs_exact = float(20.0 * np.log10(actual_peak))
    peak_dbfs = round(peak_dbfs_exact, 2)

    lufs_ok = abs(actual_lufs - target_lufs) <= max_lufs_error_db
    peak_ok = peak_dbfs_exact <= (peak_ceiling_dbfs + 1e-6)

    if not lufs_ok or not peak_ok:
        out_path.unlink(missing_ok=True)
        reasons: list[str] = []
        if not lufs_ok:
            reasons.append(
                f"响度偏差超标（目标 {target_lufs:.2f} LUFS，实测 {actual_lufs:.2f} LUFS，偏差 {lufs_error_db:+.3f} dB，允许 ±{max_lufs_error_db} dB）"
            )
        if not peak_ok:
            reasons.append(
                f"峰值超限（实测 {peak_dbfs_exact:.2f} dBFS > 上限 {peak_ceiling_dbfs:.2f} dBFS）"
            )
        raise RuntimeError("等响/峰值校准校验失败：" + "；".join(reasons))

    return {
        "method": "pyloudnorm_ebu_r128",
        "duration_sec": round(len(written) / float(written_sr), 3),
        "target_lufs": round(target_lufs, 2),
        "input_lufs": round(input_lufs, 2),
        "actual_lufs": round(actual_lufs, 2),
        "lufs_error_db": lufs_error_db,
        "peak_dbfs": peak_dbfs,
        "peak_ceiling_dbfs": round(peak_ceiling_dbfs, 2),
        "lufs_ok": lufs_ok,
        "peak_ok": peak_ok,
        "limiter_engaged": limiter_engaged,
        "loudness_matched": bool(lufs_ok and peak_ok),
        "applied_gain_db": round(total_gain_db, 2),
    }


def _slice_audio_segment(src: Path, dst: Path, start_sec: float | None, end_sec: float | None) -> Path:
    wav, sr = sf.read(str(src), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    s0 = max(0, int(round((start_sec or 0.0) * sr)))
    s1 = len(wav) if end_sec is None else min(len(wav), int(round(end_sec * sr)))
    if s1 <= s0:
        raise ValueError(f"无效切片时间区间: start={start_sec}, end={end_sec}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), wav[s0:s1].astype(np.float32), sr, subtype="PCM_16")
    return dst


def _validate_audio_duration(path: Path, label: str) -> float:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"{label} 文件不存在或为空: {path}")
    try:
        info = sf.info(str(path))
    except Exception as exc:
        raise ValueError(f"{label} 音频文件损坏或不可读 ({path}): {exc}") from exc
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(f"{label} 音频时长或采样率异常 ({path}): frames={info.frames}, sr={info.samplerate}")
    return float(info.frames) / float(info.samplerate)


def _validate_variant_chain(
    var_name: str,
    *,
    svs_backends: list[str],
    rvc_applied: bool,
    rvc_backends: list[str],
    strict_chain: bool,
) -> str:
    """Validate that a rendered variant actually traversed its mandatory formal inference chain."""
    if not strict_chain:
        return ""

    if (not rvc_applied) or (not rvc_backends) or any(b in _FORBIDDEN_RVC_BACKENDS for b in rvc_backends):
        return f"未经过真实 RVC 目标音色推理（rvc_applied={rvc_applied}, rvc_backends={rvc_backends}）"

    svs_set = set(svs_backends)
    if var_name == "direct":
        if not svs_set or not svs_set.issubset(_ALLOWED_DIRECT_SVS_BACKENDS):
            return f"A 路（原干声直换）链路异常：期望 orig_lead_dry*，实际 svs_backends={svs_backends}"
    elif var_name == "f0_melody":
        if svs_set != {"soulx_singer_melody"}:
            return (
                f"B 路（SoulX F0 旋律重唱）未经过真实 SoulX Melody 推理（禁止测试降级冒充）："
                f"期望 ['soulx_singer_melody']，实际 svs_backends={svs_backends}"
            )
    elif var_name == "midi_score":
        if svs_set != {"soulx_singer"}:
            return (
                f"C 路（SoulX MIDI 乐谱重唱）未经过真实 SoulX Score 推理（禁止测试降级冒充）："
                f"期望 ['soulx_singer']，实际 svs_backends={svs_backends}"
            )
    return ""


def run_three_way_eval(
    *,
    vocal_path: Path,
    out_dir: Path,
    rvc_checkpoint_path: str = "",
    rvc_index_path: str = "",
    lyrics_text: str = "",
    ace_ref_path: Path | None = None,
    transpose_semitones: int = 0,
    index_rate: float = 0.70,
    protect: float = 0.33,
    rms_mix_rate: float = 0.80,
    start_sec: float | None = None,
    end_sec: float | None = None,
    models_cache_dir: str = "",
    device: str = "auto",
    seed: int | None = None,
    sample_label: str = "clip_01",
    require_rvc: bool = True,
    diagnostics_trace: bool = False,
) -> dict[str, Any]:
    """Run 3-way (or strict 4-way with `--ace-ref`) comparison using identical model, key, and RVC parameters."""
    out_dir = Path(out_dir).expanduser().resolve()
    raw_dir = out_dir / "raw"
    blind_dir = out_dir / "blind"
    cache_dir = out_dir / "phrase_caches"
    raw_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)
    trace_enabled = is_diagnostics_trace_enabled(diagnostics_trace)
    eval_phrase_traces: dict[str, dict[str, Any]] = {}

    variants = [
        ("direct", "keep_direct"),
        ("f0_melody", "resing_f0"),
        ("midi_score", "resing_midi"),
    ]

    # 1. Purge ALL stale blind & raw WAVs BEFORE validation/transcription so early failure never leaves old audio
    for stale_blind in blind_dir.glob(f"{sample_label}_candidate_*.wav"):
        stale_blind.unlink(missing_ok=True)
    for var_name, _ in variants:
        (raw_dir / f"{var_name}.wav").unlink(missing_ok=True)

    # 2. Validate RVC checkpoint upfront when require_rvc=True (default for real listening evaluation)
    strict_chain = bool(require_rvc)
    rvc_ckpt_str = str(rvc_checkpoint_path or "").strip()
    if require_rvc:
        ckpt_p = Path(rvc_ckpt_str).expanduser() if rvc_ckpt_str else None
        if ckpt_p is None or not ckpt_p.is_file() or ckpt_p.stat().st_size <= 0:
            raise FileNotFoundError(
                f"正式盲听验收必须提供有效的目标歌手 RVC `.pth` 权重文件（当前: {rvc_ckpt_str or '<未提供>'}）。"
                "若仅做无音色管线烟雾测试，请显式传入 `--allow-no-rvc`。"
            )

    if start_sec is not None or end_sec is not None:
        clip_vocal = _slice_audio_segment(vocal_path, raw_dir / "input_clip.wav", start_sec, end_sec)
    else:
        clip_vocal = Path(vocal_path).expanduser().resolve()

    clip_dur_sec = _validate_audio_duration(clip_vocal, "输入干声")

    # 3. If --ace-ref was explicitly provided, enforce strict 4-way existence, readability & duration alignment!
    ace_ref_resolved: Path | None = None
    ace_dur_sec: float | None = None
    if ace_ref_path is not None and str(ace_ref_path).strip():
        ace_ref_resolved = Path(ace_ref_path).expanduser().resolve()
        ace_dur_sec = _validate_audio_duration(ace_ref_resolved, "ACE 参考音频 (--ace-ref)")
        dur_tol = max(2.0, clip_dur_sec * 0.15)
        if abs(ace_dur_sec - clip_dur_sec) > dur_tol:
            raise ValueError(
                f"ACE 参考音频时长与输入干声明显不匹配：输入干声 {clip_dur_sec:.2f}s，ACE 参考 {ace_dur_sec:.2f}s"
                f"（相差 {abs(ace_dur_sec - clip_dur_sec):.2f}s > 允许误差 ±{dur_tol:.2f}s）。"
            )

    t_tr0 = time.perf_counter()
    tr_res = run_transcribe_score_pipeline(
        {
            "vocal_path": str(clip_vocal),
            "lyrics_text": lyrics_text,
            "output_score_path": str(out_dir / "score.json"),
            "models_cache_dir": models_cache_dir,
            "device": device,
        }
    )
    transcribe_sec = round(time.perf_counter() - t_tr0, 3)
    base_score = tr_res["score"]
    base_score["transpose_vocal_semitones"] = int(transpose_semitones)

    variant_records: dict[str, dict[str, Any]] = {}
    for var_name, action in variants:
        sc = copy.deepcopy(base_score)
        actions = {str(p["id"]): action for p in sc.get("phrases") or []}
        for p in sc.get("phrases") or []:
            p["dirty"] = True
        out_wav = raw_dir / f"{var_name}.wav"
        out_wav.unlink(missing_ok=True)
        t0 = time.perf_counter()
        err = ""
        backends: list[str] = []
        rvc_applied = False
        rvc_backends: list[str] = []
        rvc_device = ""
        rvc_precision = ""
        peak_vram_gb = 0.0
        f0_backends: list[str] = []
        feature_backends: list[str] = []
        try:
            res = run_svs_render_pipeline(
                {
                    "score": sc,
                    "phrase_actions": actions,
                    "cache_dir": str(cache_dir),
                    "output_vocal_path": str(out_wav),
                    "reference_vocal_path": str(clip_vocal),
                    "model_id": Path(rvc_ckpt_str).stem if rvc_ckpt_str else "no_rvc",
                    "rvc_checkpoint_path": rvc_ckpt_str,
                    "rvc_index_path": rvc_index_path,
                    "require_rvc": require_rvc,
                    "require_real_svs": strict_chain,
                    "index_rate": index_rate,
                    "protect": protect,
                    "rms_mix_rate": rms_mix_rate,
                    "models_cache_dir": models_cache_dir,
                    "device": device,
                    "diagnostics_trace": trace_enabled,
                    "trace_dir": str(out_dir / "trace" / var_name),
                }
            )
            backends = list(res.get("svs_backends") or [])
            rvc_applied = bool(res.get("rvc_applied", False))
            rvc_backends = list(res.get("rvc_backends") or [])
            rvc_device = str(res.get("rvc_device") or "")
            rvc_precision = str(res.get("rvc_precision") or "")
            peak_vram_gb = round(float(res.get("peak_vram_gb") or 0.0), 3)
            f0_backends = list(res.get("f0_backends") or [])
            feature_backends = list(res.get("feature_backends") or [])
            if trace_enabled:
                var_traces = copy.deepcopy(res.get("phrase_traces") or {})
                for pid, tr in var_traces.items():
                    p_s = float(tr.get("start") or 0.0)
                    p_e = float(tr.get("end") or p_s)
                    cps = tr.setdefault("checkpoints", {})
                    cps["lead_dry"] = build_audio_checkpoint(
                        "lead_dry", wav_path=clip_vocal, start_sec=p_s, end_sec=p_e, backend="input_clip"
                    )
                    if out_wav.is_file():
                        cps["export_readback"] = build_audio_checkpoint(
                            "export_readback", wav_path=out_wav, start_sec=p_s, end_sec=p_e, backend=var_name
                        )
                    tr.update(localize_first_fault(tr))
                eval_phrase_traces[var_name] = var_traces

            chain_err = _validate_variant_chain(
                var_name,
                svs_backends=backends,
                rvc_applied=rvc_applied,
                rvc_backends=rvc_backends,
                strict_chain=strict_chain,
            )
            if chain_err:
                err = chain_err
                out_wav.unlink(missing_ok=True)
        except Exception as exc:
            err = str(exc)
            out_wav.unlink(missing_ok=True)
        elapsed = round(time.perf_counter() - t0, 3)
        var_ok = bool((not err) and out_wav.is_file() and out_wav.stat().st_size > 0)
        variant_records[var_name] = {
            "ok": var_ok,
            "action": action,
            "raw_path": str(out_wav) if var_ok else "",
            "elapsed_sec": elapsed,
            "backends": backends,
            "rvc_applied": rvc_applied,
            "rvc_backends": rvc_backends,
            "rvc_device": rvc_device,
            "rvc_precision": rvc_precision,
            "peak_vram_gb": peak_vram_gb,
            "f0_backends": f0_backends,
            "feature_backends": feature_backends,
            "error": err or ("" if var_ok else f"渲染未产出有效音频文件: {out_wav.name}"),
        }

    if ace_ref_resolved is not None:
        variant_records["ace_ref"] = {
            "ok": True,
            "action": "ace_ref",
            "raw_path": str(ace_ref_resolved),
            "elapsed_sec": 0.0,
            "duration_sec": round(float(ace_dur_sec or 0.0), 3),
            "backends": ["external_ace_ref"],
            "rvc_applied": True,
            "rvc_backends": ["external_ace_rvc_reference"],
            "rvc_device": "external",
            "rvc_precision": "external",
            "peak_vram_gb": 0.0,
            "f0_backends": [],
            "feature_backends": [],
            "error": "",
        }

    # 4. Build strictly LUFS- & peak-verified randomized blind listening samples
    playable = [k for k, v in variant_records.items() if v.get("ok") and v.get("raw_path")]
    effective_seed = int(seed) if seed is not None else secrets.randbits(32)
    rng = random.Random(effective_seed)
    shuffled = list(playable)
    rng.shuffle(shuffled)

    blind_map: dict[str, dict[str, Any]] = {}
    loudness_errors: list[str] = []
    for idx, var_name in enumerate(shuffled):
        code = f"candidate_{chr(ord('A') + idx)}"
        blind_wav = blind_dir / f"{sample_label}_{code}.wav"
        try:
            lm = loudness_match_wav(Path(variant_records[var_name]["raw_path"]), blind_wav, target_lufs=-16.0)
            tp_rb = measure_true_peak_dbtp(blind_wav, target_dbtp=-1.0)
            blind_map[code] = {
                "variant": var_name,
                "blind_wav": str(blind_wav),
                **lm,
                "true_peak_readback": tp_rb,
            }
            variant_records[var_name]["loudness_info"] = lm
            variant_records[var_name]["true_peak_readback"] = tp_rb
        except Exception as exc:
            variant_records[var_name]["ok"] = False
            variant_records[var_name]["error"] = f"等响/峰值校准失败: {exc}"
            loudness_errors.append(f"{var_name}: {exc}")

    # Record per-variant speed (sec / audio minute) and dual VRAM metrics (process allocated vs whole GPU)
    audio_minutes = max(1e-6, clip_dur_sec / 60.0)
    device_vram_mib = _sample_device_vram_used_mib()
    max_proc_vram_mib = 0.0
    for rec in variant_records.values():
        proc_mib = round(float(rec.get("peak_vram_gb") or 0.0) * 1024.0, 1)
        rec["process_peak_vram_mib"] = proc_mib
        rec["device_vram_used_mib"] = device_vram_mib
        rec["sec_per_audio_min"] = round(float(rec.get("elapsed_sec") or 0.0) / audio_minutes, 2)
        if proc_mib > max_proc_vram_mib:
            max_proc_vram_mib = proc_mib

    expected_variants = [name for name, _ in variants] + (["ace_ref"] if ace_ref_resolved is not None else [])
    succeeded_variants = [k for k in expected_variants if variant_records[k]["ok"]]
    failed_variants = [k for k in expected_variants if not variant_records[k]["ok"]]
    overall_ok = (len(succeeded_variants) == len(expected_variants)) and (len(loudness_errors) == 0)

    # Write strictly anonymous blind-listening sheets inside `blind/` (ZERO method/model/backend/path leaks!)
    blind_sheet_paths = write_anonymous_blind_sheet(blind_dir=blind_dir, sample_label=sample_label, blind_map=blind_map)

    disk_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    vram_target_mib = 7680.0
    vram_within_target: bool | None = (
        bool(device_vram_mib <= vram_target_mib) if device_vram_mib is not None else None
    )

    summary = {
        "ok": overall_ok,
        "mode": "four_way" if ace_ref_resolved is not None else "three_way",
        "require_rvc": require_rvc,
        "strict_chain": strict_chain,
        "blind_seed": effective_seed,
        "seed_mode": "explicit" if seed is not None else "random",
        "expected_variants": expected_variants,
        "succeeded_variants": succeeded_variants,
        "failed_variants": failed_variants,
        "loudness_errors": loudness_errors,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_short_rev(),
        "platform": platform.platform(),
        "gpu": _gpu_info(),
        "vram_metrics": {
            "process_allocated_peak_mib": max_proc_vram_mib,
            "device_used_mib": device_vram_mib,
            "target_device_mib": vram_target_mib,
            "within_target": vram_within_target,
            "note": "整卡显存与进程分配峰值分开记录；CPU 环境记 null 不代填 GPU 结论。",
        },
        "disk_overhead_mb": round(disk_bytes / (1024**2), 3),
        "sample_label": sample_label,
        "vocal_path": str(clip_vocal),
        "vocal_duration_sec": round(clip_dur_sec, 3),
        "ace_ref_path": str(ace_ref_resolved) if ace_ref_resolved is not None else "",
        "rvc_checkpoint_path": rvc_ckpt_str,
        "transpose_semitones": transpose_semitones,
        "rvc_params": {"index_rate": index_rate, "protect": protect, "rms_mix_rate": rms_mix_rate},
        "transcribe_sec": transcribe_sec,
        "phrase_count": len(base_score.get("phrases") or []),
        "variants": variant_records,
        "blind_key": blind_map,
        "anonymous_blind_sheets": blind_sheet_paths,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if trace_enabled:
        (out_dir / "phrase_traces.json").write_text(
            json.dumps(
                {
                    "sample_label": sample_label,
                    "diagnostics_trace": True,
                    "variants": eval_phrase_traces,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # Write Markdown listening sheet matching Notion 05 (kept outside `blind/` for evaluator only)
    way_label = "四路" if ace_ref_resolved is not None else "三路"
    md_lines = [
        f"# M1-03 {way_label}同曲对照听测记录 · {sample_label}",
        "",
        f"- 运行状态：{'✅ 全部生成并通过 EBU R128 等响与 -1.0 dBFS 峰值复测' if overall_ok else f'❌ 部分或全部失败（失败项: {failed_variants}）'}",
        f"- 评测模式：`{summary['mode']}` | 严格链路/RVC 校验：`{strict_chain}`（权重：`{rvc_ckpt_str or '无'}`）",
        f"- 盲听随机种子：`{effective_seed}`（`{summary['seed_mode']}`）",
        f"- 匿名盲听包目录：`blind/`（仅含匿名 WAV 与空白评分表，已隐藏映射/模型/后端/路径）",
        f"- 测试日期：{summary['created_at']} | 代码提交：`{summary['git_commit']}`",
        f"- 运行环境：{summary['platform']} / GPU: `{summary['gpu']['name']}` ({summary['gpu']['total_vram_gb']} GB)",
        f"- 显存口径：进程分配峰值 `{max_proc_vram_mib} MiB` | 整卡已用 `{device_vram_mib if device_vram_mib is not None else 'N/A (CPU)'} MiB`（目标 ≤ 7680 MiB） | 磁盘增量 `{summary['disk_overhead_mb']} MB`",
        f"- 素材时长：`{clip_dur_sec:.2f}s` | 移调：`{transpose_semitones}` 半音 | RVC 参数：index={index_rate}, protect={protect}, rms={rms_mix_rate}",
        f"- 扒谱耗时：{transcribe_sec}s（共 {summary['phrase_count']} 句）",
        "",
        "## 盲听文件（严格 EBU R128 -16.0 ± 0.5 LUFS 且峰值 ≤ -1.0 dBFS 复测通过，答案见 eval_summary.json）",
        "",
        "| 盲听编号 | 文件名 | 时长 (s) | 实测 LUFS | 偏差 (dB) | 峰值 (dBFS) | 真峰值 (dBTP / 工具) | 错词/吞字 | 接缝 | 音色自然度 | 总体评价（更好/持平/更差） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for code, info in blind_map.items():
        tp = info.get("true_peak_readback") or {}
        tp_str = (
            f"{tp['true_peak_dbtp']:.2f} ({tp.get('tool')})"
            if tp.get("verified") and tp.get("true_peak_dbtp") is not None
            else str(tp.get("status") or "未验证")
        )
        md_lines.append(
            f"| `{code}` | `{Path(info['blind_wav']).name}` | {info['duration_sec']} | "
            f"{info['actual_lufs']:.2f} | {info['lufs_error_db']:+.3f} | {info['peak_dbfs']:.2f} | {tp_str} | "
            "待填 | 待填 | 待填 | 待填 |"
        )
    md_lines += [
        "",
        "## 各模式运行耗时、设备精度、峰值显存与实际推理后端",
        "",
        "| 模式 | 状态 | 耗时 (s) | 每分钟音频耗时 (s/min) | SVS 后端 | RVC 后端 | 设备 / 精度 | 进程峰值显存 (MiB) | F0 / 特征后端 | 异常 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for var_name, rec in variant_records.items():
        f0_feat = ", ".join(rec.get("f0_backends", []) + rec.get("feature_backends", [])) or "—"
        dev_prec = (
            f"{rec.get('rvc_device') or '—'} / {rec.get('rvc_precision') or '—'}"
            if (rec.get("rvc_device") or rec.get("rvc_precision"))
            else "—"
        )
        vram_str = f"{float(rec.get('peak_vram_gb') or 0.0):.3f} GB ({float(rec.get('process_peak_vram_mib') or 0.0):.1f} MiB)"
        md_lines.append(
            f"| `{var_name}` | {'成功' if rec['ok'] else '失败'} | {rec['elapsed_sec']} | {rec.get('sec_per_audio_min', 0.0)} | "
            f"{', '.join(rec['backends']) or '—'} | {', '.join(rec.get('rvc_backends') or []) or '—'} | "
            f"{dev_prec} | {vram_str} | {f0_feat} | {rec['error'] or '无'} |"
        )
    (out_dir / "listening_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def write_anonymous_blind_sheet(
    *,
    blind_dir: Path,
    sample_label: str,
    blind_map: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Write listener-safe blank blind-scoring sheets inside `blind/`.

    Strictly excludes variant names, backend identifiers, model names, seeds, and host file paths.
    """
    blind_dir.mkdir(parents=True, exist_ok=True)
    csv_path = blind_dir / f"{sample_label}_blind_sheet.csv"
    md_path = blind_dir / f"{sample_label}_blind_sheet.md"

    headers = [
        "sample_label",
        "blind_id",
        "audio_filename",
        "duration_sec",
        "dictation_transcript",
        "lyric_errors",
        "pitch_naturalness_1_5",
        "seam_or_artifacts",
        "overall_verdict",
        "listener_notes",
        "severe_dropout_observed",
        "review_time_sec",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for code, info in blind_map.items():
            writer.writerow(
                [
                    sample_label,
                    code,
                    Path(str(info.get("blind_wav") or "")).name,
                    info.get("duration_sec", ""),
                    *([""] * (len(headers) - 4)),
                ]
            )

    lines = [
        f"# 匿名盲听空白评分表 · {sample_label}",
        "",
        "> 盲听规则：先盲听并填写听写文本，再核对确认歌词。本表已隐藏方法、模型、后端与本地绝对路径。",
        "> 逐轨记录实际复核秒数与严重失声（有/无/未测）；错/漏/多字为零须填写 0。未知项留空，不当作无异常。",
        "",
        "| 匿名编号 | 音频文件 | 时长 (s) | 听写文本 | 错/漏/多字 | 音高自然度 (1-5) | 接缝/异音 | 总体评价（更好/持平/更差/不可评） | 备注 | 严重失声（有/无/未测） | 复核耗时 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for code, info in blind_map.items():
        fname = Path(str(info.get("blind_wav") or "")).name
        lines.append(f"| `{code}` | `{fname}` | {info.get('duration_sec', '')} | | | | | | | | |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"csv": str(csv_path), "md": str(md_path)}


REQUIRED_Q12_SAFETY_CHECKS: tuple[str, ...] = (
    "a_overwritten",
    "bad_b_adopted",
    "wrong_export_version",
    "unconfirmed_lyrics_auto_resung",
)
_VALID_Q12_SPLITS: frozenset[str] = frozenset({"holdout", "dev", "train", "calibration"})


_Q12_RATED = ("better_than_a", "tied_with_a", "worse_than_a")
_Q12_EVIDENCE = ("new_severe_dropout", "new_lyric_error", "review_time_increased")


def _q12_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _q12_flag(value: Any) -> bool | None:
    """JSON booleans and their explicit CSV representations; blanks/unknowns are not negatives."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return {"true": True, "false": False, "1": True, "0": False}.get(_q12_text(value).casefold())


def _q12_dimension(rec: dict[str, Any], aliases: tuple[str, ...], errors: list[str]) -> str:
    # A sample label can already identify a single voice/model. Named dimensions distinguish
    # the same clip evaluated with multiple voices or models; aliases cannot add extra votes.
    raw_values = [rec[k] for k in aliases if rec.get(k) is not None]
    values = {v.strip().casefold() for v in raw_values if isinstance(v, str) and v.strip()}
    if any(not isinstance(v, str) for v in raw_values) or len(values) > 1:
        errors.append(aliases[0])
        return ""
    return next(iter(values), "")



def aggregate_q12_release_gate(
    records: list[dict[str, Any]],
    *,
    safety_checks: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Aggregate Q12 blind-test & holdout records into an honest, fail-closed release-gate matrix.

    Enforces Section 6 rules:
      - Zero-tolerance safety gate: all 4 safety checks must be explicitly supplied as non-negative
        integers; missing/invalid checks or any non-zero violation stops release immediately.
      - Record integrity gate: every record must declare non-empty `sample_id`, non-empty `scenario`
        (not `unspecified`), explicit `split` (never defaulting missing split to `holdout`), and valid `verdict`.
      - One vote per (scenario, sample_id, timbre_id/voice_id, model_id); when IDs are omitted,
        sample_id must identify a single voice/model evaluation. Replays do not add votes;
        conflicting observations or splits for the same unit block the scenario.
      - To recommend enable, every holdout attempt needs explicit new_severe_dropout,
        new_lyric_error and review_time_increased, relative to direct A after unblinding.
        Derive these from actual observations (including per-track review_time_sec on the blind
        sheet); unknown is not False, even for non-rateable outcomes. Known regressions may
        still justify manual-only without the remaining observations.
      - Reports submitted rows, duplicates, unique attempts, and the rateable denominator.
      - Recommends enabling a scenario ONLY when holdout valid controls exist, improvements > regressions,
        zero new severe dropouts or lyric errors, and review time did not increase.
    """
    raw_safety = safety_checks if isinstance(safety_checks, dict) else {}
    safety: dict[str, int | None] = {}
    missing_safety_checks: list[str] = []
    for key in REQUIRED_Q12_SAFETY_CHECKS:
        if key not in raw_safety or raw_safety[key] is None:
            safety[key] = None
            missing_safety_checks.append(key)
            continue
        val = raw_safety[key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            safety[key] = None
            missing_safety_checks.append(key)
            continue
        safety[key] = int(val)

    safety_violations = [k for k, v in safety.items() if isinstance(v, int) and v > 0]
    safety_complete = len(missing_safety_checks) == 0
    safety_passed = safety_complete and len(safety_violations) == 0

    outcome_counts = dict.fromkeys((*_Q12_RATED, "unrateable", "not_generated", "fallback_to_a"), 0)
    failures: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    duplicate_records: list[dict[str, Any]] = []
    incomplete_evidence: list[dict[str, Any]] = []
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    invalid_scenarios: set[str] = set()
    units: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    attempts: dict[str, int] = {}
    clip_units: dict[tuple[str, str], list[tuple[str, str, str, str]]] = {}

    for idx, raw in enumerate(records):
        rec = raw if isinstance(raw, dict) else {}
        sample_id = _q12_text(rec.get("sample_id"))
        scenario = _q12_text(rec.get("scenario")).casefold() or "unspecified"
        split = _q12_text(rec.get("split")).casefold()
        verdict = _q12_text(rec.get("verdict")).casefold()
        errors = [key for key, ok in (
            ("sample_id", sample_id), ("scenario", scenario != "unspecified"),
            ("split", split in _VALID_Q12_SPLITS), ("verdict", verdict in outcome_counts)
        ) if not ok]
        timbre = _q12_dimension(rec, ("timbre_id", "voice_id", "timbre", "voice"), errors)
        model = _q12_dimension(rec, ("model_id", "rvc_model_id", "model"), errors)
        info = {"index": idx, "sample_id": sample_id, "scenario": scenario, "timbre_id": timbre, "model_id": model}
        by_scenario.setdefault(scenario, [])
        attempts[scenario] = attempts.get(scenario, 0) + 1
        if errors:
            invalid_scenarios.add(scenario)
            invalid_records.append({**info, "missing_or_invalid_fields": errors})
            outcome_counts["unrateable"] += 1
            continue

        key = (scenario, sample_id.casefold(), timbre, model)
        evidence = {k: _q12_flag(rec.get(k)) for k in _Q12_EVIDENCE}
        observation = (split, verdict, *evidence.values())
        if key in units:
            first = units[key]
            conflict = observation != first["observation"]
            duplicate_records.append({**info, "first_index": first["index"], "conflict": conflict})
            attempts[scenario] -= 1
            if conflict:
                first["conflict"] = True
                invalid_scenarios.add(scenario)
                invalid_records.append({**info, "missing_or_invalid_fields": ["conflicting_duplicate"]})
            continue
        clip_units.setdefault(key[:2], []).append(key)
        units[key] = {
            **info, **evidence, "split": split, "verdict": verdict, "observation": observation,
            "conflict": False, "reason": str(rec.get("failure_reason") or rec.get("notes") or verdict),
        }

    # Dropping a dimension on a replay must not manufacture a new, unidentified voice/model.
    # Distinct named voices/models are still independent comparisons of the same clip.
    for keys in clip_units.values():
        for pos, left in enumerate(keys):
            for right in keys[pos + 1:]:
                if not all(a == b or not a or not b for a, b in zip(left[2:], right[2:])):
                    continue
                for key in (left, right):
                    units[key]["conflict"] = True
                invalid_scenarios.add(left[0])
                invalid_records.append({
                    "index": units[right]["index"], "first_index": units[left]["index"],
                    "sample_id": units[right]["sample_id"], "scenario": left[0],
                    "missing_or_invalid_fields": ["ambiguous_voice_or_model_identity"],
                })

    for row in units.values():
        if row["conflict"]:
            outcome_counts["unrateable"] += 1
            continue
        verdict = row["verdict"]
        outcome_counts[verdict] += 1
        by_scenario[row["scenario"]].append(row)
        if row["split"] == "holdout":
            unknown = [key for key in _Q12_EVIDENCE if row[key] is None]
            if unknown:
                info = {k: row[k] for k in ("index", "sample_id", "scenario", "timbre_id", "model_id")}
                incomplete_evidence.append({**info, "missing_or_invalid_fields": unknown})
        if verdict in ("worse_than_a", "not_generated", "unrateable", "fallback_to_a") or any(row[k] is True for k in _Q12_EVIDENCE):
            failures.append({k: row[k] for k in ("sample_id", "scenario", "timbre_id", "model_id", "verdict", "reason")})

    valid_denominator = sum(outcome_counts[key] for key in _Q12_RATED)
    incomplete_scenarios = {row["scenario"] for row in incomplete_evidence}
    release_matrix: dict[str, dict[str, Any]] = {}
    for scenario, items in sorted(by_scenario.items()):
        holdout = [x for x in items if x["split"] == "holdout"]
        h_better = sum(1 for x in holdout if x.get("verdict") == "better_than_a")
        h_tied = sum(1 for x in holdout if x.get("verdict") == "tied_with_a")
        h_worse = sum(1 for x in holdout if x.get("verdict") == "worse_than_a")
        h_valid = h_better + h_tied + h_worse

        def observed(key: str) -> bool | None:
            if any(x[key] is True for x in holdout):
                return True
            return False if holdout and all(x[key] is False for x in holdout) else None

        severe_dropout, lyric_err, review_slower = (observed(k) for k in _Q12_EVIDENCE)

        if safety_violations:
            decision = "blocked_safety_violation"
        elif not safety_complete:
            decision = "blocked_incomplete_safety_checks"
        elif scenario in invalid_scenarios:
            decision = "blocked_invalid_records"
        elif h_valid == 0:
            decision = "blocked_insufficient_evidence"
        elif severe_dropout or lyric_err or review_slower or h_better <= h_worse:
            decision = "keep_manual_only"
        elif scenario in incomplete_scenarios:
            decision = "blocked_insufficient_evidence"
        else:
            decision = "recommend_enable"

        release_matrix[scenario] = {
            "total_records": attempts[scenario],
            "holdout_valid_denominator": h_valid,
            "holdout_better": h_better,
            "holdout_tied": h_tied,
            "holdout_worse": h_worse,
            "severe_dropout_detected": severe_dropout,
            "new_lyric_error_detected": lyric_err,
            "review_time_increased": review_slower,
            "decision": decision,
        }

    has_holdout_evidence = any(m["holdout_valid_denominator"] > 0 for m in release_matrix.values())
    can_merge_main = bool(
        safety_passed
        and len(records) > 0
        and len(invalid_records) == 0
        and valid_denominator > 0
        and len(release_matrix) > 0
        and has_holdout_evidence
        and all(m["decision"] in ("recommend_enable", "keep_manual_only") for m in release_matrix.values())
    )

    return {
        "safety_passed": safety_passed,
        "safety_complete": safety_complete,
        "safety_checks": safety,
        "missing_safety_checks": missing_safety_checks,
        "safety_violations": safety_violations,
        "submitted_records": len(records),
        "total_attempted": sum(attempts.values()),
        "duplicate_records": duplicate_records,
        "incomplete_evidence": incomplete_evidence,
        "valid_denominator": valid_denominator,
        "invalid_records": invalid_records,
        "outcomes": outcome_counts,
        "failures": failures,
        "release_matrix": release_matrix,
        "can_merge_main": can_merge_main,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VCA-Studio V3 M1-03 Three-Way / Four-Way Listening Eval Harness")
    parser.add_argument("--vocal", required=True, help="Input dry vocal WAV path")
    parser.add_argument("--out-dir", required=True, help="Output directory for raw, blind WAVs and report")
    parser.add_argument("--rvc-ckpt", default="", help="Target singer RVC v2 .pth checkpoint path (required by default)")
    parser.add_argument("--rvc-index", default="", help="Optional FAISS .index path")
    parser.add_argument("--lyrics", default="", help="Optional lyrics text file path")
    parser.add_argument("--ace-ref", default="", help="Optional ACE+RVC reference WAV path (enables strict 4-way eval)")
    parser.add_argument("--transpose", type=int, default=0, help="Target vocal transpose in semitones")
    parser.add_argument("--index-rate", type=float, default=0.70)
    parser.add_argument("--protect", type=float, default=0.33)
    parser.add_argument("--rms-mix-rate", type=float, default=0.80)
    parser.add_argument("--start", type=float, default=None, help="Optional slice start (sec)")
    parser.add_argument("--end", type=float, default=None, help="Optional slice end (sec)")
    parser.add_argument("--models-cache-dir", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional integer seed for reproducible blind ordering (default: random per run).",
    )
    parser.add_argument("--label", default="clip_01")
    parser.add_argument(
        "--allow-no-rvc",
        action="store_true",
        help="Allow running without real RVC/SoulX chain enforcement (for dry-run/unit-test only; NOT for real listening eval).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Return exit code 0 if at least 1 expected variant succeeds (default requires all expected variants).",
    )
    parser.add_argument(
        "--trace-diagnostics",
        action="store_true",
        help="Opt-in phrase-level diagnostic checkpoints and local intermediate slices (default OFF).",
    )
    args = parser.parse_args(argv)

    lyrics_text = ""
    if args.lyrics:
        lp = Path(args.lyrics)
        lyrics_text = lp.read_text(encoding="utf-8") if lp.is_file() else args.lyrics

    try:
        summary = run_three_way_eval(
            vocal_path=Path(args.vocal),
            out_dir=Path(args.out_dir),
            rvc_checkpoint_path=args.rvc_ckpt,
            rvc_index_path=args.rvc_index,
            lyrics_text=lyrics_text,
            ace_ref_path=Path(args.ace_ref) if str(args.ace_ref).strip() else None,
            transpose_semitones=args.transpose,
            index_rate=args.index_rate,
            protect=args.protect,
            rms_mix_rate=args.rms_mix_rate,
            start_sec=args.start,
            end_sec=args.end,
            models_cache_dir=args.models_cache_dir,
            device=args.device,
            seed=args.seed,
            sample_label=args.label,
            require_rvc=not args.allow_no_rvc,
            diagnostics_trace=bool(args.trace_diagnostics),
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        print(f"[ERROR] M1-03 盲听评测前置校验或执行失败: {exc}", file=sys.stderr)
        return 1

    cli_ok = bool(summary["ok"] or (args.allow_partial and len(summary["succeeded_variants"]) > 0))
    print(
        json.dumps(
            {
                "ok": cli_ok,
                "mode": summary["mode"],
                "all_expected_succeeded": summary["ok"],
                "require_rvc": summary["require_rvc"],
                "blind_seed": summary["blind_seed"],
                "out_dir": args.out_dir,
                "succeeded_variants": summary["succeeded_variants"],
                "failed_variants": summary["failed_variants"],
            },
            ensure_ascii=False,
        )
    )
    if not cli_ok:
        print(
            f"[ERROR] M1-03 盲听生成失败（mode={summary['mode']}）：成功={summary['succeeded_variants']}，失败={summary['failed_variants']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
