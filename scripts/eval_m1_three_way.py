"""M1-03 Local Three-Way Listening Evaluation Harness.

Generates strictly LUFS-verified, randomized blind comparison WAVs for:
  - direct     (RVC direct conversion on original lead_dry)
  - f0_melody  (SoulX control="melody" + same RVC model/params)
  - midi_score (SoulX control="score" + same RVC model/params)
  - optional ace_ref (human/ACE reference control group)

Strict evaluation invariants:
  1. Purges stale `raw/` and `blind/` WAVs BEFORE transcription so early failures never leave old blind audio.
  2. Requires a valid RVC `.pth` checkpoint by default (`require_rvc=True`) and verifies `rvc_applied=True`
     (recording actual SVS / RVC / F0 / ContentVec backends per variant).
  3. Uses strict EBU R128 integrated LUFS matching via `pyloudnorm` (no silent RMS fallback), applies
     peak-safe iterative soft-knee ceiling (-1.0 dBFS), and re-measures the written output WAV from disk
     to verify `|actual_lufs - target_lufs| <= max_lufs_error_db`.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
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

from worker.pipelines.svs_render import TARGET_SR, run_svs_render_pipeline
from worker.pipelines.transcribe_score import run_transcribe_score_pipeline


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
            }
    except Exception:
        pass
    return {"cuda": False, "name": "CPU", "total_vram_gb": 0.0}


def _soft_peak_limit(samples: np.ndarray, *, knee: float = 0.85, ceiling: float = 0.89125) -> tuple[np.ndarray, bool]:
    """Transparent soft-knee peak limiter (ceiling = -1.0 dBFS = 0.89125)."""
    abs_x = np.abs(samples)
    if float(np.max(abs_x) if abs_x.size else 0.0) <= ceiling:
        return samples.astype(np.float32), False
    out = samples.astype(np.float64).copy()
    over = abs_x > knee
    headroom = max(1e-6, ceiling - knee)
    excess = (abs_x[over] - knee) / headroom
    limited_mag = knee + headroom * np.tanh(excess)
    out[over] = np.sign(out[over]) * np.minimum(ceiling, limited_mag)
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
    """Match WAV integrated loudness to `target_lufs` via strict EBU R128 LUFS with disk read-back verification."""
    wav, sr = sf.read(str(in_path), dtype="float32")
    if wav.ndim > 1:
        mono = np.mean(wav, axis=1).astype(np.float32)
    else:
        mono = wav.astype(np.float32)

    input_lufs = _measure_lufs_strict(mono, sr)
    ceiling_lin = float(10.0 ** (peak_ceiling_dbfs / 20.0))
    knee_lin = max(0.5, ceiling_lin * 0.95)

    # Iterative gain + peak-safe soft-knee limiting so post-limiting integrated LUFS converges to target_lufs
    cur = mono.copy()
    total_gain_db = 0.0
    limiter_engaged = False
    for _ in range(6):
        cur_lufs = _measure_lufs_strict(cur, sr)
        err = target_lufs - cur_lufs
        if abs(err) <= 0.08:
            break
        step_db = float(np.clip(err, -24.0, 24.0))
        cur = (cur * float(10.0 ** (step_db / 20.0))).astype(np.float32)
        total_gain_db += step_db
        cur, hit_lim = _soft_peak_limit(cur, knee=knee_lin, ceiling=ceiling_lin)
        limiter_engaged = limiter_engaged or hit_lim

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), cur.astype(np.float32), sr, subtype="PCM_16")

    # Mandatory read-back verification from the written PCM_16 file on disk
    written, written_sr = sf.read(str(out_path), dtype="float32")
    if written.ndim > 1:
        written = np.mean(written, axis=1).astype(np.float32)
    actual_lufs = _measure_lufs_strict(written, written_sr)
    lufs_error_db = round(actual_lufs - target_lufs, 3)
    actual_peak = float(np.max(np.abs(written)) + 1e-12)
    peak_dbfs = round(float(20.0 * np.log10(actual_peak)), 2)
    matched = abs(actual_lufs - target_lufs) <= max_lufs_error_db

    if not matched:
        out_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"等响校准未收敛：目标 {target_lufs:.2f} LUFS，实测输出 {actual_lufs:.2f} LUFS"
            f"（偏差 {lufs_error_db:+.3f} dB，超过允许误差 ±{max_lufs_error_db} dB）。"
        )

    return {
        "method": "pyloudnorm_ebu_r128",
        "duration_sec": round(len(written) / float(written_sr), 3),
        "target_lufs": round(target_lufs, 2),
        "input_lufs": round(input_lufs, 2),
        "actual_lufs": round(actual_lufs, 2),
        "lufs_error_db": lufs_error_db,
        "peak_dbfs": peak_dbfs,
        "limiter_engaged": limiter_engaged,
        "loudness_matched": matched,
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
    seed: int = 42,
    sample_label: str = "clip_01",
    require_rvc: bool = True,
) -> dict[str, Any]:
    """Run direct / F0-melody / MIDI-score comparison using identical model, key, and RVC parameters."""
    out_dir = Path(out_dir).expanduser().resolve()
    raw_dir = out_dir / "raw"
    blind_dir = out_dir / "blind"
    cache_dir = out_dir / "phrase_caches"
    raw_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        ("direct", "keep_direct"),
        ("f0_melody", "resing_f0"),
        ("midi_score", "resing_midi"),
    ]

    # 1. Purge ALL stale blind & raw WAVs BEFORE transcription/validation so early failure never leaves old audio
    for stale_blind in blind_dir.glob(f"{sample_label}_candidate_*.wav"):
        stale_blind.unlink(missing_ok=True)
    for var_name, _ in variants:
        (raw_dir / f"{var_name}.wav").unlink(missing_ok=True)

    # 2. Validate RVC checkpoint upfront when require_rvc=True (default for real listening evaluation)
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
                    "index_rate": index_rate,
                    "protect": protect,
                    "rms_mix_rate": rms_mix_rate,
                    "models_cache_dir": models_cache_dir,
                    "device": device,
                }
            )
            backends = list(res.get("svs_backends") or [])
            rvc_applied = bool(res.get("rvc_applied", False))
            rvc_backends = list(res.get("rvc_backends") or [])
            f0_backends = list(res.get("f0_backends") or [])
            feature_backends = list(res.get("feature_backends") or [])
            if require_rvc and (
                not rvc_applied or any(b in ("bypass_no_rvc", "test_fallback_bypass") for b in rvc_backends)
            ):
                err = f"未经过真实 RVC 目标音色推理（rvc_applied={rvc_applied}, rvc_backends={rvc_backends}）"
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
            "f0_backends": f0_backends,
            "feature_backends": feature_backends,
            "error": err or ("" if var_ok else f"渲染未产出有效音频文件: {out_wav.name}"),
        }

    if ace_ref_path and Path(ace_ref_path).is_file():
        variant_records["ace_ref"] = {
            "ok": True,
            "action": "ace_ref",
            "raw_path": str(Path(ace_ref_path).expanduser().resolve()),
            "elapsed_sec": 0.0,
            "backends": ["external_ace_ref"],
            "rvc_applied": False,
            "rvc_backends": ["external_reference"],
            "f0_backends": [],
            "feature_backends": [],
            "error": "",
        }

    # 3. Build strictly LUFS-verified randomized blind listening samples
    playable = [k for k, v in variant_records.items() if v.get("ok") and v.get("raw_path")]
    rng = random.Random(seed)
    shuffled = list(playable)
    rng.shuffle(shuffled)

    blind_map: dict[str, dict[str, Any]] = {}
    loudness_errors: list[str] = []
    for idx, var_name in enumerate(shuffled):
        code = f"candidate_{chr(ord('A') + idx)}"
        blind_wav = blind_dir / f"{sample_label}_{code}.wav"
        try:
            lm = loudness_match_wav(Path(variant_records[var_name]["raw_path"]), blind_wav, target_lufs=-16.0)
            blind_map[code] = {
                "variant": var_name,
                "blind_wav": str(blind_wav),
                **lm,
            }
            variant_records[var_name]["loudness_info"] = lm
        except Exception as exc:
            variant_records[var_name]["ok"] = False
            variant_records[var_name]["error"] = f"等响校准失败: {exc}"
            loudness_errors.append(f"{var_name}: {exc}")

    core_names = [name for name, _ in variants]
    succeeded_variants = [k for k in core_names if variant_records[k]["ok"]]
    failed_variants = [k for k in core_names if not variant_records[k]["ok"]]
    overall_ok = (len(succeeded_variants) == len(core_names)) and (len(loudness_errors) == 0)

    summary = {
        "ok": overall_ok,
        "require_rvc": require_rvc,
        "succeeded_variants": succeeded_variants,
        "failed_variants": failed_variants,
        "loudness_errors": loudness_errors,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_short_rev(),
        "platform": platform.platform(),
        "gpu": _gpu_info(),
        "sample_label": sample_label,
        "vocal_path": str(clip_vocal),
        "rvc_checkpoint_path": rvc_ckpt_str,
        "transpose_semitones": transpose_semitones,
        "rvc_params": {"index_rate": index_rate, "protect": protect, "rms_mix_rate": rms_mix_rate},
        "transcribe_sec": transcribe_sec,
        "phrase_count": len(base_score.get("phrases") or []),
        "variants": variant_records,
        "blind_key": blind_map,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write Markdown listening sheet matching Notion 05
    md_lines = [
        f"# M1-03 三版同曲对照听测记录 · {sample_label}",
        "",
        f"- 运行状态：{'✅ 三路全部生成并通过 EBU R128 等响复测' if overall_ok else f'❌ 部分或全部失败（失败项: {failed_variants}）'}",
        f"- 强制 RVC 校验：`{require_rvc}`（权重：`{rvc_ckpt_str or '无'}`）",
        f"- 测试日期：{summary['created_at']}",
        f"- 代码提交：`{summary['git_commit']}`",
        f"- 运行环境：{summary['platform']} / GPU: `{summary['gpu']['name']}` ({summary['gpu']['total_vram_gb']} GB)",
        f"- 移调：`{transpose_semitones}` 半音 | RVC 参数：index={index_rate}, protect={protect}, rms={rms_mix_rate}",
        f"- 扒谱耗时：{transcribe_sec}s（共 {summary['phrase_count']} 句）",
        "",
        "## 盲听文件（严格 EBU R128 -16.0 LUFS 复测通过，答案见 eval_summary.json）",
        "",
        "| 盲听编号 | 文件路径 | 时长 (s) | 实测 LUFS | 偏差 (dB) | 峰值 (dBFS) | 错词/吞字 | 接缝 | 音色自然度 | 总体评价（更好/持平/更差） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for code, info in blind_map.items():
        md_lines.append(
            f"| `{code}` | `{Path(info['blind_wav']).name}` | {info['duration_sec']} | "
            f"{info['actual_lufs']:.2f} | {info['lufs_error_db']:+.3f} | {info['peak_dbfs']:.2f} | "
            "待填 | 待填 | 待填 | 待填 |"
        )
    md_lines += [
        "",
        "## 各模式运行耗时与实际推理后端",
        "",
        "| 模式 | 状态 | 耗时 (s) | SVS 后端 | RVC 后端 | F0 / 特征后端 | 异常 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for var_name, rec in variant_records.items():
        f0_feat = ", ".join(rec.get("f0_backends", []) + rec.get("feature_backends", [])) or "—"
        md_lines.append(
            f"| `{var_name}` | {'成功' if rec['ok'] else '失败'} | {rec['elapsed_sec']} | "
            f"{', '.join(rec['backends']) or '—'} | {', '.join(rec.get('rvc_backends') or []) or '—'} | "
            f"{f0_feat} | {rec['error'] or '无'} |"
        )
    (out_dir / "listening_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VCA-Studio V3 M1-03 Three-Way Listening Eval Harness")
    parser.add_argument("--vocal", required=True, help="Input dry vocal WAV path")
    parser.add_argument("--out-dir", required=True, help="Output directory for raw, blind WAVs and report")
    parser.add_argument("--rvc-ckpt", default="", help="Target singer RVC v2 .pth checkpoint path (required by default)")
    parser.add_argument("--rvc-index", default="", help="Optional FAISS .index path")
    parser.add_argument("--lyrics", default="", help="Optional lyrics text file path")
    parser.add_argument("--ace-ref", default="", help="Optional ACE reference WAV path (already RVC-converted or raw control)")
    parser.add_argument("--transpose", type=int, default=0, help="Target vocal transpose in semitones")
    parser.add_argument("--index-rate", type=float, default=0.70)
    parser.add_argument("--protect", type=float, default=0.33)
    parser.add_argument("--rms-mix-rate", type=float, default=0.80)
    parser.add_argument("--start", type=float, default=None, help="Optional slice start (sec)")
    parser.add_argument("--end", type=float, default=None, help="Optional slice end (sec)")
    parser.add_argument("--models-cache-dir", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="clip_01")
    parser.add_argument(
        "--allow-no-rvc",
        action="store_true",
        help="Allow running without an RVC .pth checkpoint (for dry-run/unit-test only; NOT for real listening eval).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Return exit code 0 if at least 1 core variant succeeds (default requires all 3 variants).",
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
            ace_ref_path=Path(args.ace_ref) if args.ace_ref else None,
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
                "all_three_succeeded": summary["ok"],
                "require_rvc": summary["require_rvc"],
                "out_dir": args.out_dir,
                "succeeded_variants": summary["succeeded_variants"],
                "failed_variants": summary["failed_variants"],
            },
            ensure_ascii=False,
        )
    )
    if not cli_ok:
        print(
            f"[ERROR] M1-03 三路盲听生成失败：成功={summary['succeeded_variants']}，失败={summary['failed_variants']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
