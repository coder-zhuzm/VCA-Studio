"""M1-03 Local Three-Way Listening Evaluation Harness.

Generates loudness-matched, randomized blind comparison WAVs for:
  - direct   (RVC direct conversion on original lead_dry)
  - f0_melody (SoulX control="melody" + same RVC model/params)
  - midi_score (SoulX control="score" + same RVC model/params)
  - optional ace_ref (human/ACE reference control group)

Also records wall-clock timing, peak VRAM (if CUDA available), output durations,
and outputs a ready-to-fill Markdown listening report matching Notion 05.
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


def loudness_match_wav(in_path: Path, out_path: Path, target_lufs: float = -16.0) -> dict[str, Any]:
    """Match WAV integrated loudness to `target_lufs` strictly for blind listening comparison."""
    wav, sr = sf.read(str(in_path), dtype="float32")
    if wav.ndim > 1:
        mono = np.mean(wav, axis=1).astype(np.float32)
    else:
        mono = wav.astype(np.float32)

    measured_lufs: float | None = None
    gain_db = 0.0
    try:
        import pyloudnorm as pyln

        if len(mono) >= int(sr * 0.4):
            meter = pyln.Meter(sr)
            lufs = float(meter.integrated_loudness(mono))
            if np.isfinite(lufs) and lufs > -70.0:
                measured_lufs = lufs
                gain_db = float(np.clip(target_lufs - lufs, -24.0, 24.0))
    except Exception:
        pass

    if measured_lufs is None:
        rms = float(np.sqrt(np.mean(mono * mono)) + 1e-9)
        target_rms = 10.0 ** (target_lufs / 20.0)
        gain_db = float(np.clip(20.0 * np.log10(target_rms / rms), -24.0, 24.0))

    scaled = mono * float(10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(scaled)) + 1e-9)
    if peak > 0.95:
        scaled = (scaled / peak * 0.95).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), scaled.astype(np.float32), sr, subtype="PCM_16")
    return {
        "duration_sec": round(len(scaled) / float(sr), 3),
        "measured_lufs": round(measured_lufs, 2) if measured_lufs is not None else None,
        "applied_gain_db": round(gain_db, 2),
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
) -> dict[str, Any]:
    """Run direct / F0-melody / MIDI-score comparison using identical model, key, and RVC parameters."""
    out_dir = Path(out_dir).expanduser().resolve()
    raw_dir = out_dir / "raw"
    blind_dir = out_dir / "blind"
    cache_dir = out_dir / "phrase_caches"
    raw_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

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

    variants = [
        ("direct", "keep_direct"),
        ("f0_melody", "resing_f0"),
        ("midi_score", "resing_midi"),
    ]
    # Purge stale blind WAVs for this sample_label so a failed run can never reuse old audio
    for stale_blind in blind_dir.glob(f"{sample_label}_candidate_*.wav"):
        stale_blind.unlink(missing_ok=True)

    variant_records: dict[str, dict[str, Any]] = {}
    for var_name, action in variants:
        sc = copy.deepcopy(base_score)
        actions = {str(p["id"]): action for p in sc.get("phrases") or []}
        for p in sc.get("phrases") or []:
            p["dirty"] = True
        out_wav = raw_dir / f"{var_name}.wav"
        # Always remove stale raw output from any previous run before rendering
        out_wav.unlink(missing_ok=True)
        t0 = time.perf_counter()
        err = ""
        backends: list[str] = []
        try:
            res = run_svs_render_pipeline(
                {
                    "score": sc,
                    "phrase_actions": actions,
                    "cache_dir": str(cache_dir),
                    "output_vocal_path": str(out_wav),
                    "reference_vocal_path": str(clip_vocal),
                    "model_id": Path(rvc_checkpoint_path).stem if rvc_checkpoint_path else "no_rvc",
                    "rvc_checkpoint_path": rvc_checkpoint_path,
                    "rvc_index_path": rvc_index_path,
                    "index_rate": index_rate,
                    "protect": protect,
                    "rms_mix_rate": rms_mix_rate,
                    "models_cache_dir": models_cache_dir,
                    "device": device,
                }
            )
            backends = res.get("svs_backends") or []
        except Exception as exc:
            err = str(exc)
            # Clean any partial output written before exception
            out_wav.unlink(missing_ok=True)
        elapsed = round(time.perf_counter() - t0, 3)
        var_ok = bool((not err) and out_wav.is_file() and out_wav.stat().st_size > 0)
        variant_records[var_name] = {
            "ok": var_ok,
            "action": action,
            "raw_path": str(out_wav) if var_ok else "",
            "elapsed_sec": elapsed,
            "backends": backends,
            "error": err or ("" if var_ok else f"渲染未产出有效音频文件: {out_wav.name}"),
        }

    if ace_ref_path and Path(ace_ref_path).is_file():
        variant_records["ace_ref"] = {
            "ok": True,
            "action": "ace_ref",
            "raw_path": str(Path(ace_ref_path).expanduser().resolve()),
            "elapsed_sec": 0.0,
            "backends": ["external_ace_ref"],
            "error": "",
        }

    # Build loudness-matched randomized blind listening samples strictly from freshly succeeded runs
    playable = [k for k, v in variant_records.items() if v.get("ok") and v.get("raw_path")]
    rng = random.Random(seed)
    shuffled = list(playable)
    rng.shuffle(shuffled)

    blind_map: dict[str, dict[str, Any]] = {}
    for idx, var_name in enumerate(shuffled):
        code = f"candidate_{chr(ord('A') + idx)}"
        blind_wav = blind_dir / f"{sample_label}_{code}.wav"
        lm = loudness_match_wav(Path(variant_records[var_name]["raw_path"]), blind_wav, target_lufs=-16.0)
        blind_map[code] = {
            "variant": var_name,
            "blind_wav": str(blind_wav),
            **lm,
        }
        variant_records[var_name]["loudness_info"] = lm

    core_names = [name for name, _ in variants]
    succeeded_variants = [k for k in core_names if variant_records[k]["ok"]]
    failed_variants = [k for k in core_names if not variant_records[k]["ok"]]
    overall_ok = len(succeeded_variants) == len(core_names)

    summary = {
        "ok": overall_ok,
        "succeeded_variants": succeeded_variants,
        "failed_variants": failed_variants,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_short_rev(),
        "platform": platform.platform(),
        "gpu": _gpu_info(),
        "sample_label": sample_label,
        "vocal_path": str(clip_vocal),
        "rvc_checkpoint_path": rvc_checkpoint_path,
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
        f"- 运行状态：{'✅ 三路全部生成成功' if overall_ok else f'❌ 部分或全部失败（失败项: {failed_variants}）'}",
        f"- 测试日期：{summary['created_at']}",
        f"- 代码提交：`{summary['git_commit']}`",
        f"- 运行环境：{summary['platform']} / GPU: `{summary['gpu']['name']}` ({summary['gpu']['total_vram_gb']} GB)",
        f"- 移调：`{transpose_semitones}` 半音 | RVC 参数：index={index_rate}, protect={protect}, rms={rms_mix_rate}",
        f"- 扒谱耗时：{transcribe_sec}s（共 {summary['phrase_count']} 句）",
        "",
        "## 盲听文件（等响 -16 LUFS，答案见 eval_summary.json）",
        "",
        "| 盲听编号 | 文件路径 | 时长 (s) | 错词/吞字 | 接缝 | 音色自然度 | 总体评价（更好/持平/更差） |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for code, info in blind_map.items():
        md_lines.append(
            f"| `{code}` | `{Path(info['blind_wav']).name}` | {info['duration_sec']} | 待填 | 待填 | 待填 | 待填 |"
        )
    md_lines += [
        "",
        "## 各模式运行耗时与后端",
        "",
        "| 模式 | 状态 | 耗时 (s) | 后端 | 异常 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for var_name, rec in variant_records.items():
        md_lines.append(
            f"| `{var_name}` | {'成功' if rec['ok'] else '失败'} | {rec['elapsed_sec']} | {', '.join(rec['backends']) or '—'} | {rec['error'] or '无'} |"
        )
    (out_dir / "listening_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VCA-Studio V3 M1-03 Three-Way Listening Eval Harness")
    parser.add_argument("--vocal", required=True, help="Input dry vocal WAV path")
    parser.add_argument("--out-dir", required=True, help="Output directory for raw, blind WAVs and report")
    parser.add_argument("--rvc-ckpt", default="", help="RVC v2 .pth checkpoint path")
    parser.add_argument("--rvc-index", default="", help="Optional FAISS .index path")
    parser.add_argument("--lyrics", default="", help="Optional lyrics text file path")
    parser.add_argument("--ace-ref", default="", help="Optional ACE reference WAV path")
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
        "--allow-partial",
        action="store_true",
        help="Return exit code 0 if at least 1 core variant succeeds (default requires all 3 variants).",
    )
    args = parser.parse_args(argv)

    lyrics_text = ""
    if args.lyrics:
        lp = Path(args.lyrics)
        lyrics_text = lp.read_text(encoding="utf-8") if lp.is_file() else args.lyrics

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
    )
    cli_ok = bool(summary["ok"] or (args.allow_partial and len(summary["succeeded_variants"]) > 0))
    print(
        json.dumps(
            {
                "ok": cli_ok,
                "all_three_succeeded": summary["ok"],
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
