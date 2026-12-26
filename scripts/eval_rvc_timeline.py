"""Local V3.1.2 timeline evaluation. No network, synthetic replacement, or writes to projects."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import sys
import time
import threading

import numpy as np
import soundfile as sf

HOP = 0.010
SCHEMA = "vca-rvc-timeline-run/1"
ROOT = Path(__file__).resolve().parents[1]
F0 = {"rmvpe_cpu", "rmvpe_cuda", "rmvpe_torchscript"}
FEATURES = {"contentvec_cpu", "contentvec_cuda", "contentvec_torchscript"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_window(path, start=0.0, length=None):
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        offset = round(start * rate)
        n = f.frames - offset if length is None else round((start + length) * rate) - offset
        if offset < 0 or n <= 0 or offset + n > f.frames:
            raise ValueError(f"Window outside input: {start:g}s, {length}s")
        f.seek(offset)
        x = f.read(n, dtype="float32", always_2d=True)
    if len(x) != n or not np.isfinite(x).all():
        raise ValueError("Invalid PCM data")
    return x, rate


def profile(path, start=0.0, length=None):
    """Native-rate channel power, not average of channels. 1s blocks limit memory."""
    env = []
    zeros = 0
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        first = round(start * sr)
        frames = f.frames - first if length is None else round((start + length) * sr) - first
        if first < 0 or frames <= 0 or first + frames > f.frames or sr < 100:
            raise ValueError("Invalid profile range/sample rate")
        f.seek(first)
        for pos in range(0, frames, sr):
            n = min(sr, frames - pos)
            x = f.read(n, dtype="float64", always_2d=True)
            if len(x) != n or not np.isfinite(x).all():
                raise ValueError("Invalid PCM data")
            nz = np.flatnonzero(np.any(x != 0, axis=1))
            zeros = n - 1 - int(nz[-1]) if nz.size else zeros + n
            # Round native sample boundaries, never accumulate hop-size rounding errors.
            bounds = np.rint(np.arange(101) * sr / 100).astype(int)
            bounds = np.append(bounds[bounds < n], n)
            power = np.mean(x * x, axis=1)
            env.extend(np.sqrt(np.add.reduceat(power, bounds[:-1]) / np.diff(bounds)))
    return np.array(env), dict(
        sr=sr,
        frames=frames,
        seconds=frames / sr,
        trailing_zero_frames=zeros,
        trailing_zero_ms=round(1000 * zeros / sr, 4),
    )


def _corr(x, y):
    if len(x) < 10:
        return None
    x, y = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / norm, -1, 1)) if norm > 1e-12 else None


def _times(mask, origin):
    changes = np.diff(np.r_[0, mask.astype(int), 0])
    return [
        [round(origin + a * HOP, 3), round(origin + b * HOP, 3)]
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
    ]


def _atten(x, y, origin, gate_db, loss_db):
    db = lambda a: 20 * np.log10(np.maximum(a, 1e-9))
    active = db(x) > gate_db
    if not active.any():
        return {"active_frames": 0, "attenuated_frames": None, "gain_db": None, "intervals_s": []}
    delta = db(y) - db(x)
    gain = float(np.median(delta[active]))
    bad = active & (delta < gain - loss_db)
    return {
        "active_frames": int(active.sum()),
        "attenuated_frames": int(bad.sum()),
        "gain_db": round(gain, 3),
        "intervals_s": _times(bad, origin),
    }


def compare_env(ref, other, origin, gate_db, loss_db):
    """Use the same interior for every lag to prevent shortened-edge 'wins'."""
    rows = []
    for start in range(0, min(len(ref), len(other)), 3000):
        stop = min(start + 3000, len(ref), len(other))
        width = min(25, (stop - start) // 8)
        a, b = start + width, stop - width
        lags = range(-width, width + 1)
        scores = [(lag, _corr(ref[a:b], other[a + lag : b + lag])) for lag in lags]
        scores = [(lag, c) for lag, c in scores if c is not None]
        best, corr = max(scores, key=lambda pair: pair[1]) if scores else (0, None)
        runner = max((c for lag, c in scores if abs(lag - best) >= 3), default=-1)
        # Reject silence, periodic/flat ambiguous envelopes and matches at search limit.
        usable = (
            width >= 3
            and corr is not None
            and corr >= 0.5
            and abs(best) < width
            and corr - runner >= 0.02
            and np.count_nonzero(ref[a:b] > 1e-4) >= 20
        )
        # Use *identical* pairs of reference frames for raw and aligned attenuation.
        lo = max(start, -best) if usable else start
        hi = min(stop, len(other) - best) if usable else stop
        x = ref[lo:hi]
        t = origin + lo * HOP
        rows.append(
            dict(
                start_s=round(origin + start * HOP, 3),
                end_s=round(origin + stop * HOP, 3),
                lag_ms=best * 10 if usable else None,
                alignment="usable" if usable else "ambiguous",
                correlation_raw=_corr(x, other[lo:hi]),
                correlation_best=corr,
                distinct_peak_margin=None if corr is None else round(corr - runner, 4),
                raw=_atten(x, other[lo:hi], t, gate_db, loss_db),
                aligned=_atten(x, other[lo + best : hi + best], t, gate_db, loss_db) if usable else None,
            )
        )
    return rows


def check_chain(record):
    if (
        record.get("synth_backend") != "rvc_v2_nsf_hifigan"
        or record.get("feature_backend") not in FEATURES
        or record.get("f0_backend") not in F0
    ):
        raise ValueError("Non-production or unknown inference chain; no acceptance result")


def render(args, dest):
    """Write a new artifact only. Never use rendered audio from a previous run."""
    if os.environ.get("VCA_ALLOW_TEST_FALLBACK", "").strip().lower() in {"1", "true", "yes"}:
        raise ValueError("Disable VCA_ALLOW_TEST_FALLBACK before a real inference run")
    if (
        args.start < 0
        or args.index_rate > 1
        or args.index_rate < 0
        or (args.index_rate > 0 and not args.index)
    ):
        raise ValueError("Use a real --index or explicitly select --index-rate 0")
    sys.path.insert(0, str(ROOT))
    import torch
    from worker.pipelines.rvc_core.infer import run_rvc_infer_pipeline

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU substitution")
    source = Path(args.dry).resolve(strict=True)
    offset = args.start
    src_sha = digest(source)
    input_path = source
    if offset or args.duration is not None:
        samples, sr = read_window(source, offset, args.duration)
        input_path = dest / "input_segment.wav"
        sf.write(input_path, samples, sr, subtype="FLOAT")
    wav = dest / "output.wav"
    payload = dict(
        input_path=str(input_path),
        output_path=str(wav),
        sample_rate=args.sample_rate,
        checkpoint_path=str(Path(args.model).resolve(strict=True)),
        index_path=str(Path(args.index).resolve(strict=True)) if args.index else "",
        index_rate=args.index_rate,
        models_cache_dir=str(Path(args.cache).resolve(strict=True)),
        f0_up_key=args.transpose,
        protect=args.protect,
        filter_radius=args.filter_radius,
        rms_mix_rate=args.rms_mix,
        device=args.device,
    )
    # The pipeline's allocator peak covers the synth stage only. Sample total device usage
    # across all stages as a second, lower-bound measurement (includes other processes).
    used_peak_gib = None
    stop = threading.Event()

    def sample_device():
        nonlocal used_peak_gib
        try:
            while True:
                free, total = torch.cuda.mem_get_info(0)
                used_peak_gib = max(used_peak_gib or 0, (total - free) / 1024**3)
                if stop.wait(0.1):
                    break
        except RuntimeError:
            pass

    sampler = threading.Thread(target=sample_device, daemon=True) if args.device == "cuda" else None
    if sampler:
        sampler.start()
    try:
        t0 = time.perf_counter()
        result = run_rvc_infer_pipeline(payload)
        elapsed = time.perf_counter() - t0
    finally:
        stop.set()
        if sampler:
            sampler.join()
    check_chain(result)
    if (args.index_rate > 0 and not result.get("faiss", {}).get("applied")) or result["rvc_device"].split(
        ":"
    )[0] != args.device:
        raise ValueError("Requested device/index did not run")
    if src_sha != digest(source) or not wav.is_file():
        raise RuntimeError("Input changed or expected output missing")
    receipt = {
        k: result.get(k)
        for k in [
            "synth_backend",
            "feature_backend",
            "f0_backend",
            "rvc_precision",
            "rvc_device",
            "timeline",
            "params",
            "peak_vram_gb",
        ]
    }
    receipt.update(
        schema=SCHEMA,
        ok=True,
        input_sha256=src_sha,
        input_start_s=offset,
        input_duration_s=sf.info(input_path).duration,
        output_sha256=digest(wav),
        checkpoint_sha256=digest(payload["checkpoint_path"]),
        index_sha256=digest(payload["index_path"]) if args.index else None,
        model_elapsed_s=round(elapsed, 3),
        sampled_peak_device_used_gib=used_peak_gib,
        gpu_name=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
    )
    write_json(dest / "run.json", receipt)


def evidence(wav, dry_sha, start, duration, specified):
    path = Path(specified) if specified else Path(wav).with_name("run.json")
    if Path(wav).with_name("failure.json").exists():
        raise ValueError("Audio is in a failed run directory")
    if not path.exists() and not specified:
        return {
            "provenance": "external_audio_only",
            "feature_backend": None,
            "f0_backend": None,
            "timeline": None,
            "model_elapsed_s": None,
            "peak_vram_gb": None,
        }
    rec = json.loads(path.read_text(encoding="utf-8"))
    check_chain(rec)
    if (
        rec.get("schema") != SCHEMA
        or rec.get("ok") is not True
        or rec.get("output_sha256") != digest(wav)
        or rec.get("input_sha256") != dry_sha
        or abs(float(rec["input_start_s"]) - start) > 1e-6
        or abs(float(rec["input_duration_s"]) - duration) > 0.001
    ):
        raise ValueError("Inference evidence does not match the source/segment/output")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("checkpoint_sha256")))
        or not isinstance(rec.get("params"), dict)
        or not rec.get("rvc_precision")
        or not rec.get("rvc_device")
        or not isinstance(rec.get("model_elapsed_s"), (float, int))
        or not math.isfinite(rec["model_elapsed_s"])
        or rec["model_elapsed_s"] <= 0
    ):
        raise ValueError("Missing model/parameter/timing evidence")
    return {**rec, "provenance": "file_bound_local_run"}


def clips(dest, windows, variants):
    # One constant gain per file, common attainable LUFS; never limit or mask a dropout.
    import pyloudnorm as pyln

    outputs = []
    for i, spec in enumerate(windows):
        first, last = map(float, spec.split(":"))
        if first < 0 or last - first < 0.4:
            raise ValueError("A clip must span at least 0.4s")
        stems = []
        for name, (path, origin, duration) in variants.items():
            if name == "short" and (first < origin or last > origin + duration + 1e-6):
                continue
            x, sr = read_window(path, first - origin, last - first)
            x = x.mean(axis=1)
            loud = float(pyln.Meter(sr).integrated_loudness(x))
            if not math.isfinite(loud):
                raise ValueError(f"Cannot loudness-match a silent clip: {name}")
            stems.append((name, x, sr, loud))
        target = min(
            [-23.0] + [loud - 1.0 - 20 * math.log10(float(np.max(np.abs(x)))) for _, x, _, loud in stems]
        )
        for name, x, sr, loud in stems:
            y = x * 10 ** ((target - loud) / 20)
            filename = f"clip_{i + 1:02d}_{name}.wav"
            sf.write(dest / filename, y, sr, subtype="FLOAT")
            outputs.append(
                dict(file=filename, start_s=first, end_s=last, target_lufs=target, gain_db=target - loud)
            )
    return outputs


def compare(args, dest):
    if args.loss_db <= 0 or not math.isfinite(args.loss_db) or not math.isfinite(args.gate_db):
        raise ValueError("Invalid attenuation thresholds")
    dry_env, dry_info = profile(args.dry)
    full_dur = dry_info["seconds"]
    dry_sha = digest(args.dry)
    variants = {"dry": (args.dry, 0.0, full_dur)}
    report = dict(
        ok=True,
        dry=dry_info,
        lag_sign="positive = output later than dry",
        hop_ms=10,
        active_dry_threshold_dbfs=args.gate_db,
        extra_loss_db=args.loss_db,
        variants={},
        human_listening="not_assessed",
    )
    for name in ["before", "after", "short", "replay"]:
        path = getattr(args, name)
        if not path:
            continue
        env, info = profile(path)
        start = args.short_start if name == "short" else 0.0
        if start is None or start < 0:
            raise ValueError("Specify the short clip's source offset (--short-start seconds)")
        if name == "short":
            duration = min(info["seconds"], full_dur - start)
            if duration <= 0 or abs(duration - info["seconds"]) > 0.001:
                raise ValueError("Short reference extends outside source")
            ref, _ = profile(args.dry, start, duration)
        else:
            duration, ref = full_dur, dry_env
            if abs(info["seconds"] - duration) > max(1.0, 0.01 * duration):
                raise ValueError(f"Not a full-length comparison: {name}")
        item = dict(
            audio=info,
            duration_delta_ms=round((info["seconds"] - duration) * 1000, 3),
            windows=compare_env(ref, env, start, args.gate_db, args.loss_db),
        )
        if name != "replay":
            item["run"] = evidence(path, dry_sha, start, duration, getattr(args, name + "_run"))
            if (
                args.require_runs
                and name in {"after", "short"}
                and item["run"]["provenance"] != "file_bound_local_run"
            ):
                raise ValueError(f"Verified --{name}-run required for acceptance inputs")
        report["variants"][name] = item
        variants[name] = path, start, info["seconds"]
        if name == "short":
            for label in ["before", "after"]:
                available = variants[label][2] - start
                if available <= 0:
                    item[label + "_same_window"] = []
                    continue
                snippet, _ = profile(variants[label][0], start, min(available, duration))
                item[label + "_same_window"] = compare_env(ref, snippet, start, args.gate_db, args.loss_db)
    report["mode"] = "file_bound_comparison" if args.require_runs else "audio_diagnostics"
    if args.require_runs and not args.short:
        raise ValueError("Acceptance requires the short independently rendered control")
    if args.require_runs:
        a, b = (report["variants"][k]["run"] for k in ("after", "short"))
        for field in (
            "checkpoint_sha256",
            "index_sha256",
            "params",
            "feature_backend",
            "f0_backend",
            "rvc_precision",
            "rvc_device",
        ):
            if a.get(field) != b.get(field):
                raise ValueError(f"Full/short control mismatch: {field}")
    if args.clip:
        report["listening_clips"] = clips(dest, args.clip, variants)
    lines = [
        "# RVC 时间轴离线评估",
        "",
        "正偏移表示输出晚于干声；负值表示提前。NA 表示不可判定，不是零。",
        "10 ms 帧的相对衰减不是哑音率；不以本报告代替听测或商业音质验收。",
        "",
        "|版本|区间(s)|偏移(ms)|校准前/最佳相关度|异常帧(前/后)|",
        "|---|---|---:|---|---|",
    ]
    for name, item in report["variants"].items():
        sets = {name: item["windows"]}
        if name == "short":
            sets.update({k: item[k + "_same_window"] for k in ("before", "after")})
        for label, rows in sets.items():
            for row in rows:
                fmt = lambda v: "NA" if v is None else f"{v:.3f}"
                aligned = row["aligned"] or {}
                lines.append(
                    f"|{label}|{row['start_s']:.2f}–{row['end_s']:.2f}|{row['lag_ms'] if row['lag_ms'] is not None else 'NA'}|"
                    f"{fmt(row['correlation_raw'])} / {fmt(row['correlation_best'])}|"
                    f"{row['raw']['attenuated_frames']} / {aligned.get('attenuated_frames', 'NA')}|"
                )
    lines += ["", "逐段异常时间戳、未覆盖时长、末尾零采样、推理后端和耗时详见 report.json。"]
    (dest / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(dest / "report.json", report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser(
        "render", help="Real offline inference with original task parameters and trusted local checkpoint"
    )
    for arg in ["dry", "model", "cache"]:
        r.add_argument("--" + arg, required=True)
    r.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    r.add_argument("--index")
    for key, kind, default in [
        ("start", float, 0.0),
        ("duration", float, None),
        ("index-rate", float, 0.7),
        ("sample-rate", int, 48000),
        ("transpose", float, 0.0),
        ("protect", float, 0.33),
        ("rms-mix", float, 0.8),
        ("filter-radius", int, 3),
    ]:
        r.add_argument("--" + key, type=kind, default=default)
    c = sub.add_parser(
        "compare", help="Measure local WAVs; legacy WAV alone has unknown inference provenance"
    )
    for arg in ["dry", "before", "after", "short", "replay", "before-run", "after-run", "short-run"]:
        c.add_argument("--" + arg, required=arg in {"dry", "before", "after"})
    c.add_argument("--short-start", type=float)
    c.add_argument("--gate-db", type=float, default=-25.0)
    c.add_argument("--loss-db", type=float, default=12.0)
    c.add_argument(
        "--require-runs",
        action="store_true",
        help="Require bound real-inference receipts for after and short outputs",
    )
    c.add_argument("--clip", action="append", metavar="START:END")
    for x in (r, c):
        x.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args(argv)
    try:
        args.out_dir.mkdir(parents=True, exist_ok=False)
    except OSError as e:
        print(f"Cannot create a fresh output directory: {e}", file=sys.stderr)
        return 2
    try:
        (render if args.command == "render" else compare)(args, args.out_dir)
    except Exception as e:
        write_json(args.out_dir / "failure.json", dict(ok=False, error=str(e)))
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
