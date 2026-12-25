"""Unified Worker CLI: `python -m worker.cli run --job job.json`.

Used identically by Local subprocess runner, Colab Drive watcher, and AutoDL HTTP server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

from .protocol import JobSpec, make_progress_event, utc_now, write_json_atomic
from .vram_guard import VRAMGuard, get_gpu_memory_gb, recommend_rvc_batch_size, select_device

ProgressCallback = Callable[[str, float, str, str], None]


def _make_emitter(job_id: str, progress_file: Path | None) -> ProgressCallback:
    if progress_file is not None:
        progress_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(stage: str, progress: float, message: str, level: str = "info") -> None:
        event = make_progress_event(
            job_id,
            stage=stage,
            progress=progress,
            message=message,
            level=level,
        )
        line = json.dumps(event, ensure_ascii=False)
        print(line, flush=True)
        if progress_file is not None:
            with progress_file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()

    return emit


def dispatch_pipeline(spec: JobSpec, emit: ProgressCallback) -> dict[str, Any]:
    """Dispatch a JobSpec to its corresponding pipeline implementation."""
    jtype = spec.job_type
    payload = dict(spec.payload)
    if spec.work_dir and "work_dir" not in payload:
        payload["work_dir"] = spec.work_dir
    if spec.models_cache_dir and "models_cache_dir" not in payload:
        payload["models_cache_dir"] = spec.models_cache_dir
    if spec.device and "device" not in payload:
        payload["device"] = spec.device

    if jtype == "echo":
        emit("echo", 50.0, "Running worker contract echo check", "info")
        emit("done", 100.0, "Echo completed", "info")
        return {
            "echo": payload,
            "device": select_device(spec.device),
            "vram_gb": get_gpu_memory_gb(),
        }

    if jtype == "separate":
        from .pipelines.separate import run_separate_pipeline

        return run_separate_pipeline(payload, progress_cb=emit)

    if jtype == "dataset_qc":
        from .pipelines.dataset_qc import run_dataset_qc_pipeline

        return run_dataset_qc_pipeline(payload, progress_cb=emit)

    if jtype == "rvc_train":
        from .pipelines.rvc_core.trainer import run_rvc_train_pipeline

        return run_rvc_train_pipeline(payload, progress_cb=emit)

    if jtype == "rvc_infer":
        from .pipelines.rvc_core.infer import run_rvc_infer_pipeline

        return run_rvc_infer_pipeline(payload, progress_cb=emit)

    if jtype == "transcribe_score":
        from .pipelines.transcribe_score import run_transcribe_score_pipeline

        return run_transcribe_score_pipeline(payload, progress_cb=emit)

    if jtype == "svs_render":
        from .pipelines.svs_render import run_svs_render_pipeline

        return run_svs_render_pipeline(payload, progress_cb=emit)

    if jtype == "auto_mix":
        from .pipelines.auto_mix import run_auto_mix_pipeline

        return run_auto_mix_pipeline(payload, progress_cb=emit)

    if jtype == "v3_diagnose":
        from .pipelines.phrase_diagnostics import run_v3_diagnose_pipeline

        return run_v3_diagnose_pipeline(payload, progress_cb=emit)

    if jtype == "v3_local_refine":
        from .pipelines.auto_refine import run_v3_local_refine_pipeline

        return run_v3_local_refine_pipeline(payload, progress_cb=emit)

    raise ValueError(f"Unknown worker job_type: {jtype}")


def execute_job_file(
    job_path: Path,
    result_path: Path | None = None,
    progress_file: Path | None = None,
) -> dict[str, Any]:
    job_path = Path(job_path).expanduser().resolve()
    raw = json.loads(job_path.read_text(encoding="utf-8"))
    spec = JobSpec.from_dict(raw)

    if result_path is None:
        result_path = job_path.parent / "result.json"
    else:
        result_path = Path(result_path).expanduser().resolve()

    emit = _make_emitter(spec.job_id, progress_file)
    emit("init", 1.0, f"Worker starting job {spec.job_id} ({spec.job_type})", "info")

    if spec.models_cache_dir:
        cache_dir = Path(spec.models_cache_dir).expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("VCA_MODELS_CACHE", str(cache_dir))
        os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
        os.environ.setdefault("TORCH_HOME", str(cache_dir / "torch"))

    if bool(spec.payload.get("offline_mode")):
        os.environ["VCA_OFFLINE_MODE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    try:
        with VRAMGuard(f"job:{spec.job_type}"):
            output = dispatch_pipeline(spec, emit)
        result: dict[str, Any] = {
            "ok": True,
            "job_id": spec.job_id,
            "job_type": spec.job_type,
            "status": "succeeded",
            "output": output,
            "error": "",
            "finished_at": utc_now(),
        }
        emit("done", 100.0, f"Job {spec.job_id} completed successfully", "info")
    except Exception as exc:
        tb = traceback.format_exc()
        emit("failed", 100.0, f"Job {spec.job_id} failed: {exc}", "error")
        err_detail = exc.to_dict() if hasattr(exc, "to_dict") and callable(exc.to_dict) else {}
        result = {
            "ok": False,
            "job_id": spec.job_id,
            "job_type": spec.job_type,
            "status": "failed",
            "output": {},
            "error": str(exc),
            "error_detail": err_detail,
            "traceback": tb,
            "finished_at": utc_now(),
        }

    write_json_atomic(result_path, result)
    return result


def health_info() -> dict[str, Any]:
    vram_gb = get_gpu_memory_gb()
    batch_size, fp16 = recommend_rvc_batch_size(vram_gb)
    return {
        "ok": True,
        "worker_version": "2.0.0",
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "device": select_device("auto"),
        "vram_gb": vram_gb,
        "recommended_rvc_batch_size": batch_size,
        "recommended_fp16": fp16,
    }


def _ensure_venv_bin_on_path() -> None:
    bin_dir = str(Path(sys.executable).resolve().parent)
    cur_path = os.environ.get("PATH", "")
    parts = cur_path.split(os.pathsep) if cur_path else []
    if bin_dir not in parts:
        os.environ["PATH"] = bin_dir + (os.pathsep + cur_path if cur_path else "")


def main(argv: list[str] | None = None) -> int:
    _ensure_venv_bin_on_path()
    parser = argparse.ArgumentParser(prog="worker.cli", description="VCA-Studio V2 Worker CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute a job JSON file")
    run_p.add_argument("--job", required=True, help="Path to job.json")
    run_p.add_argument("--result", default="", help="Path to output result.json")
    run_p.add_argument("--progress-file", default="", help="Optional JSONL progress output file")

    sub.add_parser("health", help="Print worker health and GPU info as JSON")

    dl_p = sub.add_parser("download-models", help="Download RVC v2 (48k) pretrained weights into models_cache")
    dl_p.add_argument("--cache-dir", default="", help="Target models_cache directory")
    dl_p.add_argument("--mirror", default="", help="HuggingFace mirror endpoint (default: https://hf-mirror.com)")
    dl_p.add_argument("--keys", nargs="*", default=None, help="Subset of model keys (f0G48k f0D48k rmvpe contentvec_config contentvec_weights)")
    dl_p.add_argument("--force", action="store_true", help="Force re-download even if files exist")

    serve_p = sub.add_parser("serve", help="Run remote HTTP worker server (for AutoDL)")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=18860)
    serve_p.add_argument("--work-root", default="/root/autodl-tmp/vca_worker")

    args = parser.parse_args(argv)

    if args.command == "health":
        print(json.dumps(health_info(), ensure_ascii=False))
        return 0

    if args.command == "download-models":
        from .pipelines.rvc_core.model_downloader import download_rvc_base_models

        res = download_rvc_base_models(
            args.cache_dir,
            keys=args.keys,
            hf_endpoint=args.mirror,
            force=args.force,
            log_fn=lambda msg: print(msg, flush=True),
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.command == "run":
        result = execute_job_file(
            Path(args.job),
            Path(args.result) if args.result else None,
            Path(args.progress_file) if args.progress_file else None,
        )
        return 0 if result.get("ok") else 1

    if args.command == "serve":
        import uvicorn

        os.environ["VCA_WORKER_ROOT"] = str(Path(args.work_root).expanduser().resolve())
        uvicorn.run("worker.http_server:app", host=args.host, port=args.port, log_level="info")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
