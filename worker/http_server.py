"""Lightweight FastAPI HTTP server for remote AutoDL worker nodes.

Listens on localhost/private port (reached by local app via SSH port forwarding).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .cli import health_info
from .protocol import utc_now, write_json_atomic

app = FastAPI(title="VCA-Studio V2 Remote Worker", version="2.0.0")


def _work_root() -> Path:
    root = Path(os.environ.get("VCA_WORKER_ROOT") or (Path.home() / ".vca_worker")).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


class RemoteJobRequest(BaseModel):
    job_id: str
    job_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    work_dir: str = ""
    models_cache_dir: str = ""
    device: str = "auto"


class _JobProcessRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._states: dict[str, dict[str, Any]] = {}

    def start(self, req: RemoteJobRequest) -> dict[str, Any]:
        job_dir = _work_root() / "jobs" / req.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        job_file = job_dir / "job.json"
        result_file = job_dir / "result.json"
        progress_file = job_dir / "progress.jsonl"

        spec = req.model_dump()
        if not spec["work_dir"]:
            spec["work_dir"] = str(job_dir / "work")
        Path(spec["work_dir"]).mkdir(parents=True, exist_ok=True)
        write_json_atomic(job_file, spec)

        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "worker.cli",
                "run",
                "--job",
                str(job_file),
                "--result",
                str(result_file),
                "--progress-file",
                str(progress_file),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            text=True,
        )
        state = {
            "job_id": req.job_id,
            "job_type": req.job_type,
            "status": "running",
            "job_dir": str(job_dir),
            "result_file": str(result_file),
            "progress_file": str(progress_file),
            "started_at": utc_now(),
        }
        with self._lock:
            self._procs[req.job_id] = proc
            self._states[req.job_id] = state
        return state

    def status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._states.get(job_id)
            proc = self._procs.get(job_id)
        if state is None:
            job_dir = _work_root() / "jobs" / job_id
            if not job_dir.exists():
                raise KeyError(job_id)
            state = {
                "job_id": job_id,
                "status": "unknown",
                "result_file": str(job_dir / "result.json"),
                "progress_file": str(job_dir / "progress.jsonl"),
            }
        events: list[dict[str, Any]] = []
        pfile = Path(state["progress_file"])
        if pfile.is_file():
            for line in pfile.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        rfile = Path(state["result_file"])
        result: dict[str, Any] | None = None
        if rfile.is_file():
            try:
                result = json.loads(rfile.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result = None

        status_str = state["status"]
        if result is not None:
            status_str = "succeeded" if result.get("ok") else "failed"
        elif proc is not None:
            rc = proc.poll()
            if rc is not None and status_str == "running":
                status_str = "succeeded" if rc == 0 else "failed"

        return {
            "job_id": job_id,
            "status": status_str,
            "events": events[-100:],
            "result": result,
        }

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            proc = self._procs.get(job_id)
            state = self._states.get(job_id)
        if proc is None:
            return False
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if state is not None:
            state["status"] = "cancelled"
        return True

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for proc in self._procs.values() if proc.poll() is None)


_REGISTRY = _JobProcessRegistry()


@app.get("/health")
def get_health() -> dict[str, Any]:
    info = health_info()
    info["active_jobs"] = _REGISTRY.active_count()
    info["work_root"] = str(_work_root())
    return info


@app.post("/jobs")
def submit_job(req: RemoteJobRequest) -> dict[str, Any]:
    return _REGISTRY.start(req)


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    try:
        return _REGISTRY.status(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    cancelled = _REGISTRY.cancel(job_id)
    return {"ok": cancelled, "job_id": job_id}


@app.post("/files/upload")
async def upload_file(
    rel_path: str = Query(..., description="Relative path under worker root"),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    root = _work_root()
    target = (root / rel_path).resolve()
    if not str(target).startswith(str(root)):
        raise HTTPException(status_code=400, detail="Invalid path traversal")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    return {"ok": True, "path": str(target), "size": target.stat().st_size}


@app.get("/files/download")
def download_file(path: str = Query(...)) -> FileResponse:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path=str(target), filename=target.name)
