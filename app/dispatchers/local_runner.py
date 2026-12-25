"""Local subprocess compute dispatcher (Windows RTX 2060S / macOS MPS / CPU)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from app import config
from .base import ComputeDispatcher, ProgressCallback, write_json_atomic


# Process-wide single-GPU execution gate shared by V2 jobs, V3 cover queue, and V3 manual resing.
# Guarantees at most one local heavy worker process occupies the 8 GB GPU at any moment.
_LOCAL_EXEC_COND = threading.Condition()
_LOCAL_EXEC_OWNER: str | None = None


def get_local_execution_owner() -> str | None:
    """Return the job_id currently holding the local GPU execution slot (or None if idle)."""
    with _LOCAL_EXEC_COND:
        return _LOCAL_EXEC_OWNER


def _safe_file_token(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "")).strip("._-")
    return cleaned[:48] or "job"


class LocalSubprocessDispatcher(ComputeDispatcher):
    """Executes `python -m worker.cli run --job job.json` in a decoupled child process."""

    def __init__(self, node_config: dict[str, Any]) -> None:
        super().__init__(node_config)
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._cancelled_ids: set[str] = set()

    def _python_exe(self) -> str:
        configured = str(self.node_config.get("python_executable") or "").strip()
        if configured and Path(configured).expanduser().is_file():
            return str(Path(configured).expanduser().resolve())
        return sys.executable

    def _repo_root(self) -> Path:
        configured = str(self.node_config.get("repo_root") or "").strip()
        if configured:
            return Path(configured).expanduser().resolve()
        return config.ROOT_DIR

    def submit(
        self,
        job_spec: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        global _LOCAL_EXEC_OWNER

        job_id = str(job_spec["job_id"])
        work_dir = Path(job_spec.get("work_dir") or (config.JOBS_DIR / job_id)).expanduser().resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        run_tag = f"{_safe_file_token(job_id)}_{uuid.uuid4().hex[:8]}"
        job_file = work_dir / f"job_{run_tag}.json"
        result_file = work_dir / f"result_{run_tag}.json"
        progress_file = work_dir / f"progress_{run_tag}.jsonl"

        spec = dict(job_spec)
        spec["work_dir"] = str(work_dir)
        spec.setdefault("models_cache_dir", str(config.MODELS_CACHE_DIR))
        spec.setdefault("device", str(self.node_config.get("device") or "auto"))

        # Acquire global local GPU slot (prevents V2 / V3 queue / V3 manual resing VRAM contention)
        notified_waiting = False
        with _LOCAL_EXEC_COND:
            while _LOCAL_EXEC_OWNER is not None:
                with self._lock:
                    if job_id in self._cancelled_ids:
                        return {
                            "ok": False,
                            "job_id": job_id,
                            "status": "cancelled",
                            "output": {},
                            "error": "任务在等待本机显卡队列时已取消",
                        }
                if not notified_waiting and progress_cb is not None:
                    progress_cb(
                        "waiting_gpu",
                        0.0,
                        f"等待本机显卡空闲（当前执行中: {_LOCAL_EXEC_OWNER}）...",
                        "info",
                    )
                    notified_waiting = True
                _LOCAL_EXEC_COND.wait(timeout=0.2)

            with self._lock:
                if job_id in self._cancelled_ids:
                    return {
                        "ok": False,
                        "job_id": job_id,
                        "status": "cancelled",
                        "output": {},
                        "error": "任务已取消",
                    }
            _LOCAL_EXEC_OWNER = job_id

        try:
            # Ensure no pre-existing result file can ever be misread on crash/retry
            result_file.unlink(missing_ok=True)
            write_json_atomic(job_file, spec)

            cmd = [
                self._python_exe(),
                "-m",
                "worker.cli",
                "run",
                "--job",
                str(job_file),
                "--result",
                str(result_file),
                "--progress-file",
                str(progress_file),
            ]

            env = config.utf8_env({"PYTHONPATH": str(self._repo_root())})
            proc = subprocess.Popen(
                cmd,
                cwd=str(self._repo_root()),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                **config.subprocess_no_window(),
            )
            with self._lock:
                self._procs[job_id] = proc

            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        evt = json.loads(line)
                        if evt.get("type") == "progress" and progress_cb is not None:
                            progress_cb(
                                str(evt.get("stage") or "running"),
                                float(evt.get("progress") or 0.0),
                                str(evt.get("message") or ""),
                                str(evt.get("level") or "info"),
                            )
                            continue
                    except json.JSONDecodeError:
                        pass
                    if progress_cb is not None:
                        progress_cb("running", 0.0, line, "info")

                rc = proc.wait()
            finally:
                with self._lock:
                    self._procs.pop(job_id, None)

            if not result_file.is_file():
                return {
                    "ok": False,
                    "job_id": job_id,
                    "status": "failed",
                    "output": {},
                    "exit_code": int(rc),
                    "error": f"Worker exited with code {rc} without writing {result_file.name}",
                }

            try:
                parsed = json.loads(result_file.read_text(encoding="utf-8"))
            except Exception as exc:
                return {
                    "ok": False,
                    "job_id": job_id,
                    "status": "failed",
                    "output": {},
                    "exit_code": int(rc),
                    "error": f"Worker result file corrupted ({result_file.name}, rc={rc}): {exc}",
                }

            if not isinstance(parsed, dict):
                return {
                    "ok": False,
                    "job_id": job_id,
                    "status": "failed",
                    "output": {},
                    "exit_code": int(rc),
                    "error": f"Worker result payload is not a JSON object (rc={rc})",
                }

            result_job_id = str(parsed.get("job_id") or "")
            if result_job_id != job_id:
                return {
                    "ok": False,
                    "job_id": job_id,
                    "status": "failed",
                    "output": {},
                    "exit_code": int(rc),
                    "error": f"Worker result job_id mismatch: expected {job_id!r}, got {result_job_id!r} (rc={rc})",
                }

            if rc != 0:
                err_msg = str(parsed.get("error") or "").strip()
                if not err_msg:
                    err_msg = f"Worker exited with non-zero code {rc}"
                elif parsed.get("ok"):
                    err_msg = f"Worker exited with non-zero code {rc} despite ok=True ({err_msg})"
                parsed = {
                    **parsed,
                    "ok": False,
                    "status": "failed",
                    "exit_code": int(rc),
                    "error": err_msg,
                }
                return parsed

            parsed["exit_code"] = int(rc)
            return parsed
        finally:
            with _LOCAL_EXEC_COND:
                if _LOCAL_EXEC_OWNER == job_id:
                    _LOCAL_EXEC_OWNER = None
                _LOCAL_EXEC_COND.notify_all()

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            self._cancelled_ids.add(job_id)
            proc = self._procs.get(job_id)
        with _LOCAL_EXEC_COND:
            _LOCAL_EXEC_COND.notify_all()
        if proc is None:
            return False
        if proc.poll() is None:
            if sys.platform == "win32":
                # Terminate entire process tree on Windows so SoulX/SOME/SOFA grandchild processes exit cleanly
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True,
                        timeout=8,
                        **config.subprocess_no_window(),
                    )
                except Exception:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        return True

    def health_check(self) -> dict[str, Any]:
        cmd = [self._python_exe(), "-m", "worker.cli", "health"]
        env = config.utf8_env({"PYTHONPATH": str(self._repo_root())})
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self._repo_root()),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=20,
                **config.subprocess_no_window(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip().splitlines()[-1])
                data["node_type"] = "local"
                return data
            return {
                "ok": False,
                "node_type": "local",
                "error": proc.stderr.strip() or f"Exit code {proc.returncode}",
            }
        except Exception as exc:
            return {"ok": False, "node_type": "local", "error": str(exc)}
