"""Local subprocess compute dispatcher (Windows RTX 2060S / macOS MPS / CPU)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from app import config
from .base import ComputeDispatcher, ProgressCallback, write_json_atomic


class LocalSubprocessDispatcher(ComputeDispatcher):
    """Executes `python -m worker.cli run --job job.json` in a decoupled child process."""

    def __init__(self, node_config: dict[str, Any]) -> None:
        super().__init__(node_config)
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[str]] = {}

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
        job_id = str(job_spec["job_id"])
        work_dir = Path(job_spec.get("work_dir") or (config.JOBS_DIR / job_id)).expanduser().resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        job_file = work_dir / "job.json"
        result_file = work_dir / "result.json"
        progress_file = work_dir / "progress.jsonl"

        spec = dict(job_spec)
        spec["work_dir"] = str(work_dir)
        spec.setdefault("models_cache_dir", str(config.MODELS_CACHE_DIR))
        spec.setdefault("device", str(self.node_config.get("device") or "auto"))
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

        if result_file.is_file():
            return json.loads(result_file.read_text(encoding="utf-8"))

        return {
            "ok": False,
            "job_id": job_id,
            "status": "failed",
            "output": {},
            "error": f"Worker exited with code {rc} without writing result.json",
        }

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            proc = self._procs.get(job_id)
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
