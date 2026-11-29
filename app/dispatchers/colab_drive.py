"""Google Colab Drive dropbox dispatcher (Red Line #2 compliant: NO tunneling!).

Communicates strictly via a synced Google Drive directory containing:
  - jobs_inbox/<job_id>/job.json (+ input files)
  - jobs_progress/<job_id>.jsonl
  - jobs_outbox/<job_id>/result.json (+ output files)
  - models_cache/
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from .base import ComputeDispatcher, ProgressCallback, write_json_atomic


class ColabDriveDispatcher(ComputeDispatcher):
    """Drive-based asynchronous dropbox dispatcher for Google Colab L4 workers."""

    def __init__(self, node_config: dict[str, Any]) -> None:
        super().__init__(node_config)
        self._cancelled: set[str] = set()

    def _drive_root(self) -> Path:
        raw = str(self.node_config.get("drive_root") or "").strip()
        if not raw:
            raise ValueError("Colab Drive 节点缺少 drive_root（本地同步目录路径）。")
        return Path(raw).expanduser().resolve()

    def _dirs(self) -> dict[str, Path]:
        root = self._drive_root()
        dirs = {
            "root": root,
            "inbox": root / "jobs_inbox",
            "outbox": root / "jobs_outbox",
            "progress": root / "jobs_progress",
            "models_cache": root / "models_cache",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    def _stage_inputs(self, payload: dict[str, Any], stage_dir: Path) -> dict[str, Any]:
        """Copy local input files into the Drive inbox folder and rewrite to relative paths."""
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged = dict(payload)
        for key, val in list(staged.items()):
            if isinstance(val, str) and key.endswith("_path") and val:
                src = Path(val).expanduser()
                if src.is_file():
                    dst = stage_dir / src.name
                    shutil.copy2(src, dst)
                    staged[key] = f"inputs/{src.name}"
            elif key == "files" and isinstance(val, list):
                new_files = []
                for idx, item in enumerate(val):
                    if isinstance(item, dict) and item.get("path"):
                        src = Path(str(item["path"])).expanduser()
                        if src.is_file():
                            rel_name = f"{idx:03d}_{src.name}"
                            shutil.copy2(src, stage_dir / rel_name)
                            new_item = dict(item)
                            new_item["path"] = f"inputs/{rel_name}"
                            new_files.append(new_item)
                            continue
                    new_files.append(item)
                staged[key] = new_files
        return staged

    def _collect_outputs(self, outbox_job_dir: Path, output: dict[str, Any], local_work_dir: Path) -> dict[str, Any]:
        local_work_dir.mkdir(parents=True, exist_ok=True)
        collected = dict(output)
        for key, val in list(collected.items()):
            if isinstance(val, str) and (key.endswith("_path") or key.endswith("_wav") or key.endswith("_file")):
                cand = outbox_job_dir / val if not Path(val).is_absolute() else Path(val)
                if cand.is_file():
                    dst = local_work_dir / cand.name
                    if cand.resolve() != dst.resolve():
                        shutil.copy2(cand, dst)
                    collected[key] = str(dst)
            elif isinstance(val, dict):
                sub: dict[str, Any] = {}
                for sk, sv in val.items():
                    if isinstance(sv, str):
                        cand = outbox_job_dir / sv if not Path(sv).is_absolute() else Path(sv)
                        if cand.is_file():
                            dst = local_work_dir / cand.name
                            if cand.resolve() != dst.resolve():
                                shutil.copy2(cand, dst)
                            sub[sk] = str(dst)
                            continue
                    sub[sk] = sv
                collected[key] = sub
        return collected

    def submit(
        self,
        job_spec: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        dirs = self._dirs()
        job_id = str(job_spec["job_id"])
        local_work_dir = Path(job_spec.get("work_dir") or ".").expanduser().resolve()
        poll_interval = float(self.node_config.get("poll_interval_sec") or 1.5)
        timeout_sec = float(self.node_config.get("timeout_sec") or 7200.0)

        inbox_job_dir = dirs["inbox"] / job_id
        outbox_job_dir = dirs["outbox"] / job_id
        progress_file = dirs["progress"] / f"{job_id}.jsonl"
        result_file = outbox_job_dir / "result.json"

        if progress_cb:
            progress_cb("stage", 3.0, "正在打包任务到 Google Drive 投递箱...", "info")

        staged_payload = self._stage_inputs(dict(job_spec.get("payload") or {}), inbox_job_dir / "inputs")
        drive_spec = {
            "job_id": job_id,
            "job_type": job_spec["job_type"],
            "payload": staged_payload,
            "work_dir": str(outbox_job_dir),
            "models_cache_dir": str(dirs["models_cache"]),
            "device": "cuda",
        }
        # Atomic write ensures Colab watcher never reads a half-synced job.json
        write_json_atomic(inbox_job_dir / "job.json", drive_spec)

        if progress_cb:
            progress_cb("queued", 5.0, "任务已投递至 Google Drive，等待 Colab L4 Worker 接单...", "info")

        seen_lines = 0
        start_ts = time.monotonic()
        while True:
            if job_id in self._cancelled:
                (dirs["inbox"] / f"{job_id}.cancel").write_text("cancel", encoding="utf-8")
                return {
                    "ok": False,
                    "job_id": job_id,
                    "status": "cancelled",
                    "output": {},
                    "error": "任务已取消",
                }

            if progress_file.is_file():
                lines = progress_file.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[seen_lines:]:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        evt = json.loads(line)
                        if progress_cb:
                            progress_cb(
                                str(evt.get("stage") or "running"),
                                float(evt.get("progress") or 0.0),
                                str(evt.get("message") or ""),
                                str(evt.get("level") or "info"),
                            )
                    except json.JSONDecodeError:
                        pass
                seen_lines = len(lines)

            if result_file.is_file():
                raw = result_file.read_text(encoding="utf-8")
                try:
                    result = json.loads(raw)
                except json.JSONDecodeError:
                    time.sleep(0.3)
                    continue
                if result.get("ok") and isinstance(result.get("output"), dict):
                    result["output"] = self._collect_outputs(outbox_job_dir, result["output"], local_work_dir)
                return result

            if time.monotonic() - start_ts > timeout_sec:
                return {
                    "ok": False,
                    "job_id": job_id,
                    "status": "failed",
                    "output": {},
                    "error": f"Colab Drive 任务超时（>{timeout_sec:.0f}s），请确认 Colab 笔记本正在运行。",
                }

            time.sleep(poll_interval)

    def cancel(self, job_id: str) -> bool:
        self._cancelled.add(job_id)
        try:
            dirs = self._dirs()
            (dirs["inbox"] / f"{job_id}.cancel").write_text("cancel", encoding="utf-8")
            return True
        except Exception:
            return False

    def health_check(self) -> dict[str, Any]:
        try:
            dirs = self._dirs()
            heartbeat = dirs["root"] / "worker_heartbeat.json"
            hb_data: dict[str, Any] = {}
            if heartbeat.is_file():
                try:
                    hb_data = json.loads(heartbeat.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    hb_data = {}
            return {
                "ok": True,
                "node_type": "colab_drive",
                "drive_root": str(dirs["root"]),
                "inbox_ready": dirs["inbox"].is_dir(),
                "outbox_ready": dirs["outbox"].is_dir(),
                "heartbeat": hb_data,
            }
        except Exception as exc:
            return {"ok": False, "node_type": "colab_drive", "error": str(exc)}
