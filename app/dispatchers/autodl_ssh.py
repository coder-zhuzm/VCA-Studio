"""AutoDL SSH compute dispatcher: SSH port forwarding + SFTP sync + optional auto-shutdown."""

from __future__ import annotations

import select
import socket
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .base import ComputeDispatcher, ProgressCallback


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _SSHTunnel:
    """Minimal Paramiko-backed local-to-remote TCP port forwarder."""

    def __init__(self, ssh_client: Any, remote_host: str, remote_port: int) -> None:
        self._transport = ssh_client.get_transport()
        self._remote_host = remote_host
        self._remote_port = int(remote_port)
        self.local_port = _find_free_port()
        self._server: socketserver.ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        transport = self._transport
        remote_host = self._remote_host
        remote_port = self._remote_port

        class _ForwardHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                chan = transport.open_channel(
                    "direct-tcpip",
                    (remote_host, remote_port),
                    self.request.getpeername(),
                )
                if chan is None:
                    return
                try:
                    while True:
                        r, _, _ = select.select([self.request, chan], [], [], 1.0)
                        if self.request in r:
                            data = self.request.recv(4096)
                            if not data:
                                break
                            chan.sendall(data)
                        if chan in r:
                            data = chan.recv(4096)
                            if not data:
                                break
                            self.request.sendall(data)
                finally:
                    chan.close()
                    self.request.close()

        class _Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _Server(("127.0.0.1", self.local_port), _ForwardHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.local_port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class AutoDLSSHDispatcher(ComputeDispatcher):
    """Dispatches jobs to an AutoDL GPU instance via SSH tunnel + SFTP file sync.

    Config keys:
      - host: str (e.g. connect.westb.seetacloud.com)
      - port: int (e.g. 22 or AutoDL custom SSH port)
      - username: str (default 'root')
      - password: str (optional)
      - key_path: str (optional private key path)
      - remote_worker_port: int (default 18860)
      - remote_work_root: str (default '/root/autodl-tmp/vca_worker')
      - auto_shutdown: bool (default False; when True and active_jobs == 0, runs shutdown)
      - poll_interval_sec: float (default 2.0)
    """

    def __init__(self, node_config: dict[str, Any]) -> None:
        super().__init__(node_config)
        self._cancelled: set[str] = set()
        self._active_base_url: str | None = None

    def _connect_ssh(self) -> Any:
        try:
            import paramiko
        except ImportError as exc:
            raise RuntimeError(
                "AutoDL SSH 调度器需要安装 paramiko（请运行 `uv pip install paramiko`）。"
            ) from exc

        host = str(self.node_config.get("host") or "").strip()
        if not host:
            raise ValueError("AutoDL SSH 配置缺少 host。")
        port = int(self.node_config.get("port") or 22)
        username = str(self.node_config.get("username") or "root")
        password = str(self.node_config.get("password") or "") or None
        key_path = str(self.node_config.get("key_path") or "").strip() or None

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(
            hostname=host,
            port=port,
            username=username,
            password=password,
            key_filename=str(Path(key_path).expanduser()) if key_path else None,
            timeout=15.0,
        )
        return client

    @staticmethod
    def _sftp_mkdirs(sftp: Any, remote_dir: str) -> None:
        parts = remote_dir.strip("/").split("/")
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}"
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    def _sync_inputs(
        self,
        sftp: Any,
        payload: dict[str, Any],
        remote_input_dir: str,
    ) -> dict[str, Any]:
        """Upload local file paths referenced in payload and rewrite them to remote paths."""
        rewritten = dict(payload)
        self._sftp_mkdirs(sftp, remote_input_dir)
        for key, val in list(rewritten.items()):
            if isinstance(val, str) and key.endswith("_path") and val:
                lp = Path(val).expanduser()
                if lp.is_file():
                    rpath = f"{remote_input_dir}/{lp.name}"
                    sftp.put(str(lp), rpath)
                    rewritten[key] = rpath
            elif key == "files" and isinstance(val, list):
                new_files = []
                for idx, item in enumerate(val):
                    if isinstance(item, dict) and item.get("path"):
                        lp = Path(str(item["path"])).expanduser()
                        if lp.is_file():
                            rpath = f"{remote_input_dir}/{idx:03d}_{lp.name}"
                            sftp.put(str(lp), rpath)
                            new_item = dict(item)
                            new_item["path"] = rpath
                            new_files.append(new_item)
                            continue
                    new_files.append(item)
                rewritten[key] = new_files
        return rewritten

    def _sync_outputs(
        self,
        sftp: Any,
        output: dict[str, Any],
        local_work_dir: Path,
    ) -> dict[str, Any]:
        """Download remote output files back into local_work_dir and rewrite paths."""
        local_work_dir.mkdir(parents=True, exist_ok=True)
        rewritten = dict(output)
        for key, val in list(rewritten.items()):
            if isinstance(val, str) and (key.endswith("_path") or key.endswith("_wav") or key.endswith("_file")):
                if val.startswith("/"):
                    local_dest = local_work_dir / Path(val).name
                    try:
                        sftp.get(val, str(local_dest))
                        rewritten[key] = str(local_dest)
                    except IOError:
                        pass
            elif isinstance(val, dict):
                sub: dict[str, Any] = {}
                for sk, sv in val.items():
                    if isinstance(sv, str) and sv.startswith("/"):
                        local_dest = local_work_dir / Path(sv).name
                        try:
                            sftp.get(sv, str(local_dest))
                            sub[sk] = str(local_dest)
                            continue
                        except IOError:
                            pass
                    sub[sk] = sv
                rewritten[key] = sub
        return rewritten

    def trigger_auto_shutdown(self, ssh_client: Any) -> bool:
        """Issue remote shutdown command when auto_shutdown is enabled and queue is empty."""
        cmd = str(self.node_config.get("shutdown_command") or "shutdown -h now")
        ssh_client.exec_command(cmd)
        return True

    def submit(
        self,
        job_spec: dict[str, Any],
        progress_cb: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        job_id = str(job_spec["job_id"])
        local_work_dir = Path(job_spec.get("work_dir") or ".").expanduser().resolve()
        remote_root = str(self.node_config.get("remote_work_root") or "/root/autodl-tmp/vca_worker").rstrip("/")
        remote_port = int(self.node_config.get("remote_worker_port") or 18860)
        poll_interval = float(self.node_config.get("poll_interval_sec") or 2.0)

        ssh = self._connect_ssh()
        tunnel = _SSHTunnel(ssh, "127.0.0.1", remote_port)
        try:
            local_port = tunnel.start()
            base_url = f"http://127.0.0.1:{local_port}"
            self._active_base_url = base_url
            sftp = ssh.open_sftp()
            try:
                if progress_cb:
                    progress_cb("sync_up", 5.0, "正在通过 SFTP 上传输入素材到 AutoDL...", "info")
                remote_job_dir = f"{remote_root}/jobs/{job_id}"
                remote_payload = self._sync_inputs(sftp, dict(job_spec.get("payload") or {}), f"{remote_job_dir}/inputs")
                remote_spec = {
                    "job_id": job_id,
                    "job_type": job_spec["job_type"],
                    "payload": remote_payload,
                    "work_dir": f"{remote_job_dir}/work",
                    "models_cache_dir": f"{remote_root}/models_cache",
                    "device": "cuda",
                }
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(f"{base_url}/jobs", json=remote_spec)
                    resp.raise_for_status()

                    seen_events = 0
                    while True:
                        if job_id in self._cancelled:
                            client.post(f"{base_url}/jobs/{job_id}/cancel")
                            return {
                                "ok": False,
                                "job_id": job_id,
                                "status": "cancelled",
                                "output": {},
                                "error": "任务已取消",
                            }
                        st = client.get(f"{base_url}/jobs/{job_id}").json()
                        events = st.get("events") or []
                        for evt in events[seen_events:]:
                            if progress_cb:
                                progress_cb(
                                    str(evt.get("stage") or "running"),
                                    float(evt.get("progress") or 0.0),
                                    str(evt.get("message") or ""),
                                    str(evt.get("level") or "info"),
                                )
                        seen_events = len(events)

                        if st.get("result") is not None:
                            result = dict(st["result"])
                            if result.get("ok") and isinstance(result.get("output"), dict):
                                if progress_cb:
                                    progress_cb("sync_down", 96.0, "正在从 AutoDL 回传成品文件...", "info")
                                result["output"] = self._sync_outputs(sftp, result["output"], local_work_dir)
                            # Optional auto-shutdown when queue is empty
                            if bool(self.node_config.get("auto_shutdown")):
                                health = client.get(f"{base_url}/health").json()
                                if int(health.get("active_jobs") or 0) == 0:
                                    if progress_cb:
                                        progress_cb("shutdown", 99.0, "队列已清空，触发 AutoDL 自动关机...", "info")
                                    self.trigger_auto_shutdown(ssh)
                            return result
                        time.sleep(poll_interval)
            finally:
                sftp.close()
        finally:
            self._active_base_url = None
            tunnel.stop()
            ssh.close()

    def cancel(self, job_id: str) -> bool:
        self._cancelled.add(job_id)
        if self._active_base_url:
            try:
                httpx.post(f"{self._active_base_url}/jobs/{job_id}/cancel", timeout=5.0)
                return True
            except Exception:
                return False
        return True

    def health_check(self) -> dict[str, Any]:
        try:
            ssh = self._connect_ssh()
        except Exception as exc:
            return {"ok": False, "node_type": "autodl_ssh", "error": str(exc)}
        remote_port = int(self.node_config.get("remote_worker_port") or 18860)
        tunnel = _SSHTunnel(ssh, "127.0.0.1", remote_port)
        try:
            local_port = tunnel.start()
            resp = httpx.get(f"http://127.0.0.1:{local_port}/health", timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            data["node_type"] = "autodl_ssh"
            return data
        except Exception as exc:
            return {"ok": False, "node_type": "autodl_ssh", "error": str(exc)}
        finally:
            tunnel.stop()
            ssh.close()
