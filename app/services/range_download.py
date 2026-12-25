"""Bounded HTTP ranges with disk checkpoints identified by the expected SHA-256."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request

CHUNK = 4 * 1024**2
BLOCK = 128 * 1024
MAX_WEIGHT = 2 * 1024**3
NETWORK_ERRORS = (OSError, HTTPException, ValueError)


class Paused(Exception):
    pass


class BadDigest(ValueError):
    pass


def _range(response, start, end, total=None):
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    if getattr(response, "status", 200) != 206 or not match:
        raise ValueError("下载源未返回有效分片。")
    first, last, size = map(int, match.groups())
    if (not 0 < size <= MAX_WEIGHT or first != start or last != min(size - 1, end)
            or last < start or (total is not None and size != total)
            or int(response.headers.get("Content-Length", last - first + 1)) != last - first + 1):
        raise ValueError("分片范围或长度不匹配。")
    return size


class Download:
    """One file at a time. Only a verified, complete file can reach the model path."""

    def __init__(self, path, digest, threads, opener, check, update):
        self.path = path
        self.digest = digest
        self.threads = threads
        self.open = opener
        self.check = check
        self.update = update
        self.lock = threading.Lock()

    def _begin(self, size, resumed, workers):
        self.received = resumed
        self.update(phase="downloading", size=size, received=resumed, resumed=resumed,
                    workers=workers, speed_bps=0)
        self.last_time = time.monotonic()
        self.last_bytes = resumed

    def _copy(self, response, out, limit, stop=None):
        check_at = 0
        # A trickling socket can keep read(n) blocked long after the user pressed pause.
        read = getattr(response, "read1", response.read)
        while True:
            if stop is not None and stop.is_set():
                return
            if time.monotonic() >= check_at:
                self.check()
                check_at = time.monotonic() + 0.25
            data = read(min(BLOCK, limit + 1))
            if not data:
                return
            if len(data) > limit:
                raise ValueError("下载超出文件或分片长度。")
            out.write(data)
            limit -= len(data)
            with self.lock:
                self.received += len(data)
                now = time.monotonic()
                elapsed = now - self.last_time
                if elapsed >= 0.5:
                    speed = int((self.received - self.last_bytes) / elapsed)
                    self.last_time, self.last_bytes = now, self.received
                    self.update(speed_bps=speed, speed_time=now)
                self.update(received=self.received)

    def _request(self, url, first, last, timeout=12):
        self.check()
        return self.open(Request(url, headers={"Range": f"bytes={first}-{last}",
                                               "Accept-Encoding": "identity"}), timeout=timeout)

    def _probe(self, source, racing=False):
        # Ordered selection only needs one byte to learn the length and Range support.
        end = 65535 if racing else 0
        deadline = time.monotonic() + 5
        with self._request(source[1], 0, end, timeout=5 if racing else 12) as response:
            if getattr(response, "status", 200) == 200:
                return None
            size = _range(response, 0, end)
            remaining = min(end + 1, size)
            read = getattr(response, "read1", response.read)
            while remaining:
                if racing and time.monotonic() > deadline:
                    raise TimeoutError("下载源测速超时。")
                block = read(remaining)
                if not block:
                    raise ValueError("试读分片不完整。")
                remaining -= len(block)
            return size

    def _race(self, pool, sources):
        # First complete 64 KiB range wins. Slow probes share the download's connection cap.
        probes = {pool.submit(self._probe, source, True): source for source in sources}
        try:
            for future in as_completed(probes):
                self.check()
                try:
                    size = future.result()
                except PermissionError:
                    raise
                except NETWORK_ERRORS:
                    continue
                if size:
                    return probes[future], size
            return None, None
        finally:
            for future in probes:
                future.cancel()

    def _single(self, url, staged):
        self.check()
        limit = MAX_WEIGHT if self.path.suffix == ".ckpt" else 4 * 1024**2
        with self.open(url, timeout=12) as response, staged.open("wb") as out:
            size = int(response.headers.get("Content-Length") or 0)
            if getattr(response, "status", 200) != 200 or not 0 <= size <= limit:
                raise ValueError("下载源返回异常文件。")
            self._begin(size, 0, 1)
            self._copy(response, out, size or limit)
            if size and self.received != size:
                raise ValueError("下载中断，文件长度不符。")

    def _piece(self, url, part, first, last, size, stop):
        for attempt in range(2):
            if stop.is_set():
                return
            start = first + (part.stat().st_size if part.exists() else 0)
            if start == last + 1:
                return
            try:
                with self._request(url, start, last) as response:
                    _range(response, start, last, size)
                    with part.open("ab") as out:
                        self._copy(response, out, last - start + 1, stop)
                    if stop.is_set():
                        return
                    if part.stat().st_size != last - first + 1:
                        raise OSError("分片中断。")
                return
            except PermissionError:
                raise
            except (OSError, HTTPException):
                if attempt:
                    raise

    def _parallel(self, pool, url, size, staged, folder):
        folder.mkdir(exist_ok=True)
        if folder.is_symlink():
            raise PermissionError("断点目录异常。")
        pieces = []
        resumed = 0
        for first in range(0, size, CHUNK):
            part = folder / f"{first}.part"
            last = min(first + CHUNK, size) - 1
            if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink != 1)):
                raise PermissionError("断点文件异常。")
            if part.exists():
                if part.stat().st_size > last - first + 1:
                    part.unlink()
                else:
                    resumed += part.stat().st_size
            pieces.append((part, first, last))
        self._begin(size, resumed, min(self.threads, len(pieces)))
        stop = threading.Event()

        def transfer(piece):
            try:
                self._piece(url, *piece, size, stop)
            except Exception:
                stop.set()
                raise

        tasks = [pool.submit(transfer, piece) for piece in pieces]
        try:
            for future in as_completed(tasks):
                future.result()
        finally:
            # Stop all writers before another origin can reuse the checkpoint.
            stop.set()
            for future in tasks:
                future.cancel()
            wait(tasks)
        self.update(phase="verifying", speed_bps=0)
        with staged.open("wb") as out:
            for part, _, _ in pieces:
                self.check()
                with part.open("rb") as inp:
                    shutil.copyfileobj(inp, out, BLOCK)

    def run(self, sources, auto):
        weight = self.path.suffix == ".ckpt"
        with tempfile.TemporaryDirectory(prefix=".vca-install-", dir=self.path.parent) as tmp, \
                ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="vca-range") as pool:
            staged = Path(tmp) / "payload.part"
            winner = size = None
            if weight and auto and self.threads > 1:
                self.update(phase="probing")
                winner, size = self._race(pool, sources)
                if winner:
                    sources = [winner] + [s for s in sources if s != winner]
            for source in sources:
                self.check()
                label, url = source
                self.update(active_source=label, phase="connecting", workers=0, speed_bps=0)
                folder = None
                try:
                    if weight and source != winner:
                        size = self._probe(source)
                    if size:
                        folder = self.path.parent / f".vca-parts-{self.digest}-{size}-{CHUNK}"
                        self._parallel(pool, url, size, staged, folder)
                    else:
                        self._single(url, staged)
                    self.update(phase="verifying", speed_bps=0)
                    with staged.open("rb") as inp:
                        if hashlib.file_digest(inp, "sha256").hexdigest() != self.digest:
                            raise BadDigest(f"{self.path.name} 校验失败，请检查网络后重试。")
                except PermissionError:
                    raise
                except NETWORK_ERRORS as exc:
                    if folder and isinstance(exc, BadDigest):
                        shutil.rmtree(folder)
                    if source == sources[-1]:
                        raise
                    continue
                self.check()
                if os.name == "nt":
                    staged.rename(self.path)  # Windows refuses to overwrite an existing file.
                else:
                    os.link(staged, self.path)
                for old in self.path.parent.glob(f".vca-parts-{self.digest}-*"):
                    if not old.is_symlink():
                        shutil.rmtree(old, ignore_errors=True)
                return
