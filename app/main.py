"""VCA-Studio V3 local launcher (FastAPI + Browser or pywebview shell)."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from app import config


def _ensure_stdio_for_windowless() -> None:
    """When launched via pythonw.exe on Windows, sys.stdout/stderr are None,
    which crashes uvicorn's DefaultFormatter (calls stream.isatty()).
    Redirect them to a persistent UTF-8 log file under DATA_DIR.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        log_path = config.DATA_DIR / "launcher.log"
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_fh
        if sys.stderr is None:
            sys.stderr = log_fh
    except Exception:
        import os

        devnull = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = devnull
        if sys.stderr is None:
            sys.stderr = devnull


def _wait_server_ready(url: str, timeout_sec: float = 15.0) -> bool:
    health_url = f"{url.rstrip('/')}/api/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main(argv: list[str] | None = None) -> None:
    _ensure_stdio_for_windowless()
    parser = argparse.ArgumentParser(description="Launch VCA-Studio V3 control plane")
    parser.add_argument("--host", default=config.SERVER_HOST)
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    parser.add_argument("--browser", action="store_true", help="Open UI in system browser")
    parser.add_argument("--desktop", action="store_true", help="Open UI inside pywebview window")
    parser.add_argument("--no-open", action="store_true", help="Run API server only without opening UI")
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}"
    use_colors = bool(sys.stdout and hasattr(sys.stdout, "isatty") and sys.stdout.isatty())

    if args.desktop:
        try:
            import webview  # type: ignore
        except Exception as exc:
            print(f"[VCA-Studio] 未检测到桌面壳依赖 pywebview（{exc}），自动切换为浏览器打开 {url} ...")
            args.desktop = False
            args.browser = True
        else:
            server_thread = threading.Thread(
                target=uvicorn.run,
                args=("app.server:create_app",),
                kwargs={
                    "host": args.host,
                    "port": args.port,
                    "log_level": "info",
                    "factory": True,
                    "use_colors": use_colors,
                },
                daemon=True,
            )
            server_thread.start()
            _wait_server_ready(url, timeout_sec=15.0)

            webview.create_window(
                config.APP_TITLE,
                url,
                width=1360,
                height=860,
                min_size=(1024, 680),
            )
            webview.start()
            return

    if not args.no_open and (args.browser or not args.desktop):
        def _open_when_ready() -> None:
            if _wait_server_ready(url, timeout_sec=20.0):
                webbrowser.open(url)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn.run(
        "app.server:create_app",
        host=args.host,
        port=args.port,
        log_level="info",
        factory=True,
        use_colors=use_colors,
    )


if __name__ == "__main__":
    main()
