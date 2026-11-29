"""VCA-Studio V2 local launcher (FastAPI + Browser or pywebview shell)."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from app import config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch VCA-Studio V2 control plane")
    parser.add_argument("--host", default=config.SERVER_HOST)
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    parser.add_argument("--browser", action="store_true", help="Open UI in system browser")
    parser.add_argument("--desktop", action="store_true", help="Open UI inside pywebview window")
    parser.add_argument("--no-open", action="store_true", help="Run API server only without opening UI")
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}"

    if args.desktop:
        server_thread = threading.Thread(
            target=uvicorn.run,
            args=("app.server:create_app",),
            kwargs={"host": args.host, "port": args.port, "log_level": "info", "factory": True},
            daemon=True,
        )
        server_thread.start()
        time.sleep(0.8)
        import webview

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
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run("app.server:create_app", host=args.host, port=args.port, log_level="info", factory=True)


if __name__ == "__main__":
    main()
