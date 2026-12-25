#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PYTHONPATH="$ROOT_DIR"

VCA_PORT=17860
FORCE_REBUILD=0
APP_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rebuild)
      FORCE_REBUILD=1
      shift
      ;;
    --port)
      VCA_PORT="${2:?missing port value}"
      APP_ARGS+=("--port" "$2")
      shift 2
      ;;
    *)
      APP_ARGS+=("$1")
      shift
      ;;
  esac
done

PY_EXE="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PY_EXE" ]]; then
  echo "[VCA-Studio] 未找到 Python 虚拟环境：.venv/bin/python"
  echo "[VCA-Studio] 请先初始化 .venv（macOS 可运行 ./scripts/setup_macos.sh）。"
  exit 1
fi

# 若服务已在运行，直接打开浏览器
if "$PY_EXE" -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:${VCA_PORT}/api/health', timeout=1.0); sys.exit(0 if r.status == 200 else 1)" >/dev/null 2>&1; then
  echo "[VCA-Studio] 检测到服务已在 http://127.0.0.1:${VCA_PORT} 运行，直接打开浏览器..."
  "$PY_EXE" -c "import webbrowser; webbrowser.open('http://127.0.0.1:${VCA_PORT}')" >/dev/null 2>&1 || true
  exit 0
fi

# 检查前端构建产物是否存在或落后于源码
NEED_BUILD="$FORCE_REBUILD"
if [[ ! -f "$ROOT_DIR/web/dist/index.html" ]]; then
  NEED_BUILD=1
elif ! "$PY_EXE" -c "import pathlib, sys; dist = pathlib.Path('$ROOT_DIR/web/dist/index.html').stat().st_mtime; src_root = pathlib.Path('$ROOT_DIR/web/src'); sys.exit(1 if any(p.stat().st_mtime > dist for p in src_root.rglob('*') if p.is_file()) else 0)" >/dev/null 2>&1; then
  NEED_BUILD=1
fi

if [[ "$NEED_BUILD" == "1" ]]; then
  if command -v npm >/dev/null 2>&1; then
    if [[ ! -d "$ROOT_DIR/web/node_modules" ]]; then
      echo "[VCA-Studio] 首次安装前端依赖（npm --prefix web install）..."
      npm --prefix web install
    fi
    echo "[VCA-Studio] 正在构建最新 V3.1 前端界面（npm --prefix web run build）..."
    npm --prefix web run build
  elif [[ ! -f "$ROOT_DIR/web/dist/index.html" ]]; then
    echo "[VCA-Studio] 缺少 web/dist 且未找到 npm，请先安装 Node.js 并运行 npm --prefix web run build"
    exit 1
  fi
fi

echo "===================================================================="
echo "  VCA-Studio V3.1 本地一键启动（浏览器模式）"
echo "  访问地址：http://127.0.0.1:${VCA_PORT}"
echo "  按 Ctrl+C 停止服务"
echo "===================================================================="

if [[ ${#APP_ARGS[@]} -eq 0 ]]; then
  exec "$PY_EXE" -m app.main --browser --port "$VCA_PORT"
else
  exec "$PY_EXE" -m app.main --browser "${APP_ARGS[@]}"
fi
