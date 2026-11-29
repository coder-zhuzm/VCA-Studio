#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONUTF8=1
export PYTHONPATH="$ROOT_DIR"

if [ ! -x ".venv/bin/python" ]; then
  echo "Missing .venv. Please run ./scripts/setup_macos.sh first."
  exit 1
fi

echo "[VCA-Studio V2] Starting local FastAPI control plane at http://127.0.0.1:17860 ..."
exec .venv/bin/python -m app.main --browser "$@"
