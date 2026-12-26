#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[VCA-Studio V2] Initializing macOS development environment..."
if ! command -v uv >/dev/null 2>&1; then
  echo "Please install uv first: https://docs.astral.sh/uv/"
  exit 1
fi

uv venv .venv --python 3.12
uv pip install --python .venv/bin/python \
  fastapi "uvicorn[standard]" pydantic python-multipart httpx \
  mido pypinyin paramiko numpy scipy soundfile "tinytag>=2,<3" pyloudnorm pedalboard faiss-cpu \
  pytest pytest-asyncio

echo "[VCA-Studio V2] Building React frontend..."
(cd web && npm install && npm run build)

echo "[VCA-Studio V2] macOS setup complete. Run ./scripts/run_macos.sh to start."
