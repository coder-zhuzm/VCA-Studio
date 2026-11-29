# VCA-Studio V2 Windows (RTX 2060 SUPER 8GB) One-Click Setup Script
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$env:PYTHONUTF8 = "1"

Write-Host "[VCA-Studio V2] Creating Python 3.12 virtual environment..."
uv venv .venv --python 3.12

Write-Host "[VCA-Studio V2] Installing Control Plane + Worker Audio dependencies..."
uv pip install --python .venv\Scripts\python.exe `
  fastapi "uvicorn[standard]" pydantic python-multipart httpx `
  mido pypinyin paramiko numpy scipy soundfile pyloudnorm pedalboard faiss-cpu pyrubberband `
  pytest pytest-asyncio

Write-Host "[VCA-Studio V2] Installing CUDA PyTorch + Audio-Separator + Faster-Whisper (RTX 2060S 8GB)..."
uv pip install --python .venv\Scripts\python.exe `
  --index-url https://download.pytorch.org/whl/cu121 torch torchaudio
uv pip install --python .venv\Scripts\python.exe "audio-separator[gpu]" faster-whisper

Write-Host "[VCA-Studio V2] Building React frontend..."
Push-Location web
npm install
npm run build
Pop-Location

Write-Host "[VCA-Studio V2] Windows RTX 2060S setup complete! Run .\scripts\run_win_2060s.ps1 to start."
