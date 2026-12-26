# VCA-Studio V2 Windows (RTX 2060 SUPER 8GB) One-Click Setup Script
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$env:PYTHONUTF8 = "1"

$UseUv = $false
if (Get-Command uv -ErrorAction SilentlyContinue) {
  $UseUv = $true
}

Write-Host "[VCA-Studio V2] Creating Python 3.12 virtual environment..."
if (-not (Test-Path ".venv\Scripts\python.exe")) {
  if ($UseUv) {
    uv venv .venv --python 3.12
  } else {
    python -m venv .venv
  }
}

function Install-Pkgs {
  param([string[]]$ArgsList)
  if ($UseUv) {
    uv pip install --python .venv\Scripts\python.exe @ArgsList
  } else {
    & .venv\Scripts\python.exe -m pip install @ArgsList
  }
}

Write-Host "[VCA-Studio V2] Installing Control Plane + Worker Audio dependencies..."
Install-Pkgs @(
  "fastapi", "uvicorn[standard]", "pydantic", "python-multipart", "httpx",
  "mido", "pypinyin", "paramiko", "numpy", "scipy", "soundfile", "tinytag>=2,<3",
  "pyloudnorm", "pedalboard", "faiss-cpu", "pyrubberband",
  "huggingface_hub", "librosa", "safetensors", "transformers>=4.44,<5.0",
  "pywebview", "silero-vad",
  "pytest", "pytest-asyncio"
)

Write-Host "[VCA-Studio V2] Installing Audio-Separator[gpu] + Faster-Whisper..."
Install-Pkgs @("audio-separator[gpu]", "audioread", "faster-whisper")

Write-Host "[VCA-Studio V2] Locking CUDA 12.1 PyTorch / TorchAudio / TorchVision + ONNXRuntime-GPU (RTX 2060S 8GB)..."
& .venv\Scripts\python.exe -m pip uninstall -y onnxruntime
& .venv\Scripts\python.exe -m pip install --force-reinstall --no-deps onnxruntime-gpu
& .venv\Scripts\python.exe -m pip install --force-reinstall --no-deps `
  --index-url https://download.pytorch.org/whl/cu121 `
  "torch==2.5.1+cu121" "torchaudio==2.5.1+cu121" "torchvision==0.20.1+cu121"

Write-Host "[VCA-Studio V2] Building React frontend..."
Push-Location web
npm install
npm run build
Pop-Location

Write-Host "[VCA-Studio V2] Windows RTX 2060S setup complete!"
Write-Host "  Optional: Download RVC v2 base models (f0G48k/f0D48k/rmvpe/contentvec):"
Write-Host "  .venv\Scripts\python.exe -m worker.cli download-models"
Write-Host "  Start app: .\scripts\run_win_2060s.ps1"
