# VCA-Studio V2 Windows (RTX 2060 SUPER 8GB) Launcher
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = $RootDir

if (-not (Test-Path ".venv\Scripts\python.exe")) {
  Write-Error "Missing .venv. Please run .\scripts\setup_win_2060s.ps1 first."
  exit 1
}

Write-Host "[VCA-Studio V2] Starting VCA-Studio V2 at http://127.0.0.1:17860 ..."
& .venv\Scripts\python.exe -m app.main --browser @args
