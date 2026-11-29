# VCA-Studio V2 - SoulX-Singer External Setup Script (Windows)
param(
  [string]$ExternalRoot = "D:\VCA_External",
  [string]$HfMirror = "https://hf-mirror.com"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$env:PYTHONUTF8 = "1"
$PyExe = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
  throw "Python venv not found at $PyExe. Please run .\scripts\setup_win_2060s.ps1 first."
}

$RepoDir = Join-Path $ExternalRoot "SoulX-Singer"
$PkgsDir = Join-Path $ExternalRoot "soulx_pkgs"
$ModelDir = Join-Path $ExternalRoot "models_cache\soulx_singer"

New-Item -ItemType Directory -Force -Path $ExternalRoot, $PkgsDir, $ModelDir | Out-Null

Write-Host "[1/4] Checking Soul-AILab/SoulX-Singer repository..."
if (-not (Test-Path (Join-Path $RepoDir "cli\inference.py"))) {
  git clone --depth 1 https://github.com/Soul-AILab/SoulX-Singer.git $RepoDir
} else {
  Write-Host "  -> Already exists at $RepoDir"
}

Write-Host "[2/4] Installing isolated SoulX-Singer dependencies into $PkgsDir..."
& $PyExe -m pip install --upgrade --target $PkgsDir --no-deps `
  -i https://pypi.tuna.tsinghua.edu.cn/simple `
  "transformers==4.41.2" `
  "tokenizers==0.19.1" `
  "omegaconf" `
  "antlr4-python3-runtime==4.9.3" `
  "accelerate" `
  "einops" `
  "rotary-embedding-torch" `
  "beartype"

Write-Host "[3/4] Downloading SoulX-Singer weights (config.yaml + model.pt ~2.68GB) via $HfMirror..."
$BaseUrl = "$($HfMirror.TrimEnd('/'))/Soul-AILab/SoulX-Singer/resolve/main"
& $PyExe -c @"
from pathlib import Path
from worker.pipelines.rvc_core.model_downloader import _download_with_resume
d = Path(r'$ModelDir')
if not (d / 'config.yaml').is_file():
    _download_with_resume('$BaseUrl/config.yaml', d / 'config.yaml', print)
else:
    print('  -> config.yaml already exists')
if not (d / 'model.pt').is_file() or (d / 'model.pt').stat().st_size < 2000000000:
    _download_with_resume('$BaseUrl/model.pt', d / 'model.pt', print)
else:
    print('  -> model.pt already exists')
"@

Write-Host "[4/4] Verifying SoulX-Singer bridge and model initialization..."
$env:VCA_SOULX_REPO = $RepoDir
$env:VCA_SOULX_MODEL_DIR = $ModelDir
$env:VCA_SOULX_PKGS = $PkgsDir
& $PyExe -c @"
import sys
from worker.pipelines.soulx_bridge import resolve_soulx_paths
paths = resolve_soulx_paths()
assert paths is not None, 'resolve_soulx_paths returned None'
sys.path[:0] = [str(paths['pkgs_dir']), str(paths['repo_dir'])]
from soulxsinger.utils.file_utils import load_config
from soulxsinger.models.soulxsinger import SoulXSinger
cfg = load_config(str(paths['config_path']))
m = SoulXSinger(cfg)
print(f'SoulX-Singer verified! params={sum(p.numel() for p in m.parameters())/1e6:.1f}M')
"@

Write-Host ""
Write-Host "SoulX-Singer setup complete!"
Write-Host "  Repo  : $RepoDir"
Write-Host "  Model : $ModelDir"
Write-Host "  Pkgs  : $PkgsDir"
if ($ExternalRoot -ne "D:\VCA_External") {
  Write-Host "  Note  : Non-default path used. Set VCA_SOULX_REPO, VCA_SOULX_MODEL_DIR, VCA_SOULX_PKGS before launching."
}
