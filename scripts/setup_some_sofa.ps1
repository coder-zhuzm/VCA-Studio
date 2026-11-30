# VCA-Studio V2 - openvpi/SOME & qiuqiao/SOFA External Setup Script (Windows)
param(
  [string]$ExternalRoot = "D:\VCA_External"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$env:PYTHONUTF8 = "1"
$PyExe = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
  throw "Python venv not found at $PyExe. Please run .\scripts\setup_win_2060s.ps1 first."
}

$SomeRepo = Join-Path $ExternalRoot "SOME"
$SofaRepo = Join-Path $ExternalRoot "SOFA"
$VpiPkgs = Join-Path $ExternalRoot "vpi_pkgs"
$SomeModelDir = Join-Path $ExternalRoot "models_cache\some"
$SofaModelDir = Join-Path $ExternalRoot "models_cache\sofa"

New-Item -ItemType Directory -Force -Path $ExternalRoot, $VpiPkgs, $SomeModelDir, $SofaModelDir | Out-Null

Write-Host "[1/5] Checking openvpi/SOME repository..."
if (-not (Test-Path (Join-Path $SomeRepo "infer.py"))) {
  git clone --depth 1 https://github.com/openvpi/SOME.git $SomeRepo
} else {
  Write-Host "  -> Already exists at $SomeRepo"
}

Write-Host "[2/5] Checking qiuqiao/SOFA repository..."
if (-not (Test-Path (Join-Path $SofaRepo "infer.py"))) {
  git clone --depth 1 https://github.com/qiuqiao/SOFA.git $SofaRepo
} else {
  Write-Host "  -> Already exists at $SofaRepo"
}

Write-Host "[3/5] Installing isolated SOME/SOFA dependencies into $VpiPkgs..."
& $PyExe -m pip install --upgrade --target $VpiPkgs --no-deps `
  -i https://pypi.tuna.tsinghua.edu.cn/simple `
  "lightning" `
  "pytorch-lightning" `
  "textgrid" `
  "click" `
  "pretty_midi" `
  "pyyaml"

Write-Host "[4/5] Checking SOME pretrained checkpoint in $SomeModelDir..."
$ExistingSome = Get-ChildItem -Path $SomeModelDir -Filter "*.ckpt" -Recurse -ErrorAction SilentlyContinue
if (-not $ExistingSome) {
  $SomeZip = Join-Path $SomeModelDir "0119_continuous128_5spk.zip"
  $SomeUrl = "https://github.com/openvpi/SOME/releases/download/v1.0.0-baseline/0119_continuous128_5spk.zip"
  & curl.exe -fL --connect-timeout 20 --retry 3 -o $SomeZip $SomeUrl
  Expand-Archive -Path $SomeZip -DestinationPath $SomeModelDir -Force
  Remove-Item $SomeZip -Force -ErrorAction SilentlyContinue
  Write-Host "  -> SOME v1.0.0-baseline checkpoint ready in $SomeModelDir"
} else {
  Write-Host "  -> Found existing SOME checkpoint: $($ExistingSome[0].FullName)"
}

Write-Host "[5/5] Checking SOFA Mandarin checkpoint in $SofaModelDir..."
$ExistingSofa = Get-ChildItem -Path $SofaModelDir -Filter "*.ckpt" -Recurse -ErrorAction SilentlyContinue
if (-not $ExistingSofa) {
  $SofaZip = Join-Path $SofaModelDir "SOFA_model_mandarin_byBaiShuo.zip"
  $SofaUrl = "https://github.com/BaiShuoQwQ/SOFA_Models/releases/download/SOFA_model_mandarin_byBaiShuo_v2.1/SOFA_model_mandarin_byBaiShuo.zip"
  & curl.exe -fL --connect-timeout 20 --retry 3 -o $SofaZip $SofaUrl
  Expand-Archive -Path $SofaZip -DestinationPath $SofaModelDir -Force
  Remove-Item $SofaZip -Force -ErrorAction SilentlyContinue
  Write-Host "  -> SOFA Mandarin v2.1 checkpoint ready in $SofaModelDir"
} else {
  Write-Host "  -> Found existing SOFA checkpoint: $($ExistingSofa[0].FullName)"
}

Write-Host ""
Write-Host "SOME + SOFA setup complete!"
Write-Host "  SOME Repo  : $SomeRepo"
Write-Host "  SOFA Repo  : $SofaRepo"
Write-Host "  VPI Pkgs   : $VpiPkgs"
Write-Host "  SOME Model : $SomeModelDir"
Write-Host "  SOFA Model : $SofaModelDir"
