# VCA-Studio V2 - Build lightweight native Windows launcher (VCA-Studio.exe)
# Uses Windows built-in .NET Framework C# compiler (no extra toolchain required).
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $Csc)) {
  $Csc = "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
}
if (-not (Test-Path $Csc)) {
  throw "Windows built-in csc.exe not found under C:\Windows\Microsoft.NET\"
}

$OutExe = Join-Path $RootDir "VCA-Studio.exe"
$TempCs = Join-Path $env:TEMP "vca_studio_launcher.cs"

$SourceCode = @'
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        try
        {
            string rootDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            string pyw = Path.Combine(rootDir, ".venv", "Scripts", "pythonw.exe");
            string py = Path.Combine(rootDir, ".venv", "Scripts", "python.exe");
            string exePath = File.Exists(pyw) ? pyw : (File.Exists(py) ? py : null);

            if (string.IsNullOrEmpty(exePath))
            {
                MessageBox.Show(
                    "未找到 .venv Python 环境。\n请先在项目目录运行 scripts\\setup_win_2060s.ps1 完成初始化。",
                    "VCA-Studio V2",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }

            string extraArgs = args != null && args.Length > 0
                ? string.Join(" ", args)
                : "--desktop";

            var psi = new ProcessStartInfo
            {
                FileName = exePath,
                Arguments = "-m app.main " + extraArgs,
                WorkingDirectory = rootDir,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["PYTHONPATH"] = rootDir;

            Process.Start(psi);
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "启动 VCA-Studio V2 失败：\n" + ex.Message,
                "VCA-Studio V2",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
        }
    }
}
'@

Set-Content -Path $TempCs -Value $SourceCode -Encoding UTF8

Write-Host "[VCA-Studio V2] Compiling native launcher -> $OutExe ..."
& $Csc /nologo /optimize+ /target:winexe /out:$OutExe /r:System.Windows.Forms.dll $TempCs
Remove-Item $TempCs -Force -ErrorAction SilentlyContinue

if (-not (Test-Path $OutExe)) {
  throw "Failed to build $OutExe"
}

$SizeKb = [Math]::Round((Get-Item $OutExe).Length / 1KB, 1)
Write-Host "[VCA-Studio V2] Build succeeded: $OutExe ($SizeKb KB)"
Write-Host "  Double-click VCA-Studio.exe to launch the desktop app without a console window."
