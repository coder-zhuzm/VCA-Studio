@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%ROOT_DIR%"
set "VCA_PORT=17860"
set "FORCE_REBUILD=0"
set "APP_ARGS="

:parse_args
if "%~1"=="" goto after_args
if /I "%~1"=="--rebuild" (
  set "FORCE_REBUILD=1"
  shift
  goto parse_args
)
if /I "%~1"=="--port" (
  set "VCA_PORT=%~2"
  set "APP_ARGS=%APP_ARGS% --port %~2"
  shift
  shift
  goto parse_args
)
set "APP_ARGS=%APP_ARGS% %~1"
shift
goto parse_args

:after_args
if not exist "%ROOT_DIR%\.venv\Scripts\python.exe" (
  echo [VCA-Studio] 未找到 Python 虚拟环境：.venv\Scripts\python.exe
  echo [VCA-Studio] 请先在 PowerShell 中运行：.\scripts\setup_win_2060s.ps1
  echo.
  pause
  exit /b 1
)

set "PY_EXE=%ROOT_DIR%\.venv\Scripts\python.exe"

REM 若服务已在运行，直接打开浏览器避免端口冲突
"%PY_EXE%" -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:%VCA_PORT%/api/health', timeout=1.0); sys.exit(0 if r.status == 200 else 1)" >nul 2>&1
if "%ERRORLEVEL%"=="0" (
  echo [VCA-Studio] 检测到服务已在 http://127.0.0.1:%VCA_PORT% 运行，直接打开浏览器...
  start "" "http://127.0.0.1:%VCA_PORT%"
  exit /b 0
)

REM 检查前端构建产物是否存在或落后于源码，缺失/过期时自动构建
set "NEED_BUILD=0"
if "%FORCE_REBUILD%"=="1" set "NEED_BUILD=1"
if not exist "%ROOT_DIR%\web\dist\index.html" set "NEED_BUILD=1"
if "%NEED_BUILD%"=="0" (
  "%PY_EXE%" -c "import pathlib, sys; dist = pathlib.Path(r'%ROOT_DIR%\web\dist\index.html').stat().st_mtime; src_root = pathlib.Path(r'%ROOT_DIR%\web\src'); newer = any(p.stat().st_mtime > dist for p in src_root.rglob('*') if p.is_file()); sys.exit(1 if newer else 0)" >nul 2>&1
  if not "!ERRORLEVEL!"=="0" set "NEED_BUILD=1"
)

if "%NEED_BUILD%"=="1" (
  where npm >nul 2>&1
  if errorlevel 1 (
    if not exist "%ROOT_DIR%\web\dist\index.html" (
      echo [VCA-Studio] 缺少前端构建产物 web\dist 且未找到 npm，请先安装 Node.js 并运行 npm --prefix web run build
      echo.
      pause
      exit /b 1
    ) else (
      echo [VCA-Studio] 未检测到 npm，继续使用现有 web\dist 启动...
    )
  ) else (
    if not exist "%ROOT_DIR%\web\node_modules" (
      echo [VCA-Studio] 首次安装前端依赖（npm --prefix web install）...
      call npm --prefix web install
      if errorlevel 1 (
        echo [VCA-Studio] 前端依赖安装失败，请检查 Node.js / 网络环境。
        echo.
        pause
        exit /b 1
      )
    )
    echo [VCA-Studio] 正在构建最新 V3.1 前端界面（npm --prefix web run build）...
    call npm --prefix web run build
    if errorlevel 1 (
      echo [VCA-Studio] 前端构建失败。
      echo.
      pause
      exit /b 1
    )
  )
)

echo.
echo ====================================================================
echo   VCA-Studio V3.1 本地一键启动（浏览器模式）
echo   访问地址：http://127.0.0.1:%VCA_PORT%
echo   保持本窗口开启即可使用，按 Ctrl+C 或关闭窗口停止服务
echo ====================================================================
echo.

if "%APP_ARGS%"=="" (
  "%PY_EXE%" -m app.main --browser --port %VCA_PORT%
) else (
  "%PY_EXE%" -m app.main --browser %APP_ARGS%
)

if errorlevel 1 (
  echo.
  echo [VCA-Studio] 服务异常退出（错误码：%ERRORLEVEL%）。
  pause
  exit /b %ERRORLEVEL%
)
endlocal
