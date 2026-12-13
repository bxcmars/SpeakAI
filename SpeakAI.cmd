@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not "%~1"=="" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\start-local.ps1" "%~1"
    exit /b
)
:menu
echo.
echo SpeakAI    http://127.0.0.1:8765
echo [1] 启动并打开    [2] 停止    [3] 重启    [4] 查看状态    [5] 退出菜单
choice /c 12345 /n
if errorlevel 5 exit /b
if errorlevel 4 (set "action=status") else if errorlevel 3 (set "action=restart") else if errorlevel 2 (set "action=stop") else set "action=start"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\start-local.ps1" %action%
if not errorlevel 1 if "%action%"=="start" start "" "http://127.0.0.1:8765"
goto menu
