@echo off
setlocal
cd /d "%~dp0\.."

echo [illama] Setting up Python virtual environment (.venv-client)...
if not exist ".venv-client\Scripts\python.exe" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [illama] ERROR: Python 3.11+ not found in PATH. Install Python and retry.
        pause
        exit /b 1
    )
    python -m venv .venv-client
    if errorlevel 1 (
        echo [illama] ERROR: Failed to create .venv-client.
        pause
        exit /b 1
    )
)

".venv-client\Scripts\python.exe" -m pip install --upgrade pip
".venv-client\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [illama] ERROR: pip install failed.
    pause
    exit /b 1
)

echo.
echo [illama] Setup complete. Run "illama 실행.cmd" to start.
exit /b 0
