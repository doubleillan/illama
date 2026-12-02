@echo off
setlocal
cd /d "%~dp0\.."

set "PY=%CD%\.venv-client\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\runtime\python\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" "%CD%\scripts\update_from_git.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [illama] Update failed with exit code %RC%.
    pause
)
exit /b %RC%
