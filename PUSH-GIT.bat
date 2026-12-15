@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PY=%CD%\.venv-client\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\runtime\python\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" -X utf8 -u "%CD%\scripts\push_to_git.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo [illama] Push failed with exit code %RC%. See build\push-git.log.
    if "%~1"=="" timeout /t 10 /nobreak >nul 2>&1
)
exit /b %RC%
