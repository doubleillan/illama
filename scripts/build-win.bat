@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0.."
set "ILLAMA_PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not exist "%ILLAMA_PY%" set "ILLAMA_PY=python"
"%ILLAMA_PY%" -B "dev\스크립트\build_native.py" %*
exit /b %errorlevel%
