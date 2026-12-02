@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "ILLAMA_PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not exist "%ILLAMA_PY%" set "ILLAMA_PY=python"
if /i "%~1"=="--check" ("%ILLAMA_PY%" -B "%~dp0illama.py" --check & exit /b)
"%ILLAMA_PY%" -B "%~dp0start_illama.py" %*
if errorlevel 1 pause
