@echo off

chcp 65001 >nul

cd /d "%~dp0"

set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"

if not exist "%PY%" set "PY=python"

"%PY%" -B "%~dp0..\..\app\diagnostics.py" status

pause

