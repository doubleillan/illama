@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%~dp0runtime\python\python.exe" (
 echo Complete Windows release required. See README.md for source builds.
 pause
 exit /b 1
)
"%~dp0runtime\python\python.exe" -B "%~dp0packaging\launch.py" %*
if errorlevel 1 pause
