@echo off
setlocal
cd /d "%~dp0\.."

echo ====================================================================
echo  [illama] Clean Git Sync (origin/main)
echo  Preserves: models\, runtime\, connection-data\, .venv-client\, bin\
echo  Overwrites/cleans all other source files to match GitHub main.
echo ====================================================================
echo.

set "PY=%CD%\.venv-client\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\runtime\python\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" "%CD%\scripts\update_from_git.py" --reset-clean %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [illama] Clean sync failed with exit code %RC%.
    pause
)
exit /b %RC%
