@echo off
setlocal
chcp 65001 >nul
title illama 서버
cd /d "%~dp0"
set "ILLAMA_PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not exist "%ILLAMA_PY%" set "ILLAMA_PY=python"
"%ILLAMA_PY%" -B "%~dp0illama.py" --no-browser --console
set "ILLAMA_SERVER_RESULT=%ERRORLEVEL%"
if defined ILLAMA_SERVER_EXIT_FILE >"%ILLAMA_SERVER_EXIT_FILE%" echo %ILLAMA_SERVER_RESULT%
echo.
echo [illama] 서버가 종료되었습니다. 종료 코드: %ILLAMA_SERVER_RESULT%
exit /b %ILLAMA_SERVER_RESULT%
