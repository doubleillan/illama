@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Raon.ps1" -Mode dflash
if errorlevel 1 pause
