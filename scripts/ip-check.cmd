@echo off
chcp 65001 >nul
"C:\Program Files\Tailscale\tailscale.exe" status > "%~dp0..\logs\진단\ip-check.txt" 2>&1
echo ---- >> "%~dp0..\logs\진단\ip-check.txt"
"C:\Program Files\Tailscale\tailscale.exe" ip -4 >> "%~dp0..\logs\진단\ip-check.txt" 2>&1
echo ---- >> "%~dp0..\logs\진단\ip-check.txt"
ipconfig >> "%~dp0..\logs\진단\ip-check.txt" 2>&1
