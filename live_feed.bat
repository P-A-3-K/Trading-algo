@echo off
rem QuantLab live feed (read-only) for the QuantLab Live app. Runs on the TRADING SERVER next to MT5.
rem Listens only on this server's Tailscale address (private network), never on the open internet.
cd /d "%~dp0"
set TSIP=
for /f %%i in ('tailscale ip -4') do set TSIP=%%i
if "%TSIP%"=="" (
  echo Tailscale is not running on this server: install it and log in first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m quantlab.live_feed --host %TSIP%
