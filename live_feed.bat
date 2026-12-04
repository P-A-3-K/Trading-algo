@echo off
rem QuantLab live feed (read-only) for the QuantLab Live app (PC) and phone app. Runs on the TRADING SERVER.
rem The feed listens only on this computer (127.0.0.1); Tailscale publishes it over HTTPS inside your
rem private network (tailscale serve):  https://<this server>.<tailnet>.ts.net   (phone: .../app)
cd /d "%~dp0"
set TSEXE=tailscale
if exist "%ProgramFiles%\Tailscale\tailscale.exe" set TSEXE="%ProgramFiles%\Tailscale\tailscale.exe"
call %TSEXE% serve --bg 8765
if errorlevel 1 (
  echo.
  echo Tailscale could not publish the feed over HTTPS. If it printed a link, open it to turn on HTTPS
  echo certificates for your tailnet ^(once^), then run this file again.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m quantlab.live_feed --host 127.0.0.1
