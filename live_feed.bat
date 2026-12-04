@echo off
rem QuantLab live feed (read-only) for the QuantLab Live app. Runs on the TRADING SERVER next to MT5.
rem Listens only on this server's Tailscale address (private network), never on the open internet.
rem   live_feed.bat              finds the Tailscale address itself
rem   live_feed.bat 100.x.y.z    uses the address you give
cd /d "%~dp0"
set TSIP=%1
set TSEXE=tailscale
if exist "%ProgramFiles%\Tailscale\tailscale.exe" set TSEXE="%ProgramFiles%\Tailscale\tailscale.exe"
if "%TSIP%"=="" for /f "tokens=1" %%i in ('call %TSEXE% ip -4 2^>nul') do set TSIP=%%i
echo %TSIP% | findstr /r "^100\.[0-9]*\.[0-9]*\.[0-9]*" >nul
if errorlevel 1 (
  echo Could not find this server's Tailscale address ^(got: "%TSIP%"^).
  echo Open the Tailscale tray menu, copy "This device" ^(100.x.y.z^) and run:  live_feed.bat 100.x.y.z
  pause
  exit /b 1
)
echo Tailscale address: %TSIP%
".venv\Scripts\python.exe" -m quantlab.live_feed --host %TSIP%
