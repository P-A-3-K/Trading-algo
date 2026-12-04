@echo off
rem QuantLab Live: the desktop app (reads the trading server's live feed). Double-click, or make a desktop shortcut.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m quantlab.live_app
