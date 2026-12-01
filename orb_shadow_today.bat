@echo off
rem Daily ORB filter verdicts in shadow mode (see quantlab/orb_shadow.py). Scheduled on the trading server.
cd /d "%~dp0"
if not exist "data\live" mkdir "data\live"
echo ==== %date% %time% >> "data\live\orb_shadow_run.log"
".venv\Scripts\python.exe" -m quantlab.orb_shadow today >> "data\live\orb_shadow_run.log" 2>&1
