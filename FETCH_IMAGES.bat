@echo off
rem Downloads only the HaGRID images the evaluation needs (about 62,000). Can be stopped and run again.
cd /d "%~dp0"
if not exist reports mkdir reports
.venv\Scripts\python.exe scripts\fetch_subset.py
echo.
echo You can close this window.
pause
