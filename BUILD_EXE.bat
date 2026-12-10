@echo off
rem Builds the classroom app (SkyTrAIner.exe) and the zip for teachers.
cd /d "%~dp0"
if not exist reports mkdir reports
echo Building. This takes about 5-15 minutes. Progress is written to reports\build_log.txt
.venv\Scripts\python.exe -u scripts\build_exe.py
echo.
echo Finished. You can close this window.
pause
