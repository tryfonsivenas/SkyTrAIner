@echo off
rem Replays 2-second camera streams through the app's decision rule. Needs RUN_EVAL to have run first.
cd /d "%~dp0"
echo Running. This takes about 10-20 minutes. Progress is written to reports\streams_log.txt
.venv\Scripts\python.exe -u evaluation\run_streams.py %* > reports\streams_log.txt 2>&1
powershell -NoProfile -Command "Get-Content reports\streams_log.txt -Tail 30"
echo.
echo Finished. You can close this window.
pause
