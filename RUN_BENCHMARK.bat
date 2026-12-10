@echo off
rem Benchmark v2 for the paper: split by photo, the app learner, the same streams for every setting. Needs RUN_EVAL to have run once.
cd /d "%~dp0"
if not exist reports mkdir reports
echo Running. About 10-20 minutes. Progress is written to reports\bench_log.txt
.venv\Scripts\python.exe -u evaluation\run_benchmark.py %* > reports\bench_log.txt 2>&1
powershell -NoProfile -Command "Get-Content reports\bench_log.txt -Tail 20"
echo.
echo Finished. You can close this window.
pause
