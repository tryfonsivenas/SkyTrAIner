@echo off
rem Runs the simulated-student evaluation on the GPU (with the hand check). Needs FETCH_IMAGES to have finished.
cd /d "%~dp0"
echo Running. This takes about 30-60 minutes. Progress is written to reports\eval_log.txt
.venv\Scripts\python.exe -u evaluation\run_eval.py --gate %* > reports\eval_log.txt 2>&1
powershell -NoProfile -Command "Get-Content reports\eval_log.txt -Tail 40"
echo.
echo Finished. You can close this window.
pause
