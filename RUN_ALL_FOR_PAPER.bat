@echo off
rem Everything the paper needs, in one go: benchmark v2, keypoint comparison, and the new exe. About 1 hour.
cd /d "%~dp0"
if not exist reports mkdir reports
echo [1/4] Benchmark v2 (about 15 min). Log: reports\bench_log.txt
.venv\Scripts\python.exe -u evaluation\run_benchmark.py > reports\bench_log.txt 2>&1
echo [2/4] Hand keypoints for every crop (about 30 min). Log: reports\landmarks_log.txt
.venv\Scripts\python.exe -u evaluation\run_landmarks.py > reports\landmarks_log.txt 2>&1
echo [3/4] Keypoint comparison (about 10 min). Log: reports\bench_landmarks_log.txt
.venv\Scripts\python.exe -u evaluation\run_benchmark.py --features landmarks > reports\bench_landmarks_log.txt 2>&1
echo [4/4] Building SkyTrAIner.exe (about 10 min)
.venv\Scripts\python.exe -u scripts\build_exe.py
echo.
echo Finished. You can close this window.
pause
