@echo off
rem First-time setup on Windows. Double-click it (or START_HERE.bat).
rem Everything it prints is also saved in the "reports" folder.
setlocal
cd /d "%~dp0.."
if not exist reports mkdir reports

set PY=
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V
  )
)
if not defined PY (
  python -c "import sys; raise SystemExit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set PY=python
)
if not defined PY (
  echo.
  echo Python 3.10, 3.11 or 3.12 was not found on this computer.
  echo NO_SUITABLE_PYTHON > reports\pc_report.txt
  py -0p >> reports\pc_report.txt 2>&1
  python --version >> reports\pc_report.txt 2>&1
  choice /M "Install Python 3.12 now with winget"
  if errorlevel 2 goto :nopython
  winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
  echo.
  echo Python was installed. Close this window and double-click the file again.
  pause
  exit /b 0
)

echo Using %PY%
if not exist .venv (
  echo Creating the virtual environment...
  %PY% -m venv .venv
)
.venv\Scripts\python.exe scripts\setup_stage2.py
echo.
echo Finished. You can close this window.
pause
exit /b 0

:nopython
echo Nothing was installed. Install Python 3.12 from python.org and run this again.
pause
exit /b 1
