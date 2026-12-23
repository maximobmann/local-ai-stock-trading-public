@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
chcp 65001 >nul
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing local training environment. See docs\overnight.md
  pause
  exit /b 1
)
echo.
echo   AI STOCK TRADER    /    LOCAL RESEARCH
echo   --------------------------------------
echo   1   Start one session ^(up to 8 hours^)
echo   2   Resume latest incomplete work
echo   3   Show latest report
echo   4   Stop latest session
echo   5   Check data and GPU availability
echo   6   Start one CPU-only session
echo   Q   Quit
echo.
choice /C 123456Q /N /M "Select 1-6 or Q: "
if errorlevel 7 exit /b 0
if errorlevel 6 goto cpu
if errorlevel 5 goto check
if errorlevel 4 goto stop
if errorlevel 3 goto report
if errorlevel 2 goto resume
if errorlevel 1 goto train
exit /b 0
:train
"%PY%" -u overnight.py start
goto end
:resume
"%PY%" -u overnight.py resume
goto end
:cpu
"%PY%" -u overnight.py start --cpu
goto end
:check
"%PY%" overnight.py check
goto end
:report
"%PY%" overnight.py report
goto end
:stop
"%PY%" overnight.py stop
:end
echo.
pause
