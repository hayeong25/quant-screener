@echo off
REM Quant Screener - KR Scheduled Task Runner
REM Runs at 08:00 via Windows Task Scheduler (before KRX open)
REM Usage: run_scheduled_kr.bat [--force]

set "WORKDIR=%~dp0.."
where python >nul 2>&1
if %errorlevel%==0 (set PYTHON=python) else (set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe)

cd /d "%WORKDIR%"
set PYTHONIOENCODING=utf-8

if not exist output mkdir output

REM Log rotation: delete if over 2MB
%PYTHON% -c "from pathlib import Path;[p.unlink() for p in [Path('output/scheduled_run_KR.log'),Path('output/scheduled_skip.log')] if p.exists() and p.stat().st_size>2*1024*1024]" 2>nul

REM Skip if meta_KR.json was modified within last 2 hours
if "%1"=="--force" goto run
%PYTHON% -c "import time;from pathlib import Path;m=Path('output/meta_KR.json');exit(0 if not m.exists() or time.time()-m.stat().st_mtime>7200 else 1)" 2>nul
if errorlevel 1 (
    echo [%date% %time%] SKIP - KR ran within 2h >> output\scheduled_skip.log
    exit /b 0
)

:run
set LOG=output\scheduled_run_KR.log

echo. >> "%LOG%"
echo [%date% %time%] === KR START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --market KR --once >> "%LOG%" 2>&1
set EC=%errorlevel%
echo [%date% %time%] === KR END (exitcode=%EC%) === >> "%LOG%" 2>&1

REM Dashboard health check: watchdog 미실행 시 자동 복구
wscript.exe "%WORKDIR%\scripts\start_dashboard.vbs"
