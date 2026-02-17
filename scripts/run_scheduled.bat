@echo off
REM Quant Screener - Scheduled Task Runner
REM Triggers: Daily 09:00, 20:00 + PC Logon (skip if ran within 2h)

set WORKDIR=C:\workspace\[Project] Quant Screener
set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe

cd /d "%WORKDIR%"

if not exist output mkdir output

REM Skip if meta.json was modified within last 2 hours
%PYTHON% -c "import time;from pathlib import Path;m=Path('output/meta.json');exit(0 if not m.exists() or time.time()-m.stat().st_mtime>7200 else 1)" 2>nul
if errorlevel 1 (
    echo [%date% %time%] SKIP >> output\scheduled_skip.log
    exit /b 0
)

set LOG=output\scheduled_run.log

echo. >> "%LOG%"
echo [%date% %time%] === START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --once >> "%LOG%" 2>&1
set EC=%errorlevel%
echo [%date% %time%] === END (exitcode=%EC%) === >> "%LOG%" 2>&1
