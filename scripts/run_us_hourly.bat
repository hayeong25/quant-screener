@echo off
REM Quant Screener - US Hourly Pipeline (NYSE 09:30~16:00 ET)
REM Windows Task Scheduler: PC logon auto-start (resident process)
REM Runs full pipeline every hour during NYSE trading hours

set WORKDIR=C:\workspace\[Project] Quant Screener
set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe

cd /d "%WORKDIR%"
set PYTHONIOENCODING=utf-8

if not exist output mkdir output

set LOG=output\us_hourly.log

REM Log rotation: 2MB 초과 시 이전 로그 삭제 후 새로 시작
%PYTHON% -c "from pathlib import Path;p=Path('output/us_hourly.log');p.unlink() if p.exists() and p.stat().st_size>2*1024*1024 else None" 2>nul

echo [%date% %time%] === US HOURLY START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --us-hourly >> "%LOG%" 2>&1
echo [%date% %time%] === US HOURLY STOPPED === >> "%LOG%" 2>&1
