@echo off
REM Quant Screener - US Hourly Pipeline (NYSE 09:30~16:00 ET)
REM Runs full pipeline every hour during NYSE trading hours

set "WORKDIR=%~dp0.."
where python >nul 2>&1
if %errorlevel%==0 (set PYTHON=python) else (set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe)

cd /d "%WORKDIR%"
set PYTHONIOENCODING=utf-8

if not exist output mkdir output

set LOG=output\us_hourly.log

REM Log rotation: delete if over 2MB
%PYTHON% -c "from pathlib import Path;p=Path('output/us_hourly.log');p.unlink() if p.exists() and p.stat().st_size>2*1024*1024 else None" 2>nul

echo [%date% %time%] === US HOURLY START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --us-hourly >> "%LOG%" 2>&1
echo [%date% %time%] === US HOURLY STOPPED === >> "%LOG%" 2>&1

REM Dashboard health check: watchdog 미실행 시 자동 복구
wscript.exe "%WORKDIR%\scripts\start_dashboard.vbs"
