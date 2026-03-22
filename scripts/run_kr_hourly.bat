@echo off
REM Quant Screener - KR Hourly Pipeline (KRX 09:00~15:30 KST)
REM Runs full pipeline every hour during KRX trading hours

set "WORKDIR=%~dp0.."
where python >nul 2>&1
if %errorlevel%==0 (set PYTHON=python) else (set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe)

cd /d "%WORKDIR%"
set PYTHONIOENCODING=utf-8

if not exist output mkdir output

set LOG=output\kr_hourly.log

REM Log rotation: delete if over 2MB
%PYTHON% -c "from pathlib import Path;p=Path('output/kr_hourly.log');p.unlink() if p.exists() and p.stat().st_size>2*1024*1024 else None" 2>nul

echo [%date% %time%] === KR HOURLY START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --kr-hourly >> "%LOG%" 2>&1
echo [%date% %time%] === KR HOURLY STOPPED === >> "%LOG%" 2>&1

REM Dashboard health check: watchdog 미실행 시 자동 복구
wscript.exe "%WORKDIR%\scripts\start_dashboard.vbs"
