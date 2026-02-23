@echo off
REM Quant Screener - US Hourly Pipeline (NYSE 09:30~16:00 ET)
REM Windows Task Scheduler: PC logon auto-start (resident process)
REM Runs full pipeline every hour during NYSE trading hours

set WORKDIR=C:\workspace\[Project] Quant Screener
set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe

cd /d "%WORKDIR%"

if not exist output mkdir output

set LOG=output\us_hourly.log

echo [%date% %time%] === US HOURLY START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --us-hourly >> "%LOG%" 2>&1
echo [%date% %time%] === US HOURLY STOPPED === >> "%LOG%" 2>&1
