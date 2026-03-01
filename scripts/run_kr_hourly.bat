@echo off
REM Quant Screener - KR 장중 1시간마다 텔레그램 알림
REM Windows Task Scheduler에서 PC 로그온 시 자동 시작 (상주 프로세스)
REM KRX 09:00~15:30 KST 동안 1시간마다 실시간 타이밍 알림 전송
REM 장 마감 시에는 60초마다 장 개장 체크

set WORKDIR=C:\workspace\[Project] Quant Screener
set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe

cd /d "%WORKDIR%"
set PYTHONIOENCODING=utf-8

if not exist output mkdir output

set LOG=output\kr_hourly.log

REM Log rotation: 2MB 초과 시 이전 로그 삭제 후 새로 시작
%PYTHON% -c "from pathlib import Path;p=Path('output/kr_hourly.log');p.unlink() if p.exists() and p.stat().st_size>2*1024*1024 else None" 2>nul

echo [%date% %time%] === KR HOURLY START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --kr-hourly >> "%LOG%" 2>&1
echo [%date% %time%] === KR HOURLY STOPPED === >> "%LOG%" 2>&1
