@echo off
REM ===================================================
REM Quant Screener — Windows 작업 스케줄러용 배치 파일
REM 트리거: 매일 오전 9시, 오후 8시 + PC 로그온 시
REM 로그온 시에는 마지막 실행이 2시간 이상 전인 경우에만 실행
REM ===================================================

set WORKDIR=C:\workspace\[Project] Quant Screener
set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe

cd /d "%WORKDIR%"

if not exist output mkdir output

REM 로그온 트리거일 때: 최근 실행 여부 체크 (meta.json 수정시간 기준)
REM 스케줄 트리거(9시/20시)는 항상 실행
%PYTHON% -c "import json,time;from pathlib import Path;m=Path('output/meta.json');exit(0 if not m.exists() or time.time()-m.stat().st_mtime>7200 else 1)" 2>nul
if errorlevel 1 (
    echo [%date% %time%] SKIP: 최근 2시간 내 실행 기록 있음 >> output\scheduled_skip.log
    exit /b 0
)

for /f "tokens=1-3 delims=/ " %%a in ('date /t') do set DT=%%a%%b%%c
for /f "tokens=1-2 delims=: " %%a in ('time /t') do set TM=%%a%%b
set LOG=output\scheduled_run_%DT%_%TM%.log

echo [%date% %time%] === START === >> "%LOG%" 2>&1
%PYTHON% scripts\auto_screener.py --once >> "%LOG%" 2>&1
set EC=%errorlevel%
echo [%date% %time%] === END (exitcode=%EC%) === >> "%LOG%" 2>&1
