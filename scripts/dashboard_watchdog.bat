@echo off
REM Dashboard Watchdog - auto-restart Streamlit if it crashes
REM Exponential backoff: 5s → 10s → 20s → ... → max 300s
REM Max consecutive failures: 20 (then exit)

set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe
set WORKDIR=C:\workspace\[Project] Quant Screener

cd /d "%WORKDIR%"
set PYTHONIOENCODING=utf-8

if not exist output mkdir output

REM Log rotation: 2MB 초과 시 이전 로그 삭제
%PYTHON% -c "from pathlib import Path;p=Path('output/dashboard_watchdog.log');p.unlink() if p.exists() and p.stat().st_size>2*1024*1024 else None" 2>nul

set DELAY=5
set FAILURES=0

:loop
%PYTHON% -m streamlit run src\reporting\dashboard.py --server.port 8501 --server.headless true
set EC=%errorlevel%
REM exitcode 0 = 정상 종료 (사용자 중지 등) → 카운터 리셋
if %EC%==0 (
    set DELAY=5
    set FAILURES=0
)
set /a FAILURES+=1
echo [%date% %time%] Dashboard stopped (failure #%FAILURES%). Restarting in %DELAY% seconds... >> output\dashboard_watchdog.log

REM Max consecutive failures reached — exit to avoid infinite loop
if %FAILURES% geq 20 (
    echo [%date% %time%] Max restart attempts reached (20). Exiting watchdog. >> output\dashboard_watchdog.log
    exit /b 1
)

timeout /t %DELAY% /nobreak >nul

REM Exponential backoff: double delay up to 300 seconds
set /a DELAY=%DELAY%*2
if %DELAY% gtr 300 set DELAY=300

goto loop
