@echo off
REM Dashboard Watchdog - auto-restart Streamlit if it crashes
REM Exponential backoff: 5s → 10s → 20s → ... → 300s (5min)
REM 20회 연속 실패 시 10분 대기 후 카운터 리셋하여 재시도 (영구 종료 없음)

REM 동적 경로 탐지: 스크립트 위치에서 프로젝트 루트 추론
set "WORKDIR=%~dp0.."
REM Python 경로: PATH에서 탐색 (fallback: 로컬 설치)
where python >nul 2>&1
if %errorlevel%==0 (set PYTHON=python) else (set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe)

cd /d "%WORKDIR%"
set PYTHONIOENCODING=utf-8

if not exist output mkdir output

REM Log rotation: delete if over 2MB
%PYTHON% -c "from pathlib import Path;p=Path('output/dashboard_watchdog.log');p.unlink() if p.exists() and p.stat().st_size>2*1024*1024 else None" 2>nul

REM Streamlit already running? → exit (중복 방지)
REM Note: Remove encoding param to use system default (Windows handles tasklist output correctly)
%PYTHON% -c "import subprocess;r=subprocess.run(['tasklist','/v','/fo','csv'],capture_output=True,text=True);exit(0 if 'streamlit' in r.stdout.lower() else 1)" 2>nul
if %errorlevel%==0 (
    echo [%date% %time%] Streamlit already running. Exiting watchdog. >> output\dashboard_watchdog.log
    exit /b 0
)

set DELAY=5
set FAILURES=0

echo [%date% %time%] Watchdog started. >> output\dashboard_watchdog.log

:loop
REM __pycache__ 정리 — stale bytecode로 인한 크래시 방지
%PYTHON% -c "import shutil;from pathlib import Path;[shutil.rmtree(p) for p in Path('src').rglob('__pycache__')]" 2>nul

echo [%date% %time%] Starting dashboard... >> output\dashboard_watchdog.log
%PYTHON% -m streamlit run src\reporting\dashboard.py --server.port 8501 --server.headless true
set EC=%errorlevel%

REM exitcode 0 = normal stop -> reset counter; else increment failure count
if %EC%==0 (
    set DELAY=5
    set FAILURES=0
) else (
    set /a FAILURES+=1
)
echo [%date% %time%] Dashboard stopped (EC=%EC%, failure #%FAILURES%). Restarting in %DELAY%s... >> output\dashboard_watchdog.log

REM 20회 연속 실패 → 10분 대기 후 리셋 (영구 종료 안 함)
if %FAILURES% geq 20 (
    echo [%date% %time%] 20 consecutive failures. Cooling down 10 min then reset... >> output\dashboard_watchdog.log
    timeout /t 600 /nobreak >nul
    set DELAY=5
    set FAILURES=0
    goto loop
)

timeout /t %DELAY% /nobreak >nul

REM Exponential backoff: double delay up to 300 seconds
set /a DELAY=%DELAY%*2
if %DELAY% gtr 300 set DELAY=300

goto loop
