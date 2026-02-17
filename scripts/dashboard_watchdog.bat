@echo off
REM Dashboard Watchdog - auto-restart Streamlit if it crashes

set PYTHON=C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe
set WORKDIR=C:\workspace\[Project] Quant Screener

cd /d "%WORKDIR%"

:loop
%PYTHON% -m streamlit run src\reporting\dashboard.py --server.port 8501 --server.headless true
echo [%date% %time%] Dashboard stopped. Restarting in 5 seconds... >> output\dashboard_watchdog.log
timeout /t 5 /nobreak >nul
goto loop
