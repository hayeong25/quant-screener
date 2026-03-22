@echo off
chcp 65001 >nul
REM Quant Screener - Windows Task Scheduler Registration (legacy bat wrapper)
REM 권장: python scripts/register_tasks.py 사용 (경로 맹글링 없음)
REM Run as Administrator

set "SCRIPTS_DIR=%~dp0"
set "VBS_US=%SCRIPTS_DIR%run_scheduled_us.vbs"
set "VBS_KR=%SCRIPTS_DIR%run_scheduled_kr.vbs"
set "VBS_KRH=%SCRIPTS_DIR%run_kr_hourly.vbs"
set "VBS_USH=%SCRIPTS_DIR%run_us_hourly.vbs"
set "VBS_DASH=%SCRIPTS_DIR%start_dashboard.vbs"

schtasks /create /tn "QuantScreener_US_AM" /tr "wscript.exe \"%VBS_US%\"" /sc daily /st 09:00 /f
schtasks /create /tn "QuantScreener_US_PM" /tr "wscript.exe \"%VBS_US%\"" /sc daily /st 20:00 /f
schtasks /create /tn "QuantScreener_KR" /tr "wscript.exe \"%VBS_KR%\"" /sc daily /st 08:00 /f
schtasks /create /tn "QuantScreener_KR_Hourly" /tr "wscript.exe \"%VBS_KRH%\"" /sc daily /st 08:50 /f
schtasks /create /tn "QuantScreener_US_Hourly" /tr "wscript.exe \"%VBS_USH%\"" /sc daily /st 22:30 /f
schtasks /create /tn "QuantScreener_Dashboard" /tr "wscript.exe \"%VBS_DASH%\"" /sc onlogon /f

echo.
echo === Registration Complete (silent background execution) ===
echo QuantScreener_US_AM     : Daily 09:00 (US screening)
echo QuantScreener_US_PM     : Daily 20:00 (US screening)
echo QuantScreener_KR        : Daily 08:00 (KR screening)
echo QuantScreener_KR_Hourly : Daily 08:50 (KR hourly alert)
echo QuantScreener_US_Hourly : Daily 22:30 (US hourly full pipeline)
echo QuantScreener_Dashboard : On logon (dashboard watchdog)
pause
