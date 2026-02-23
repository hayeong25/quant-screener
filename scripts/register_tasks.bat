@echo off
chcp 65001 >nul
REM Quant Screener - Windows Task Scheduler Registration
REM Run as Administrator

set "VBS_US=C:\workspace\[Project] Quant Screener\scripts\run_scheduled.vbs"
set "VBS_KR=C:\workspace\[Project] Quant Screener\scripts\run_scheduled_kr.vbs"
set "VBS_KRH=C:\workspace\[Project] Quant Screener\scripts\run_kr_hourly.vbs"
set "VBS_USH=C:\workspace\[Project] Quant Screener\scripts\run_us_hourly.vbs"

schtasks /create /tn "QuantScreener_US_AM" /tr "wscript.exe \"%VBS_US%\"" /sc daily /st 09:00 /f
schtasks /create /tn "QuantScreener_US_PM" /tr "wscript.exe \"%VBS_US%\"" /sc daily /st 20:00 /f
schtasks /create /tn "QuantScreener_KR" /tr "wscript.exe \"%VBS_KR%\"" /sc daily /st 08:00 /f
schtasks /create /tn "QuantScreener_KR_Hourly" /tr "wscript.exe \"%VBS_KRH%\"" /sc onlogon /f
schtasks /create /tn "QuantScreener_US_Hourly" /tr "wscript.exe \"%VBS_USH%\"" /sc onlogon /f

echo.
echo === Registration Complete (silent background execution) ===
echo QuantScreener_US_AM     : Daily 09:00 (US screening)
echo QuantScreener_US_PM     : Daily 20:00 (US screening)
echo QuantScreener_KR        : Daily 08:00 (KR screening)
echo QuantScreener_KR_Hourly : On logon (KR hourly alert)
echo QuantScreener_US_Hourly : On logon (US hourly full pipeline)
pause
