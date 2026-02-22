@echo off
REM Quant Screener - Windows Task Scheduler 등록
REM 관리자 권한으로 실행 필요
REM VBS 래퍼를 통해 CMD 창 없이 백그라운드 실행

REM US: 매일 09:00, 20:00
schtasks /create /tn "QuantScreener_US_AM" /tr "wscript.exe \"C:\workspace\[Project] Quant Screener\scripts\run_scheduled.vbs\"" /sc daily /st 09:00 /f
schtasks /create /tn "QuantScreener_US_PM" /tr "wscript.exe \"C:\workspace\[Project] Quant Screener\scripts\run_scheduled.vbs\"" /sc daily /st 20:00 /f

REM KR: 매일 08:00 (KRX 개장 전)
schtasks /create /tn "QuantScreener_KR" /tr "wscript.exe \"C:\workspace\[Project] Quant Screener\scripts\run_scheduled_kr.vbs\"" /sc daily /st 08:00 /f

REM KR 장중 1시간 알림: PC 로그온 시 자동 시작
schtasks /create /tn "QuantScreener_KR_Hourly" /tr "wscript.exe \"C:\workspace\[Project] Quant Screener\scripts\run_kr_hourly.vbs\"" /sc onlogon /f

echo.
echo === 등록 완료 (CMD 창 없이 백그라운드 실행) ===
echo QuantScreener_US_AM    : 매일 09:00 (US 스크리닝)
echo QuantScreener_US_PM    : 매일 20:00 (US 스크리닝)
echo QuantScreener_KR       : 매일 08:00 (KR 스크리닝)
echo QuantScreener_KR_Hourly: PC 로그온 시 (KR 장중 1시간 알림)
pause
