' Dashboard Watchdog Launcher
' Task Scheduler에서 10분 주기로 호출됨
' 이미 watchdog/streamlit이 실행 중이면 중복 방지하여 종료

Set WshShell = CreateObject("WScript.Shell")

' 이미 dashboard_watchdog.bat가 실행 중인지 체크
Set oExec = WshShell.Exec("cmd /c tasklist /v /fi ""imagename eq cmd.exe"" 2>nul | find /i ""dashboard_watchdog""")
sOutput = oExec.StdOut.ReadAll()
If InStr(sOutput, "dashboard_watchdog") > 0 Then
    WScript.Quit 0
End If

' Streamlit dashboard가 이미 실행 중인지 체크
Set oExec2 = WshShell.Exec("cmd /c tasklist /v /fi ""imagename eq python.exe"" 2>nul | find /i ""streamlit""")
sOutput2 = oExec2.StdOut.ReadAll()
If InStr(sOutput2, "streamlit") > 0 Then
    WScript.Quit 0
End If

' watchdog 시작 (hidden window)
WshShell.CurrentDirectory = "C:\workspace\[Project] Quant Screener"
WshShell.Run "cmd /c ""C:\workspace\[Project] Quant Screener\scripts\dashboard_watchdog.bat""", 0, False
