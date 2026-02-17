Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "C:\workspace\[Project] Quant Screener"
WshShell.Run "cmd /c scripts\dashboard_watchdog.bat", 0, False
