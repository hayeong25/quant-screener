Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "C:\workspace\[Project] Quant Screener"
WshShell.Run "cmd /c ""C:\workspace\[Project] Quant Screener\scripts\run_kr_hourly.bat""", 0, False
