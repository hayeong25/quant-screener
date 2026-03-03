Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "C:\workspace\[Project] Quant Screener"
WshShell.Run "cmd /c ""C:\workspace\[Project] Quant Screener\scripts\run_scheduled_kr.bat""", 0, False
