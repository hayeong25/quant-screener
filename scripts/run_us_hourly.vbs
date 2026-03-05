Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "C:\workspace\[Project] Quant Screener"
WshShell.Run """C:\Users\hayeo\AppData\Local\Programs\Python\Python312\pythonw.exe"" ""C:\workspace\[Project] Quant Screener\scripts\auto_screener.py"" --us-hourly", 0, False
