Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "C:\workspace\[Project] Quant Screener"
WshShell.Run "C:\Users\hayeo\AppData\Local\Programs\Python\Python312\python.exe -m streamlit run src\reporting\dashboard.py --server.port 8501 --server.headless true", 0, False
