"""Windows Task Scheduler에 Quant Screener 작업을 등록한다.

관리자 권한으로 실행 필요:
  python scripts/register_tasks.py
"""

import subprocess


TASKS = [
    {
        "name": "QuantScreener_US_AM",
        "desc": "US 스크리닝 (오전 9시)",
        "tr": r'wscript.exe "C:\workspace\[Project] Quant Screener\scripts\run_scheduled_us.vbs"',
        "sc": "daily",
        "st": "09:00",
    },
    {
        "name": "QuantScreener_US_PM",
        "desc": "US 스크리닝 (오후 8시)",
        "tr": r'wscript.exe "C:\workspace\[Project] Quant Screener\scripts\run_scheduled_us.vbs"',
        "sc": "daily",
        "st": "20:00",
    },
    {
        "name": "QuantScreener_KR",
        "desc": "KR 스크리닝 (오전 8시)",
        "tr": r'wscript.exe "C:\workspace\[Project] Quant Screener\scripts\run_scheduled_kr.vbs"',
        "sc": "daily",
        "st": "08:00",
    },
    {
        "name": "QuantScreener_KR_Hourly",
        "desc": "KR 장중 1시간 알림 (매일 08:50)",
        "tr": r'wscript.exe "C:\workspace\[Project] Quant Screener\scripts\run_kr_hourly.vbs"',
        "sc": "daily",
        "st": "08:50",
    },
    {
        "name": "QuantScreener_US_Hourly",
        "desc": "US 장중 1시간 알림 (매일 22:30)",
        "tr": r'wscript.exe "C:\workspace\[Project] Quant Screener\scripts\run_us_hourly.vbs"',
        "sc": "daily",
        "st": "22:30",
    },
    {
        "name": "QuantScreener_Dashboard",
        "desc": "대시보드 watchdog (로그온 + 스케줄 태스크에서 헬스체크)",
        "tr": r'wscript.exe "C:\workspace\[Project] Quant Screener\scripts\start_dashboard.vbs"',
        "sc": "onlogon",
        "st": None,
    },
]


def register():
    for task in TASKS:
        cmd = [
            "schtasks", "/create",
            "/tn", task["name"],
            "/tr", task["tr"],
            "/sc", task["sc"],
            "/f",
        ]
        if task.get("st"):
            cmd.extend(["/st", task["st"]])
        if task.get("mo"):
            cmd.extend(["/mo", task["mo"]])

        print(f"등록 중: {task['name']} — {task['desc']}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, shell=True)
            if result.returncode == 0:
                print(f"  ✓ 성공")
            else:
                err = result.stderr.strip() or result.stdout.strip()
                print(f"  ✗ 실패: {err}")
        except (FileNotFoundError, OSError) as e:
            print(f"  ✗ subprocess 오류: {e}")

    print("\n=== 등록 상태 확인 ===")
    for task in TASKS:
        try:
            result = subprocess.run(
                ["schtasks", "/query", "/tn", task["name"]],
                capture_output=True, text=True, shell=True,
            )
            status = "등록됨" if result.returncode == 0 else "미등록"
        except (FileNotFoundError, OSError):
            status = "확인 불가"
        print(f"  {task['name']}: {status}")


if __name__ == "__main__":
    register()
