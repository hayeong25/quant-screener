"""Windows Task Scheduler에 Quant Screener 작업을 등록한다.

관리자 권한으로 실행 필요:
  python scripts/register_tasks.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

# 프로젝트 루트 경로 동적 구성 (이동성 보장)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Python 실행 경로 (현재 인터프리터 자동 감지)
import sys
PYTHON = Path(sys.executable)
AUTO_SCREENER = PROJECT_ROOT / "scripts" / "auto_screener.py"

# Task Scheduler 작업 정의 (경로는 동적으로 구성)
def _make_tasks():
    """경로를 동적으로 구성하여 Task Scheduler 작업 목록 생성.

    VBS→bat 체인은 경로에 [Project] 등 특수문자가 있으면 cmd.exe 파싱 실패하므로,
    python.exe 직접 호출 또는 VBS→pythonw.exe 직접 호출 방식을 사용한다.
    """
    return [
        {
            "name": "QuantScreener_US_Morning",
            "desc": "US 스크리닝 (오전 9시)",
            "tr": f'"{PYTHON}" "{AUTO_SCREENER}" --once --market US',
            "sc": "daily",
            "st": "09:00",
        },
        {
            "name": "QuantScreener_US_Evening",
            "desc": "US 스크리닝 (오후 8시)",
            "tr": f'"{PYTHON}" "{AUTO_SCREENER}" --once --market US',
            "sc": "daily",
            "st": "20:00",
        },
        {
            "name": "QuantScreener_KR_Pipeline",
            "desc": "KR 스크리닝 (오전 9시)",
            "tr": f'"{PYTHON}" "{AUTO_SCREENER}" --once --market KR',
            "sc": "daily",
            "st": "09:00",
        },
        {
            "name": "QuantScreener_KR_Hourly",
            "desc": "KR 장중 1시간 알림 (매일 08:50)",
            "tr": f'wscript.exe "{SCRIPTS_DIR / "run_kr_hourly.vbs"}"',
            "sc": "daily",
            "st": "08:50",
        },
        {
            "name": "QuantScreener_US_Hourly",
            "desc": "US 장중 1시간 알림 (매일 22:30)",
            "tr": f'wscript.exe "{SCRIPTS_DIR / "run_us_hourly.vbs"}"',
            "sc": "daily",
            "st": "22:30",
        },
        {
            "name": "QuantScreener_Dashboard",
            "desc": "대시보드 watchdog (로그온 시 자동 시작)",
            "tr": f'wscript.exe "{SCRIPTS_DIR / "start_dashboard.vbs"}"',
            "sc": "onlogon",
            "st": None,
        },
    ]

TASKS = _make_tasks()


def _regenerate_vbs_files():
    """VBS 런처 파일을 현재 Python 경로로 재생성한다."""
    pythonw = PYTHON.parent / "pythonw.exe"
    if not pythonw.exists():
        pythonw = PYTHON  # fallback to python.exe
    vbs_configs = {
        "run_kr_hourly.vbs": f'--kr-hourly',
        "run_us_hourly.vbs": f'--us-hourly',
    }
    for vbs_name, args in vbs_configs.items():
        vbs_path = SCRIPTS_DIR / vbs_name
        content = (
            f'Set WshShell = CreateObject("WScript.Shell")\n'
            f'WshShell.CurrentDirectory = "{PROJECT_ROOT}"\n'
            f'WshShell.Run """{pythonw}"" ""{AUTO_SCREENER}"" {args}", 0, False\n'
        )
        vbs_path.write_text(content, encoding="utf-8")
        print(f"  VBS 재생성: {vbs_name}")


def register():
    _regenerate_vbs_files()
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
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print("  ✓ 성공")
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
                capture_output=True, text=True,
            )
            status = "등록됨" if result.returncode == 0 else "미등록"
        except (FileNotFoundError, OSError):
            status = "확인 불가"
        print(f"  {task['name']}: {status}")


if __name__ == "__main__":
    register()
