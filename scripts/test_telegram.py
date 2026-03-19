"""텔레그램 봇 연동 테스트.

사용법: python scripts/test_telegram.py
"""

from __future__ import annotations

import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.notification.telegram import send_test_message, BOT_TOKEN, CHAT_ID

if not BOT_TOKEN or not CHAT_ID:
    print("[X] .env 파일에 TELEGRAM_BOT_TOKEN과 TELEGRAM_CHAT_ID를 설정해주세요.")
    print()
    print("  TELEGRAM_BOT_TOKEN=7123456789:AAH...")
    print("  TELEGRAM_CHAT_ID=123456789")
    sys.exit(1)

print(f"Bot Token: {'설정됨' if BOT_TOKEN else '미설정'}")
print(f"Chat ID: {'설정됨' if CHAT_ID else '미설정'}")
print()
print("테스트 메시지 전송 중...")

if send_test_message():
    print("[OK] 성공! 텔레그램을 확인해주세요.")
else:
    print("[FAIL] 전송 실패. 토큰과 Chat ID를 확인해주세요.")
    sys.exit(1)
