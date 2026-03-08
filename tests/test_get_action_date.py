"""_get_action_date() 함수 테스트 — 매매 실행 권장일 반환 로직 검증.

함수가 내부에서 from datetime import datetime 하므로,
datetime 모듈의 datetime 클래스 자체를 패치하여 now()를 제어한다.
"""

from contextlib import contextmanager
from datetime import datetime as real_dt, timedelta, timezone
from unittest.mock import MagicMock, patch
import datetime as dt_mod

import pandas as pd
import pytest


# ──────────────────────────────────────────────────────────────
# 헬퍼
# ──────────────────────────────────────────────────────────────
@contextmanager
def _fake_now(fake_utc):
    """datetime.datetime.now()를 fake_utc로 고정."""
    class FakeDatetime(real_dt):
        @classmethod
        def now(cls, tz=None):
            return fake_utc if tz else fake_utc.replace(tzinfo=None)

    FakeDatetime.min = real_dt.min
    FakeDatetime.max = real_dt.max

    old = dt_mod.datetime
    dt_mod.datetime = FakeDatetime
    try:
        yield
    finally:
        dt_mod.datetime = old


def _mock_ecals(is_session=False, is_open=False, next_session=None):
    """exchange_calendars mock을 생성."""
    cal = MagicMock()
    cal.is_session.return_value = is_session
    cal.is_open_on_minute.return_value = is_open
    if next_session is not None:
        cal.date_to_session.return_value = pd.Timestamp(next_session)
    else:
        cal.date_to_session.side_effect = ValueError("out of range")

    ecals = MagicMock()
    ecals.get_calendar.return_value = cal
    return ecals, cal


# ──────────────────────────────────────────────────────────────
# 1. 장중 → 오늘 반환
# ──────────────────────────────────────────────────────────────
class TestDuringSession:
    def test_us_open_returns_today(self):
        """US 장중이면 오늘 날짜."""
        ecals, cal = _mock_ecals(is_session=True, is_open=True)

        # 2026-03-11 수요일 15:00 UTC
        fake = real_dt(2026, 3, 11, 15, 0, 0, tzinfo=timezone.utc)
        with _fake_now(fake), patch.dict("sys.modules", {"exchange_calendars": ecals}):
            from src.notification.telegram import _get_action_date
            result = _get_action_date("US")

        assert result == "03/11(수)"

    def test_kr_open_returns_today(self):
        """KR 장중이면 오늘 날짜 + XKRX 사용."""
        ecals, cal = _mock_ecals(is_session=True, is_open=True)

        # 2026-03-11 수요일 02:00 UTC (한국 11:00)
        fake = real_dt(2026, 3, 11, 2, 0, 0, tzinfo=timezone.utc)
        with _fake_now(fake), patch.dict("sys.modules", {"exchange_calendars": ecals}):
            from src.notification.telegram import _get_action_date
            result = _get_action_date("KR")

        assert result == "03/11(수)"
        ecals.get_calendar.assert_called_with("XKRX")


# ──────────────────────────────────────────────────────────────
# 2. 장 마감 후 → 다음 거래일
# ──────────────────────────────────────────────────────────────
class TestAfterClose:
    def test_after_close_returns_next_trading_day(self):
        """장 마감 후 → 다음 거래일."""
        ecals, cal = _mock_ecals(
            is_session=True, is_open=False, next_session="2026-03-12"
        )

        fake = real_dt(2026, 3, 11, 22, 0, 0, tzinfo=timezone.utc)
        with _fake_now(fake), patch.dict("sys.modules", {"exchange_calendars": ecals}):
            from src.notification.telegram import _get_action_date
            result = _get_action_date("US")

        assert result == "03/12(목)"

    def test_holiday_skips_to_next_session(self):
        """공휴일 → 다음 거래일(월)."""
        ecals, cal = _mock_ecals(
            is_session=False, next_session="2026-03-16"
        )

        # 2026-03-13 금요일 (공휴일 가정)
        fake = real_dt(2026, 3, 13, 10, 0, 0, tzinfo=timezone.utc)
        with _fake_now(fake), patch.dict("sys.modules", {"exchange_calendars": ecals}):
            from src.notification.telegram import _get_action_date
            result = _get_action_date("US")

        assert result == "03/16(월)"


# ──────────────────────────────────────────────────────────────
# 3. date_to_session 예외 → 평일 fallback
# ──────────────────────────────────────────────────────────────
class TestSessionFallback:
    def test_date_to_session_error_uses_weekday_fallback(self):
        """date_to_session 실패 시 평일 기준 fallback."""
        ecals, cal = _mock_ecals(is_session=False, next_session=None)

        # 2026-03-13 금요일 22:00 UTC → 내일 3/14 토 → 3/16 월
        fake = real_dt(2026, 3, 13, 22, 0, 0, tzinfo=timezone.utc)
        with _fake_now(fake), patch.dict("sys.modules", {"exchange_calendars": ecals}):
            from src.notification.telegram import _get_action_date
            result = _get_action_date("US")

        assert result == "03/16(월)"


# ──────────────────────────────────────────────────────────────
# 4. exchange_calendars 미설치 → 평일 fallback
# ──────────────────────────────────────────────────────────────
class TestNoExchangeCalendars:
    def test_import_error_uses_weekday_fallback(self):
        """exchange_calendars import 실패 시 평일 fallback."""
        # 2026-03-11 수요일
        fake = real_dt(2026, 3, 11, 10, 0, 0, tzinfo=timezone.utc)

        failing_ecals = MagicMock()
        failing_ecals.get_calendar.side_effect = Exception("not installed")

        with _fake_now(fake), patch.dict("sys.modules", {"exchange_calendars": failing_ecals}):
            from src.notification.telegram import _get_action_date
            result = _get_action_date("US")

        assert "03/11" in result
        assert "(수)" in result

    def test_weekend_skipped_on_fallback(self):
        """fallback에서 주말을 건너뛰어 월요일 반환."""
        # 2026-03-14 토요일
        fake = real_dt(2026, 3, 14, 10, 0, 0, tzinfo=timezone.utc)

        failing_ecals = MagicMock()
        failing_ecals.get_calendar.side_effect = Exception("not installed")

        with _fake_now(fake), patch.dict("sys.modules", {"exchange_calendars": failing_ecals}):
            from src.notification.telegram import _get_action_date
            result = _get_action_date("US")

        # 토→ 건너뛰기; fallback에서 now.date()가 토요일이면 월까지
        assert "(월)" in result
