"""estimate_sell_date 커버리지 — 전체 미테스트 함수."""

import pandas as pd
import numpy as np
import re
import pytest
from datetime import datetime, timedelta


def _make_ts(n=60, base=100.0, vol=0.02):
    """가격 시계열 생성."""
    idx = pd.bdate_range("2025-01-01", periods=n)
    np.random.seed(42)
    returns = np.random.normal(0, vol, n)
    prices = base * np.cumprod(1 + returns)
    return pd.Series(prices, index=idx)


class TestEstimateSellDate:
    """timing.py estimate_sell_date 전체 분기 테스트."""

    def test_long_term_returns_empty(self):
        """장기보유 스타일 → 빈 문자열."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts()
        result = estimate_sell_date("장기보유", ts)
        assert result == ""

    def test_short_ts_returns_empty(self):
        """len(ts) < 10 → 빈 문자열."""
        from src.scoring.timing import estimate_sell_date
        ts = pd.Series([100.0] * 5, index=pd.bdate_range("2025-01-01", periods=5))
        result = estimate_sell_date("단타", ts)
        assert result == ""

    def test_danta_rsi_oversold(self):
        """단타 + RSI <= 30 → hold_days=3."""
        from src.scoring.timing import estimate_sell_date
        # 급락 시계열 (RSI 과매도 유발)
        idx = pd.bdate_range("2025-01-01", periods=60)
        prices = np.concatenate([np.linspace(100, 100, 30), np.linspace(100, 60, 30)])
        ts = pd.Series(prices, index=idx)
        result = estimate_sell_date("단타", ts)
        assert re.match(r"\d{2}/\d{2}", result), f"Expected MM/DD format, got {result}"

    def test_danta_high_volatility(self):
        """단타 + 고변동성(vol > 0.40) → hold_days=2."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts(n=60, vol=0.05)  # 일간 5% → 연간 ~79%
        result = estimate_sell_date("단타", ts)
        assert re.match(r"\d{2}/\d{2}", result)

    def test_danta_moderate_rsi(self):
        """단타 + RSI 30~40 → hold_days=4."""
        from src.scoring.timing import estimate_sell_date
        # 완만한 하락 (RSI ~35-40)
        idx = pd.bdate_range("2025-01-01", periods=60)
        prices = np.concatenate([np.linspace(100, 95, 30), np.linspace(95, 85, 30)])
        ts = pd.Series(prices, index=idx)
        result = estimate_sell_date("단타", ts)
        assert re.match(r"\d{2}/\d{2}", result)

    def test_danta_default(self):
        """단타 + 일반 조건 → hold_days=5."""
        from src.scoring.timing import estimate_sell_date
        # 안정적 상승 (RSI > 40, 낮은 변동성)
        ts = _make_ts(n=60, vol=0.01)
        result = estimate_sell_date("단타", ts)
        assert re.match(r"\d{2}/\d{2}", result)

    def test_swing_rsi_oversold(self):
        """스윙 + RSI <= 35 → hold_days=7."""
        from src.scoring.timing import estimate_sell_date
        idx = pd.bdate_range("2025-01-01", periods=60)
        prices = np.concatenate([np.linspace(100, 100, 30), np.linspace(100, 65, 30)])
        ts = pd.Series(prices, index=idx)
        result = estimate_sell_date("스윙(1~4주)", ts)
        assert re.match(r"\d{2}/\d{2}", result)

    def test_swing_strong_momentum(self):
        """스윙 + score_momentum >= 65 → hold_days=20."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts(n=60, vol=0.01)
        result = estimate_sell_date("스윙(1~4주)", ts, factor_scores={"score_momentum": 70})
        assert re.match(r"\d{2}/\d{2}", result)

    def test_swing_high_volatility(self):
        """스윙 + 고변동성 → hold_days=10."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts(n=60, vol=0.04)  # ~63% 연간 변동성
        result = estimate_sell_date("스윙(1~4주)", ts, factor_scores={"score_momentum": 40})
        assert re.match(r"\d{2}/\d{2}", result)

    def test_swing_strong_fundamentals(self):
        """스윙 + 펀더멘탈 강함 → hold_days=15."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts(n=60, vol=0.015)
        result = estimate_sell_date("스윙(1~4주)", ts, factor_scores={
            "score_momentum": 50,
            "score_quality": 70,
            "score_value": 60,
            "score_growth": 55,
        })
        assert re.match(r"\d{2}/\d{2}", result)

    def test_swing_default(self):
        """스윙 + 기본 조건 → hold_days=12."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts(n=60, vol=0.015)
        result = estimate_sell_date("스윙(1~4주)", ts, factor_scores={
            "score_momentum": 50,
            "score_quality": 40,
            "score_value": 40,
            "score_growth": 40,
        })
        assert re.match(r"\d{2}/\d{2}", result)

    def test_date_format_valid(self):
        """반환값이 유효한 MM/DD 형식."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts()
        result = estimate_sell_date("단타", ts)
        month, day = result.split("/")
        assert 1 <= int(month) <= 12
        assert 1 <= int(day) <= 31

    def test_none_factor_scores(self):
        """factor_scores=None 시 기본값 사용."""
        from src.scoring.timing import estimate_sell_date
        ts = _make_ts()
        result = estimate_sell_date("스윙(1~4주)", ts, factor_scores=None)
        assert re.match(r"\d{2}/\d{2}", result)
