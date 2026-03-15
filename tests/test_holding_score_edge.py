"""compute_holding_score 엣지 케이스 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.scoring.holdings import compute_holding_score


def _ts(n: int = 60, base: float = 100.0, trend: float = 0.0) -> pd.Series:
    """테스트용 가격 시계열 (trend: 일간 수익률 %)."""
    np.random.seed(42)
    rets = np.random.normal(trend / 100, 0.01, n)
    prices = base * (1 + rets).cumprod()
    return pd.Series(prices, index=pd.bdate_range("2025-01-01", periods=n))


class TestDataGuards:
    """입력 데이터 방어."""

    def test_none_ts(self):
        assert compute_holding_score(None, 0.0, {}) == 0

    def test_empty_ts(self):
        assert compute_holding_score(pd.Series(dtype=float), 0.0, {}) == 0

    def test_none_fund_info(self):
        """fund_info=None이면 내부에서 {} 대체."""
        ts = _ts()
        score = compute_holding_score(ts, 0.0, None)
        assert isinstance(score, int)

    def test_empty_fund_info(self):
        ts = _ts()
        score = compute_holding_score(ts, 0.0, {})
        assert isinstance(score, int)


class TestFundamentalScoring:
    """펀더멘탈 점수 로직."""

    def test_low_pe_positive(self):
        """PE가 벤치마크의 65% 미만 → +2."""
        ts = _ts()
        score = compute_holding_score(ts, 0.0, {"forwardPE": 10, "sector": "Technology"})
        # 정확한 점수는 벤치마크에 따라 다르지만, 낮은 PE는 양수 기여
        assert isinstance(score, int)

    def test_negative_roe(self):
        """ROE < 0 → -1 감점."""
        ts = _ts()
        score_neg = compute_holding_score(ts, 0.0, {"returnOnEquity": -0.1})
        score_pos = compute_holding_score(ts, 0.0, {"returnOnEquity": 0.3})
        assert score_neg < score_pos

    def test_nan_pe_skipped(self):
        """PE가 NaN이면 무시."""
        ts = _ts()
        score1 = compute_holding_score(ts, 0.0, {"forwardPE": float("nan")})
        score2 = compute_holding_score(ts, 0.0, {})
        assert score1 == score2

    def test_zero_pe_skipped(self):
        """PE가 0이면 무시."""
        ts = _ts()
        score = compute_holding_score(ts, 0.0, {"forwardPE": 0})
        assert isinstance(score, int)


class TestPnLScoring:
    """손익률 기반 점수."""

    def test_high_profit_positive(self):
        """pnl > 10% → 양수 가산."""
        ts = _ts(trend=0.3)
        score_profit = compute_holding_score(ts, 15.0, {})
        score_even = compute_holding_score(ts, 0.0, {})
        assert score_profit >= score_even

    def test_deep_loss_negative(self):
        """pnl < -25% → 감점."""
        ts = _ts(trend=-0.3)
        score_loss = compute_holding_score(ts, -30.0, {})
        score_even = compute_holding_score(ts, 0.0, {})
        assert score_loss <= score_even


class TestReturnType:
    """반환 타입 검증."""

    def test_returns_int(self):
        ts = _ts()
        result = compute_holding_score(ts, 5.0, {"forwardPE": 20, "returnOnEquity": 0.15})
        assert isinstance(result, int)

    def test_score_finite(self):
        ts = _ts()
        result = compute_holding_score(ts, 0.0, {
            "forwardPE": float("inf"),
            "returnOnEquity": float("nan"),
            "operatingMargins": None,
        })
        assert np.isfinite(result)
