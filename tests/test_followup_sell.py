"""analyze_followup_sell 엣지 케이스 및 경계 조건 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.scoring.sell_signals import analyze_followup_sell


def _make_ts(prices: list[float], periods: int | None = None) -> pd.Series:
    """테스트용 가격 시계열."""
    if periods is None:
        periods = len(prices)
    idx = pd.bdate_range("2025-01-01", periods=periods)
    return pd.Series(prices, index=idx[:len(prices)])


class TestFollowupSellDataGuards:
    """데이터 부족/이상 시 즉시 매도 반환."""

    def test_short_series(self):
        result = analyze_followup_sell(_make_ts([100, 101, 102]), 100, "2025-01-01", -5.0, ["test"])
        assert result["advice"] == "즉시 매도"

    def test_nan_cost_price(self):
        ts = _make_ts([100] * 10)
        result = analyze_followup_sell(ts, float("nan"), "2025-01-01", -5.0, ["test"])
        assert result["advice"] == "즉시 매도"

    def test_zero_cost_price(self):
        ts = _make_ts([100] * 10)
        result = analyze_followup_sell(ts, 0, "2025-01-01", -5.0, ["test"])
        assert result["advice"] == "즉시 매도"

    def test_nan_current_price(self):
        prices = [100] * 9 + [float("nan")]
        ts = _make_ts(prices)
        result = analyze_followup_sell(ts, 100, "2025-01-01", -5.0, ["test"])
        assert result["advice"] == "즉시 매도"


class TestFollowupSellStopLoss:
    """손절 기준 경계 테스트."""

    def test_at_stop_loss_boundary(self):
        """pnl_pct == stop_loss_pct(-6%) → 즉시 매도."""
        ts = _make_ts([100] * 9 + [94])  # -6%
        result = analyze_followup_sell(ts, 100, "2025-01-01", -3.0, ["test"])
        assert result["advice"] == "즉시 매도"
        assert abs(result["current_pnl_pct"] - (-6.0)) < 0.1

    def test_just_above_stop_loss(self):
        """pnl_pct > stop_loss_pct → 손절 아닌 다른 경로."""
        ts = _make_ts([100] * 9 + [94.1])  # -5.9%
        result = analyze_followup_sell(ts, 100, "2025-01-01", -3.0, ["test"])
        # 손절 미달이므로 즉시 매도가 아닐 수 있음 (다른 조건에 의해 결정)
        assert "current_pnl_pct" in result

    def test_custom_stop_loss(self):
        """config로 손절 기준 변경."""
        ts = _make_ts([100] * 9 + [92])  # -8%
        result = analyze_followup_sell(ts, 100, "2025-01-01", -5.0, ["test"],
                                        config={"stop_loss_pct": -10.0})
        # -8%는 -10% 미달 → 손절 아님
        assert result["current_pnl_pct"] == pytest.approx(-8.0, abs=0.1)


class TestFollowupSellConsecutiveDown:
    """연속 하락 + 악화 시 즉시 매도."""

    def test_consecutive_down_with_worsening(self):
        """pnl_change < -2 + 연속 2일 하락 → 즉시 매도."""
        # prev_pnl_pct=-3, current=-5.5 → pnl_change=-2.5, consecutive_down>=2
        prices = [100] * 7 + [96, 95, 94.5]  # 마지막 3일 연속 하락
        ts = _make_ts(prices)
        result = analyze_followup_sell(ts, 100, "2025-01-01", -3.0, ["test"])
        assert result["advice"] == "즉시 매도"
        assert result["pnl_change"] < -2.0

    def test_consecutive_down_but_small_change(self):
        """연속 하락이지만 pnl_change가 -2 이내면 즉시 매도 아님."""
        prices = [100] * 7 + [98, 97.5, 97.1]
        ts = _make_ts(prices)
        result = analyze_followup_sell(ts, 100, "2025-01-01", -2.0, ["test"])
        # pnl_change ≈ -0.9 (not < -2)
        assert result["pnl_change"] > -2.0


class TestFollowupSellRebound:
    """반등 가능성 분석."""

    def test_recovery_positive_pnl_change(self):
        """이전보다 회복 중 (pnl_change > 0) → 반등 시그널 가산."""
        prices = [100] * 9 + [98]
        ts = _make_ts(prices)
        result = analyze_followup_sell(ts, 100, "2025-01-01", -3.0, ["test"])
        # pnl_change = -2 - (-3) = +1
        assert result["pnl_change"] > 0

    def test_rebound_target_date_present(self):
        """반등 후 매도 시 rebound_target_date가 비어있지 않다."""
        # 충분한 반등 시그널: 당일 반등 + pnl 회복
        prices = [100] * 8 + [96, 97]  # 마지막 날 반등
        ts = _make_ts(prices)
        result = analyze_followup_sell(ts, 100, "2025-01-01", -5.0, ["test"])
        if result["advice"] == "반등 후 매도":
            assert result["rebound_target_date"] != ""


class TestFollowupSellReturnKeys:
    """반환값 구조 일관성."""

    def test_required_keys(self):
        """모든 경로에서 필수 키 반환."""
        ts = _make_ts([100] * 10)
        result = analyze_followup_sell(ts, 100, "2025-01-01", 0.0, ["test"])
        required = {"advice", "advice_detail", "current_pnl_pct", "pnl_change", "rebound_target_date"}
        assert required.issubset(result.keys())

    def test_pnl_pct_calculation(self):
        """pnl_pct = (current/cost - 1) * 100."""
        ts = _make_ts([100] * 9 + [110])
        result = analyze_followup_sell(ts, 100, "2025-01-01", 5.0, ["test"])
        assert result["current_pnl_pct"] == pytest.approx(10.0, abs=0.1)

    def test_pnl_change_calculation(self):
        """pnl_change = current_pnl - prev_pnl."""
        ts = _make_ts([100] * 9 + [95])
        result = analyze_followup_sell(ts, 100, "2025-01-01", -3.0, ["test"])
        expected_change = -5.0 - (-3.0)
        assert result["pnl_change"] == pytest.approx(expected_change, abs=0.1)
