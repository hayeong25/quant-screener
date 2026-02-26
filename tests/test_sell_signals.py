"""매도 시그널 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.sell_signals import compute_sell_signals, sell_urgency_label


class TestComputeSellSignals:
    def test_data_insufficient_short_series(self):
        ts = pd.Series([100, 101, 102])
        result = compute_sell_signals(ts, cost_price=100.0)
        assert result.action == "보유"
        assert result.reasons == ["데이터 부족"]

    def test_data_insufficient_zero_cost(self):
        ts = pd.Series(np.linspace(100, 110, 60))
        result = compute_sell_signals(ts, cost_price=0.0)
        assert result.action == "보유"
        assert result.reasons == ["데이터 부족"]

    def test_data_insufficient_nan_cost(self):
        ts = pd.Series(np.linspace(100, 110, 60))
        result = compute_sell_signals(ts, cost_price=float("nan"))
        assert result.action == "보유"
        assert result.reasons == ["데이터 부족"]

    def test_all_nan_series_returns_data_insufficient(self):
        ts = pd.Series([float("nan")] * 60)
        result = compute_sell_signals(ts, cost_price=100.0)
        assert result.action == "보유"
        assert result.reasons == ["데이터 부족"]

    def test_stop_loss_triggers_full_sell(self):
        ts = pd.Series(np.linspace(100, 80, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        assert result.action == "전량 매도"
        assert result.urgency >= 5

    def test_profit_target_triggers_sell(self):
        ts = pd.Series(np.linspace(100, 200, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=90)
        assert result.action in ["일부 매도", "전량 매도"]
        assert any("목표 수익률" in r for r in result.reasons)

    def test_normal_hold(self):
        ts = pd.Series(np.linspace(100, 103, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=10)
        assert result.action in ["보유", "주의 관찰"]

    def test_pnl_pct_calculated(self):
        ts = pd.Series(np.linspace(100, 120, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        assert result.pnl_pct == pytest.approx(20.0, abs=0.5)

    def test_consecutive_down_detected(self):
        # 60일 상승 후 마지막 7일 연속 하락
        prices = list(np.linspace(100, 120, 53)) + list(np.linspace(119, 112, 7))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0)
        assert any("연속" in r and "하락" in r for r in result.reasons)


class TestSellUrgencyLabel:
    def test_labels(self):
        assert sell_urgency_label(0) == "안전"
        assert sell_urgency_label(1) == "주의 관찰"
        assert sell_urgency_label(3) == "매도 검토"
        assert sell_urgency_label(4) == "매도 권장"
        assert sell_urgency_label(6) == "즉시 매도"
