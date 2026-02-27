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

    def test_trailing_stop_ignores_pre_buy_high(self):
        """매수 전 고점은 트레일링 스톱 계산에서 제외되어야 한다."""
        # 시나리오: 150 → 100(매수) → 90(현재, 손실 중)
        prices = list(np.linspace(150, 100, 30)) + list(np.linspace(99, 90, 30))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        # 매수 후 한번도 수익 난 적 없으므로 트레일링 스톱 없어야 함
        assert not any("트레일링 스톱" in r for r in result.reasons)


    def test_long_hold_loss_says_loss_not_profit(self):
        """장기보유+손실 시 '수익 미미'가 아닌 '손실 지속'이어야 한다."""
        # 100 → 70 (30% 손실, 120일 보유)
        ts = pd.Series(np.linspace(100, 70, 120))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=120)
        # "수익 미미"가 아닌 "손실 지속" 메시지
        has_loss_msg = any("손실 지속" in r for r in result.reasons)
        has_profit_msg = any("수익 미미" in r for r in result.reasons)
        assert has_loss_msg, f"Expected '손실 지속' but got: {result.reasons}"
        assert not has_profit_msg, f"Should not say '수익 미미' for -30% loss"


    def test_exact_stop_loss_boundary(self):
        """정확히 -5.0% 손실에서 손절 기준 도달 시그널이 발생해야."""
        ts = pd.Series(np.linspace(100, 95, 60))  # 100→95 = -5%
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        # PnL = (95/100-1)*100 = -5.0%
        assert result.urgency >= 5, f"At exactly -5%, urgency should >= 5, got {result.urgency}"
        assert result.action == "전량 매도", f"At exactly -5%, action should be 전량 매도, got {result.action}"

    def test_just_above_stop_loss(self):
        """손절 기준 미달(-4.9%)에서는 손절 시그널이 발생하면 안 된다."""
        ts = pd.Series(np.linspace(100, 95.1, 60))  # ~-4.9%
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        has_stop_loss = any("손절 기준" in r for r in result.reasons)
        assert not has_stop_loss, f"At -4.9%, stop loss should not trigger: {result.reasons}"


class TestConsecutiveDown:
    """연속 하락일 NaN 방어 테스트."""

    def test_nan_in_series_no_crash(self):
        """NaN 포함 시리즈에서 크래시 없이 정상 동작."""
        prices = [100, 99, 98, float("nan"), 96, 95, 94, 93, 92, 91] + list(range(90, 60, -1))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0)
        assert isinstance(result.urgency, int)

    def test_five_consecutive_down_detected(self):
        """5일 연속 하락 감지."""
        # 60일 횡보 후 5일 연속 하락
        prices = [100.0] * 55 + [99, 98, 97, 96, 95]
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

    def test_boundary_values(self):
        """경계값 정확한 매핑."""
        assert sell_urgency_label(2) == "주의 관찰"
        assert sell_urgency_label(5) == "매도 권장"
        assert sell_urgency_label(7) == "즉시 매도"
        assert sell_urgency_label(10) == "즉시 매도"


class TestSellSignalSummary:
    """SellSignal.summary 프로퍼티 테스트."""

    def test_summary_format(self):
        """요약 문자열 포맷 검증."""
        from src.scoring.sell_signals import SellSignal
        sig = SellSignal(action="전량 매도", urgency=6, reasons=["손절", "추세 하락"])
        assert sig.summary == "[즉시 매도] 전량 매도 | 손절, 추세 하락"

    def test_summary_no_reasons(self):
        """매도 사유 없는 경우."""
        from src.scoring.sell_signals import SellSignal
        sig = SellSignal(action="보유", urgency=0, reasons=[])
        assert sig.summary == "[안전] 보유 | "

    def test_summary_truncates_to_3(self):
        """사유 4개 이상이면 3개까지만 표시."""
        from src.scoring.sell_signals import SellSignal
        sig = SellSignal(
            action="일부 매도", urgency=4,
            reasons=["사유1", "사유2", "사유3", "사유4"],
        )
        assert "사유4" not in sig.summary
        assert "사유3" in sig.summary
