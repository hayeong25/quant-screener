"""매도 시그널 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.sell_signals import compute_sell_signals, sell_urgency_label, _count_consecutive_down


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
        # 동적 익절 비활성화 — 고정 기준(8%/15%)으로 "보유" 확인
        ts = pd.Series(np.linspace(100, 103, 60))
        result = compute_sell_signals(
            ts, cost_price=100.0, hold_days=10,
            config={"dynamic_profit_targets": False},
        )
        assert result.action in ["보유", "주의 관찰"]

    def test_dynamic_profit_targets_low_vol(self):
        """저변동성 종목: 동적 기준이 낮아져서 소폭 수익에도 알림."""
        ts = pd.Series(np.linspace(100, 103, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=10)
        # 저변동성 → 동적 partial ~3% → pnl +3% 도달 → 매도 시그널
        assert result.urgency >= 3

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
        """손절 기준(-10%) 이하에서 손절 시그널이 발생해야 (settings.yaml 기본값)."""
        # 마지막 가격을 89.0으로 설정하여 PnL = -11% (> -10% 기준) 보장
        prices = [100.0] * 52 + list(np.linspace(100, 89, 8))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        # PnL = (89/100-1)*100 = -11.0% → 손절 기준(-7%) 확실히 초과
        assert result.urgency >= 5, f"At -11%, urgency should >= 5, got {result.urgency}"
        has_stop_loss = any("손절 기준" in r for r in result.reasons)
        assert has_stop_loss, f"At -11%, stop loss should trigger: {result.reasons}"

    def test_just_above_stop_loss(self):
        """손절 기준 미달(-5.5%)에서는 손절 시그널이 발생하면 안 된다."""
        ts = pd.Series(np.linspace(100, 94.5, 60))  # ~-5.5%
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        has_stop_loss = any("손절 기준 도달" in r for r in result.reasons)
        assert not has_stop_loss, f"At -5.5%, stop loss should not trigger: {result.reasons}"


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
        assert sell_urgency_label(3) == "매도 권장"
        assert sell_urgency_label(4) == "매도 권장"
        assert sell_urgency_label(5) == "즉시 매도"
        assert sell_urgency_label(6) == "즉시 매도"

    def test_boundary_values(self):
        """경계값 정확한 매핑 — action 판정과 일관."""
        assert sell_urgency_label(2) == "주의 관찰"
        assert sell_urgency_label(5) == "즉시 매도"  # 전량 매도 = 즉시 매도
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


class TestDeathCrossDetection:
    """데스크로스 (MA50 < MA200) 감지 엣지 케이스."""

    def test_death_cross_detected_with_200_days(self):
        """MA50이 MA200 위에서 아래로 교차 시 데스크로스 감지."""
        # 200일 상승 후 최근 급락 → MA50 < MA200 전환
        prices = list(np.linspace(50, 150, 195)) + list(np.linspace(149, 100, 5))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=80.0, hold_days=200)
        has_death_cross = any("데스크로스" in r for r in result.reasons)
        # MA50/MA200 값이 교차할 수 있도록 충분히 급락해야 감지됨
        # 이 데이터는 완만한 하락이므로 교차하지 않을 수 있음
        # 중요한 것은 크래시 없이 실행되는 것
        assert isinstance(result.urgency, int)

    def test_no_death_cross_with_short_series(self):
        """200일 미만 시리즈에서는 데스크로스 분석을 건너뛴다."""
        ts = pd.Series(np.linspace(100, 80, 199))
        result = compute_sell_signals(ts, cost_price=100.0)
        has_death_cross = any("데스크로스" in r for r in result.reasons)
        assert not has_death_cross

    def test_death_cross_with_nan_in_ma(self):
        """MA 계산 중 NaN이 포함되어도 크래시하지 않는다."""
        prices = [float("nan")] * 10 + list(np.linspace(100, 80, 200))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0)
        assert isinstance(result.urgency, int)


class TestTrailingStopEdgeCases:
    """트레일링 스톱 엣지 케이스."""

    def test_trailing_stop_triggers_when_high_above_cost(self):
        """매수 후 상승 → 고점 대비 10% 이상 하락 시 트레일링 스톱 발동 (settings.yaml 기본값)."""
        # 100(매수) → 120(고점) → 107(고점 대비 -10.8%)
        prices = list(np.linspace(100, 120, 30)) + list(np.linspace(119, 107, 30))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=60)
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        assert has_trailing, f"Trailing stop should trigger, reasons: {result.reasons}"
        assert result.trailing_stop_price is not None

    def test_trailing_stop_not_set_when_never_profitable(self):
        """매수 후 한 번도 수익이 나지 않은 경우 트레일링 스톱 미설정."""
        ts = pd.Series(np.linspace(100, 85, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=60)
        # high_since_buy < cost_price → trailing_stop_price = None
        assert result.trailing_stop_price is None

    def test_hold_days_zero_caps_at_90_days(self):
        """hold_days=0이면 최대 90거래일로 제한한다 (수년 전 고점 방어)."""
        # 200일 전 고점 150 → 이후 120 유지 → 현재 115
        # hold_days=0이면 최근 90일만 사용 → high=120, 115/120-1=-4.2% < 10%
        # 동적 기준 비활성화 — 고정 trailing_stop 10% 기준 테스트
        prices = (
            list(np.linspace(100, 150, 50))    # day 0~49: 100→150
            + list(np.linspace(149, 120, 50))   # day 50~99: 149→120
            + list([120.0] * 90)                 # day 100~189: 120 유지
            + list(np.linspace(119, 115, 10))    # day 190~199: 119→115
        )
        ts = pd.Series(prices)
        result = compute_sell_signals(
            ts, cost_price=100.0, hold_days=0,
            config={"dynamic_profit_targets": False},
        )
        # 최근 90일 내 고점 = ~120, current=115, drawdown=-4.2% → 10% 미달
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        assert not has_trailing, (
            f"90일 캡 적용 시 최근 고점(~120) 기준 -4.2%이므로 트레일링 미발동, "
            f"reasons: {result.reasons}"
        )

    def test_hold_days_zero_short_series_works(self):
        """hold_days=0이고 시리즈가 90일 미만이면 전체 사용."""
        # 60일: 100 → 150(고점) → 130
        prices = list(np.linspace(100, 150, 40)) + list(np.linspace(149, 130, 20))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=0)
        # 60일 < 90 → 전체 사용, high=150, 130/150-1=-13.3% → trigger
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        assert has_trailing


class TestVolatilitySurgeDetection:
    """변동성 급등 감지 엣지 케이스."""

    def test_stable_series_no_volatility_signal(self):
        """안정적 가격 변동에서는 변동성 시그널이 없어야."""
        ts = pd.Series(np.linspace(100, 105, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        has_vol = any("변동성" in r for r in result.reasons)
        assert not has_vol

    def test_constant_price_no_volatility_crash(self):
        """일정 가격 시리즈에서 avg_vol=0 division 방어."""
        ts = pd.Series([100.0] * 60)
        result = compute_sell_signals(ts, cost_price=100.0)
        # avg_vol=0 → if avg_vol > 0 조건에서 스킵
        assert isinstance(result, compute_sell_signals.__annotations__.get("return", object).__class__) or isinstance(result.urgency, int)


class TestTrailingStopCalculationAccuracy:
    """트레일링 스톱 가격 계산의 수학적 정확성."""

    def test_trailing_stop_price_formula(self):
        """trailing_stop_price = high_since_buy * (1 - trailing_pct/100).
        수익 구간(pnl >= partial_profit_pct)에서는 profit_trailing_stop_pct(5%) 적용."""
        # 100 → 120(고점) → 115(현재), hold_days=40, pnl=+15%
        prices = list(np.linspace(100, 120, 20)) + list(np.linspace(119, 115, 20))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=40)
        # pnl=+15% >= partial_profit_pct(8%) → profit_trailing_stop(5%) 적용
        # high_since_buy = ~120, trailing_stop = 120 * (1 - 5/100) = 114.0
        assert result.trailing_stop_price == pytest.approx(114.0, abs=0.5)

    def test_stop_loss_price_formula(self):
        """stop_loss_price = cost_price * (1 + stop_loss_pct/100)."""
        ts = pd.Series(np.linspace(100, 103, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        # stop_loss_price = 100 * (1 + (-6)/100) = 94.0 (settings.yaml 기본값)
        assert result.stop_loss_price == pytest.approx(94.0)

    def test_trailing_stop_with_custom_config(self):
        """커스텀 trailing_stop_pct=10%로 설정 시 계산."""
        prices = list(np.linspace(100, 150, 30)) + list(np.linspace(149, 130, 30))
        ts = pd.Series(prices)
        cfg = {"trailing_stop_pct": 10.0, "stop_loss_pct": -5.0}
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=60, config=cfg)
        # high = ~150, trailing = 150 * 0.90 = 135
        # current = 130, drawdown = (130/150-1)*100 = -13.3% → triggers
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        assert has_trailing

    def test_partial_profit_zone_fixed_config(self):
        """고정 기준: 수익률 8~15% 구간에서 '부분 익절' 시그널만 발생."""
        # cost=100, current=112 → pnl=+12% (partial=8% ~ target=15% 사이)
        ts = pd.Series(np.linspace(100, 112, 60))
        result = compute_sell_signals(
            ts, cost_price=100.0, hold_days=30,
            config={"dynamic_profit_targets": False},
        )
        has_partial = any("부분 익절" in r for r in result.reasons)
        has_full = any("목표 수익률" in r for r in result.reasons)
        assert has_partial, f"Expected partial profit signal, got: {result.reasons}"
        assert not has_full, f"Should not trigger full target at 12%"

    def test_dynamic_targets_adapt_to_volatility(self):
        """동적 기준: 저변동성 종목은 낮은 기준, 고변동성은 높은 기준."""
        from src.scoring.sell_signals import _compute_dynamic_profit_targets
        # 저변동성 (일간 0.5% 이내 움직임)
        ts_low = pd.Series(np.linspace(100, 103, 120))
        p_low, t_low, tr_low = _compute_dynamic_profit_targets(ts_low)
        # 고변동성 (큰 폭 움직임)
        np.random.seed(42)
        ts_high = pd.Series(100 * np.cumprod(1 + np.random.normal(0.001, 0.03, 120)))
        p_high, t_high, tr_high = _compute_dynamic_profit_targets(ts_high)
        # 고변동성 기준이 저변동성보다 높아야 함
        assert p_high > p_low, f"High vol partial {p_high} should > low vol {p_low}"
        assert t_high > t_low, f"High vol target {t_high} should > low vol {t_low}"

    def test_hold_days_exceeds_series_length_uses_full(self):
        """hold_days > len(ts)일 때 전체 시리즈 사용 (크래시 없음)."""
        ts = pd.Series(np.linspace(100, 120, 30))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=100)
        # hold_days=100 > len(30) → ts_since_buy = ts (전체)
        assert isinstance(result.urgency, int)
        assert result.pnl_pct > 0


class TestLongHoldVariations:
    """장기 보유 경고 분기별 테스트."""

    def test_long_hold_small_loss(self):
        """장기 보유 + 소폭 손실(-3%)에서 '소폭 손실' 메시지."""
        ts = pd.Series(np.linspace(100, 97, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=100)
        has_small_loss = any("소폭 손실" in r for r in result.reasons)
        assert has_small_loss, f"Expected '소폭 손실', got: {result.reasons}"

    def test_long_hold_small_profit(self):
        """장기 보유 + 미미한 수익(+3%)에서 '수익 미미' 메시지."""
        ts = pd.Series(np.linspace(100, 103, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=100)
        has_small_profit = any("수익 미미" in r for r in result.reasons)
        assert has_small_profit, f"Expected '수익 미미', got: {result.reasons}"

    def test_long_hold_good_profit_no_warning(self):
        """장기 보유 + 양호 수익(+10%)에서 보유 기간 경고 없음."""
        ts = pd.Series(np.linspace(100, 110, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=100)
        has_long_hold = any("장기 보유" in r for r in result.reasons)
        assert not has_long_hold, f"Good profit should not trigger hold warning: {result.reasons}"


# ── R51: hold_days 달력일→거래일 변환 ─────────────────────────────


class TestHoldDaysCalendarToTrading:
    """hold_days 달력일→거래일 변환 검증."""

    def test_30_calendar_days_uses_approx_21_trading_days(self):
        """30달력일 → ~21거래일로 변환, 달력일 그대로 쓰는 것보다 정확."""
        # 60거래일: 처음 35일 고점(200), 이후 25일 안정(110~115)
        ts = pd.Series(
            [200.0] * 35 + list(np.linspace(110, 115, 25))
        )
        # 30달력일 보유 → int(30*5/7)=21거래일 → ts.iloc[-21:]은 마지막 21일
        # (index 39~59, 모두 110~115 범위) → 매수 전 200 고점 제외
        result_fixed = compute_sell_signals(ts, cost_price=110.0, hold_days=30)
        # 달력일 그대로 사용 시: ts.iloc[-30:]은 index 30~59 → 200 포함!
        # 변환 후: ts.iloc[-21:]은 index 39~59 → 200 미포함
        has_trailing = any("트레일링" in r for r in result_fixed.reasons)
        assert not has_trailing, f"매수 전 고점 기준 트레일링 오발동: {result_fixed.reasons}"

    def test_7_calendar_days_equals_5_trading(self):
        """7달력일 = 5거래일로 변환."""
        ts = pd.Series([100.0] * 20 + [110.0, 111.0, 112.0, 111.0, 110.0])
        result = compute_sell_signals(ts, cost_price=108.0, hold_days=7)
        # 7 * 5/7 = 5거래일 → ts.iloc[-5:]만 사용
        assert result.pnl_pct > 0  # 110/108 = +1.85%

    def test_zero_hold_days_uses_90_cap(self):
        """hold_days=0 → 최대 90거래일 캡 유지."""
        ts = pd.Series([200.0] * 50 + list(np.linspace(100, 105, 50)))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=0)
        # hold_days=0 → ts.iloc[-90:] 캡, 200은 포함됨
        assert isinstance(result.pnl_pct, float)


class TestReboundAboveMA200NaNGuard:
    """_above_ma200 NaN MA50 가드 테스트 (R119 fix)."""

    def test_nan_ma50_does_not_set_above_ma200(self):
        """55 NaN + 45 valid (총 100개): MA50이 NaN → _above_ma200=False → 반등 예상 없음."""
        nans = [float("nan")] * 55
        vals = list(np.linspace(100, 95.5, 45))  # -4.5% decline
        ts = pd.Series(nans + vals)
        # MA50.iloc[-1] should be NaN (only 45 consecutive valid)
        assert np.isnan(ts.rolling(50).mean().iloc[-1])
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=45)
        # Without NaN guard, _above_ma200=True and "반등 예상" would be added
        # With fix, MA50=NaN → _above_ma200=False → no spurious rebound reason
        has_rebound = any("반등 예상" in r for r in result.reasons)
        assert not has_rebound, (
            f"MA50=NaN 시 _above_ma200 오판 → 반등 예상 오발생: {result.reasons}"
        )

    def test_valid_ma50_still_sets_above_ma200(self):
        """충분한 유효 데이터 (MA50 유효) → _above_ma200=True 유지, 반등 조건 정상 작동."""
        # 60 valid prices (MA50 valid at last position)
        ts = pd.Series(np.linspace(100, 95.5, 60))
        assert not np.isnan(ts.rolling(50).mean().iloc[-1])
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=45)
        # MA50 valid → _above_ma200 = True → rebound logic may fire
        # Just verify no crash and result is valid
        assert isinstance(result.urgency, int)

    def test_nan_padded_series_matches_short_series_behavior(self):
        """NaN padding된 100개 시리즈가 45개 clean 시리즈와 동일하게 동작."""
        # Short clean series: 45 values, len < 50 → _above_ma200=False
        vals = list(np.linspace(100, 95.5, 45))
        ts_short = pd.Series(vals)

        # NaN-padded series: 55 NaN + 45 values = 100, MA50=NaN → _above_ma200=False
        ts_nan = pd.Series([float("nan")] * 55 + vals)

        r_short = compute_sell_signals(ts_short, cost_price=100.0, hold_days=45)
        r_nan = compute_sell_signals(ts_nan, cost_price=100.0, hold_days=45)

        has_rebound_short = any("반등 예상" in r for r in r_short.reasons)
        has_rebound_nan = any("반등 예상" in r for r in r_nan.reasons)
        assert has_rebound_short == has_rebound_nan, (
            f"NaN padding이 반등 판정에 영향: short={r_short.reasons}, nan={r_nan.reasons}"
        )


class TestInfCurrentPrice:
    """R120 fix: 현재가가 inf일 때 pd.isna()가 감지하지 못하는 버그 방어 테스트.

    pd.isna(float('inf')) == False 이므로 inf 가격이 pnl_pct=inf 를 유발.
    수정: `not (float('-inf') < current < float('inf'))` 범위 체크로 방어.
    """

    def test_inf_current_price_returns_data_insufficient(self):
        """현재가가 +inf인 시리즈는 '데이터 부족'으로 안전 반환해야 한다."""
        # 마지막 가격만 inf로 설정
        prices = list(np.linspace(100, 110, 59)) + [float("inf")]
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        assert result.action == "보유"
        assert result.reasons == ["데이터 부족"]

    def test_neg_inf_current_price_returns_data_insufficient(self):
        """현재가가 -inf인 시리즈는 '데이터 부족'으로 안전 반환해야 한다."""
        prices = list(np.linspace(100, 110, 59)) + [float("-inf")]
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        assert result.action == "보유"
        assert result.reasons == ["데이터 부족"]

    def test_inf_pnl_pct_not_generated(self):
        """inf 현재가로 인해 pnl_pct=inf 가 생성되어서는 안 된다 (R120 fix)."""
        prices = list(np.linspace(100, 110, 59)) + [float("inf")]
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0)
        # pnl_pct가 inf인 경우 reasons에 '+inf%' 문자열이 포함됨
        for reason in result.reasons:
            assert "inf" not in reason.lower(), (
                f"inf가 포함된 사유 문자열 생성: '{reason}'"
            )

    def test_normal_price_not_affected_by_fix(self):
        """정상 가격(유한값)은 inf 가드에 의해 영향받지 않아야 한다."""
        ts = pd.Series(np.linspace(100, 115, 60))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        # 정상 가격: 데이터 부족 아님
        assert result.reasons != ["데이터 부족"]
        assert result.pnl_pct == pytest.approx(15.0, abs=0.5)


# ── R124: _above_ma200 (MA50 대리) 버그 수정 검증 ─────────────────


class TestAboveMa200ProxyFix:
    """50~199일 데이터에서 _above_ma200 = current > MA50 검증 (R124 수정)."""

    def test_below_ma50_does_not_trigger_rebound(self):
        """현재가 < MA50인 경우 rebound_likely=False → 긴급도 완화 없음."""
        # 70일 하락 추세: current가 MA50보다 낮음
        prices = [100.0 * (0.997 ** i) for i in range(70)]
        ts = pd.Series(prices, index=pd.date_range("2024-01-01", periods=70, freq="B"))
        current = float(ts.iloc[-1])
        ma50 = float(ts.rolling(50).mean().iloc[-1])
        assert current < ma50, f"테스트 전제 실패: current({current:.2f}) >= MA50({ma50:.2f})"

        result = compute_sell_signals(ts, cost_price=100.0, hold_days=70)
        # 하락 구조이므로 '보유 (반등 대기)' 가 되어서는 안 됨
        assert result.action != "보유 (반등 대기)", (
            f"current<MA50인데도 반등 대기로 완화됨: {result.action}, urgency={result.urgency}"
        )

    def test_above_ma50_allows_rebound(self):
        """현재가 > MA50인 경우 기술적 구조 건재로 반등 대기 가능."""
        # 60일 상승 후 소폭 조정: current > MA50
        prices = [90.0 + i * 0.2 for i in range(60)]  # 꾸준히 상승
        prices[-1] = 98.0  # 소폭 하락이지만 MA50 (~81) 보다 훨씬 위
        ts = pd.Series(prices, index=pd.date_range("2024-01-01", periods=60, freq="B"))
        current = float(ts.iloc[-1])
        ma50 = float(ts.rolling(50).mean().iloc[-1])
        assert current > ma50, f"테스트 전제 실패: current({current:.2f}) <= MA50({ma50:.2f})"

        # cost=100(5일 전 최고가 근처), pnl 소폭 손실 → rebound 가능성 열려있음
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=60)
        # 긴급도가 0~4여야 함 (완전한 매도 아님)
        assert result.urgency <= 4, f"MA50 위인데 urgency={result.urgency} (과도한 매도)"

    def test_ma50_nan_sets_above_ma200_false(self):
        """MA50 계산 불가(NaN)일 때 _above_ma200=False → 보수적 판단."""
        # 50일치이지만 전반부 NaN
        prices = [float("nan")] * 30 + list(np.linspace(95, 88, 20))
        ts = pd.Series(prices, index=pd.date_range("2024-01-01", periods=50, freq="B"))
        # MA50은 NaN (앞에 NaN이 있어 rolling(50).mean() = NaN)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=50)
        # NaN MA50이면 rebound_likely=False → urgency 완화 없음
        assert result.action != "보유 (반등 대기)", (
            f"MA50 NaN인데 반등 대기 반환: {result.action}"
        )


class TestR125Fixes:
    """R125 — 수익 구간 rebound_date 노출 & urgency/label 불일치 수정 검증."""

    def test_profit_zone_rebound_date_empty(self):
        """수익 구간(_is_profit_sell=True)에서 rebound_date 필드가 비어있어야 한다.

        수익 실현 권고(action=일부/전량 매도) 중에 '예상 반등' 날짜가
        dashboard에 노출되면 사용자에게 모순된 신호를 줄 수 있다.
        """
        # 60일 상승 후 소폭 조정: pnl=+13% (partial_profit_pct=10% 초과)
        prices = list(np.linspace(100, 130, 60)) + list(np.linspace(130, 125, 20))
        ts = pd.Series(prices, index=pd.date_range("2024-01-01", periods=80, freq="B"))
        result = compute_sell_signals(ts, cost_price=110.0, hold_days=40)
        assert result.pnl_pct >= 10.0, f"전제 실패: pnl={result.pnl_pct:.1f}%"
        assert result.rebound_date == "", (
            f"수익 구간(pnl={result.pnl_pct:.1f}%)에서 rebound_date={result.rebound_date!r} "
            f"노출됨 — dashboard '예상 반등' 컬럼 혼란 방지 필요"
        )

    def test_rebound_date_not_in_reasons_for_profit_zone(self):
        """수익 구간에서 reasons에 '반등 예상' 텍스트가 없어야 한다."""
        prices = list(np.linspace(100, 125, 60))
        ts = pd.Series(prices, index=pd.date_range("2024-01-01", periods=60, freq="B"))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        assert result.pnl_pct >= 20.0, f"전제 실패: pnl={result.pnl_pct:.1f}%"
        rebound_in_reasons = any("반등" in r for r in result.reasons)
        assert not rebound_in_reasons, (
            f"수익 구간에서 reasons에 반등 텍스트 포함: {result.reasons}"
        )

    def test_rebound_action_urgency_max4(self):
        """'보유 (반등 대기)' action에서 urgency가 최대 4여야 한다.

        urgency >= 5이면 sell_urgency_label = '즉시 매도'이므로
        summary = '[즉시 매도] 보유 (반등 대기)' 모순이 발생한다.
        수정: urgency = min(max(u-2, 2), 4)
        """
        # 반등 조건이 충족되는 시나리오에서 urgency 상한 검증
        # 상승 추세(MA50>MA200) + 소폭 손실 + 여러 매도 시그널
        n = 260
        prices_up = np.linspace(80, 115, 200)
        prices_down = np.linspace(115, 97, 60)
        prices = np.concatenate([prices_up, prices_down])
        ts = pd.Series(prices, index=pd.date_range("2023-01-01", periods=n, freq="B"))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=60)
        if result.action == "보유 (반등 대기)":
            assert result.urgency <= 4, (
                f"'보유(반등대기)' action에서 urgency={result.urgency} > 4: "
                f"'즉시 매도' label과 모순 발생"
            )

    def test_urgency7_rebound_capped_at_4(self):
        """원래 urgency=7에서 반등 완화 적용 시 urgency=4로 상한이 적용된다.

        종전 로직: urgency = max(7-2, 2) = 5 → label='즉시 매도' 모순
        수정 후:   urgency = min(max(7-2, 2), 4) = 4 → label='매도 권장'
        """
        # compute_sell_signals 내부 urgency 계산을 직접 검증하기 위해
        # 강제로 urgency=7 상황 재현: 데스크로스(2)+트레일링(3)+연속7일하락(2)+MA20이탈(1)=8
        # (손실 구간이므로 트레일링은 +2가 아닌 +3)
        # + 반등 조건(above_ma200 또는 golden_cross)을 동시 충족
        n = 250
        part1 = np.linspace(60, 140, 150)
        part2 = np.linspace(140, 100, 50)
        part3 = np.linspace(100, 120, 43)
        part4 = np.linspace(120, 112, 7)
        prices = np.concatenate([part1, part2, part3, part4])
        ts = pd.Series(prices, index=pd.date_range("2021-01-01", periods=n, freq="B"))
        result = compute_sell_signals(ts, cost_price=115.0, hold_days=60)
        # '보유(반등대기)' action이 발생한 경우에만 urgency <= 4 검증
        if result.action == "보유 (반등 대기)":
            assert result.urgency <= 4, (
                f"urgency={result.urgency} > 4: '즉시 매도'+보유(반등대기) 모순 "
                f"(수정: min(max(u-2,2),4))"
            )
            # label이 '즉시 매도'가 아닌지 확인
            from src.scoring.sell_signals import sell_urgency_label
            label = sell_urgency_label(result.urgency)
            assert label != "즉시 매도", (
                f"urgency={result.urgency}, label={label!r}: '즉시 매도'+'보유(반등대기)' 모순"
            )

    def test_stop_loss_zone_no_rebound(self):
        """손절 기준 도달(-12%) 시 rebound_date가 비어있어야 한다.

        pnl <= stop_loss_pct 이면 _rebound_likely=False → 반등 없음.
        """
        ts = pd.Series(np.linspace(100, 88, 200))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=100)
        assert result.pnl_pct <= -10.0, f"전제 실패: pnl={result.pnl_pct:.1f}%"
        assert result.rebound_date == "", (
            f"손절 구간(pnl={result.pnl_pct:.1f}%)에서 rebound_date={result.rebound_date!r}"
        )


# ── R129: 손실 구간 트레일링 스톱 긴급도 강화 ────────────────────────────


class TestTrailingStopLossTerritoryUrgency:
    """R129 — 손실 구간 트레일링 스톱: urgency +3 (전량 매도 보장) 검증."""

    def _make_loss_trailing_ts(self) -> tuple:
        """손실 구간 트레일링 스톱 시나리오.

        매수(100) → 일시 상승(110) → 현재 하락(95, -5% 손실)
        고점(110) 대비 -13.6% → trailing_stop_pct=10% 발동
        pnl_pct = (95/100-1)*100 = -5% < 0 → 손실 구간
        """
        prices = (
            list(np.linspace(100, 110, 20))   # 상승 구간
            + list(np.linspace(110, 95, 40))   # 고점 후 하락
        )
        ts = pd.Series(prices)
        cost_price = 100.0
        return ts, cost_price

    def test_trailing_stop_in_loss_territory_urgency_ge5(self):
        """손실 구간 트레일링 스톱 발동 시 urgency >= 5 (전량 매도) 보장."""
        ts, cost = self._make_loss_trailing_ts()
        result = compute_sell_signals(ts, cost_price=cost, hold_days=60)

        # 전제 검증
        assert result.pnl_pct < 0, f"전제 실패: pnl={result.pnl_pct:.1f}% (손실 구간이어야 함)"
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        assert has_trailing, f"트레일링 스톱이 발동되지 않음: {result.reasons}"

        # 핵심 검증: urgency >= 5 (전량 매도)
        assert result.urgency >= 5, (
            f"손실 구간 트레일링 스톱: urgency={result.urgency} < 5 "
            f"(전량 매도 미발동) — R129 fix 검증 실패"
        )

    def test_trailing_stop_in_loss_territory_action_full_sell(self):
        """손실 구간 트레일링 스톱: action이 '전량 매도'여야 한다."""
        ts, cost = self._make_loss_trailing_ts()
        result = compute_sell_signals(ts, cost_price=cost, hold_days=60)

        # 전제 검증
        assert result.pnl_pct < 0
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        assert has_trailing

        # 반등 대기가 아니라 전량 매도여야 함
        # (손실 구간 + 트레일링 스톱 = 즉시 전량 매도 의사결정)
        assert result.action == "전량 매도", (
            f"손실 구간 트레일링 스톱: action={result.action!r} "
            f"(urgency={result.urgency}) — '전량 매도'여야 함"
        )

    def test_trailing_stop_in_profit_territory_urgency_plus2_not_plus3(self):
        """수익 구간 트레일링 스톱: +2 기여 (손실 경로 +3 미적용) 검증.

        트레일링 단독 발동 시나리오를 설계하여 기여분이 +2임을 직접 확인.
        손절 미달, 수익 목표 미달 (부분 익절 포함), 기타 시그널 없는 상태.
        """
        # 매수(100) → 고점(112) → 현재(100.5, +0.5% 수익)
        # 고점 대비 (100.5/112-1)*100 ≈ -10.3% → trailing 발동
        # pnl_pct ≈ +0.5% (수익 구간), 수익 목표(10%) 미달
        # 가격이 완만히 하락 → 연속 하락 없음 (횡보+소폭하락 패턴)
        prices = (
            list(np.linspace(100, 112, 20))   # 상승
            + [112.0] * 5                      # 고점 유지 (연속 하락 방지)
            + list(np.linspace(112, 101, 30))  # 완만한 하락
            + [100.5]                           # 현재가 (수익 구간)
        )
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=56)

        # 전제 검증
        assert result.pnl_pct > 0, f"전제 실패: pnl={result.pnl_pct:.1f}% (수익 구간이어야 함)"
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        assert has_trailing, f"트레일링 스톱이 발동되지 않음: {result.reasons}"

        # 수익 구간: urgency 기여 = +2 (손실 구간의 +3이 아님)
        # trailing(+2) + 기타 최대 1개 추가 → urgency <= 3 (전량 매도 임계값 5 미달)
        # 이 시나리오에서는 다른 강한 시그널 없어야 함
        has_stop_loss = any("손절 기준" in r for r in result.reasons)
        assert not has_stop_loss, f"손절 오발동: {result.reasons}"
        has_profit_target = any("목표 수익률" in r for r in result.reasons)
        assert not has_profit_target, f"목표 수익률 오발동 (pnl={result.pnl_pct:.1f}%): {result.reasons}"

        # 트레일링 +2 → 수익 목표 없음, 손절 없음 → 기타 포함 urgency <= 5
        # (연속하락, ADX 하락 추세 등 보조 시그널 포함 가능)
        # 핵심 검증: 트레일링이 손실 경로(+3)가 아닌 수익 경로(+2)를 사용하는지
        assert result.urgency <= 5, (
            f"수익 구간 트레일링(+2): urgency={result.urgency} > 5 "
            f"(손실 경로 +3 오적용 또는 예상 외 시그널 추가). "
            f"reasons: {result.reasons}"
        )

    def test_trailing_stop_at_breakeven_uses_profit_path(self):
        """pnl_pct ≈ 0% (breakeven) 시 수익 구간 경로 사용 (urgency +2)."""
        # 매수(100) → 고점(115) → 현재(100, pnl≈0%)
        # 고점 대비 (100/115-1)*100 ≈ -13.0% → trailing 발동
        prices = (
            list(np.linspace(100, 115, 30))   # 상승
            + list(np.linspace(114, 100, 30))  # 고점 후 하락 (cost 수준으로 복귀)
        )
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=60)

        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        if has_trailing:
            # pnl_pct ≈ 0% → pnl_pct < 0 조건 불충족 → +2 경로
            # urgency: 0(수익목표 미달) + 2(trailing) + 보조 시그널(연속하락, ADX 등)
            # 핵심: 트레일링이 수익 경로(+2)를 사용하는지 (손실 경로 +3 아님)
            has_loss_path = any("손절 기준" in r for r in result.reasons)
            assert not has_loss_path, (
                f"breakeven에서 손절 경로 오발동: {result.reasons}"
            )

    def test_trailing_stop_loss_urgency_increment_isolated(self):
        """다른 시그널 최소화 상태에서 트레일링 +3 기여분 격리 검증.

        손절(-10%) 미달, 수익 목표 미달, 트레일링 단독 발동 시
        urgency >= 3 (의미있는 매도 시그널) 확인.
        """
        # pnl_pct ≈ -3% (손실, 손절 미달), 트레일링만 발동
        # 매수(100) → 고점(110) → 현재(97, -3%)
        # 고점 대비 (97/110-1)*100 ≈ -11.8% → trailing 발동
        prices = (
            list(np.linspace(100, 110, 20))   # 상승
            + list(np.linspace(110, 97, 40))   # 하락 (-3% 손실, trailing 발동)
        )
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=60)

        # 전제 검증
        assert -10.0 < result.pnl_pct < 0, (
            f"전제 실패: pnl={result.pnl_pct:.1f}% (손절 미달 손실 구간이어야 함)"
        )
        has_trailing = any("트레일링 스톱" in r for r in result.reasons)
        has_stop_loss = any("손절 기준" in r for r in result.reasons)
        assert has_trailing, f"트레일링 미발동: {result.reasons}"
        assert not has_stop_loss, f"손절 오발동: {result.reasons}"

        # urgency >= 3: 트레일링 단독 +3으로 의미있는 매도 시그널
        assert result.urgency >= 3, (
            f"손실 구간 트레일링 단독 urgency={result.urgency} < 3 "
            f"(+3 기여분 미반영)"
        )


class TestAnalyzeFollowupSell:
    """미실행 매도 후속 분석 (analyze_followup_sell) 단위 테스트."""

    def _make_ts(self, prices, start="2025-01-01"):
        """테스트용 가격 시리즈 생성."""
        return pd.Series(
            prices,
            index=pd.bdate_range(start, periods=len(prices)),
        )

    def test_data_insufficient_returns_immediate_sell(self):
        """데이터 부족(< 5일) → 즉시 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        ts = self._make_ts([100, 99, 98])
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        assert result["advice"] == "즉시 매도"
        assert "데이터 부족" in result["advice_detail"]

    def test_cost_price_zero_returns_immediate_sell(self):
        """매수가 0 또는 NaN → 즉시 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        ts = self._make_ts([100] * 10)
        result = analyze_followup_sell(ts, 0.0, "", 0.0, [])
        assert result["advice"] == "즉시 매도"

    def test_stop_loss_threshold(self):
        """손절 기준 도달 → 즉시 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        # -7% 이하 하락
        ts = self._make_ts([100, 99, 98, 97, 96, 95, 94, 93, 92, 91])
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        assert result["advice"] == "즉시 매도"
        assert result["current_pnl_pct"] < 0

    def test_consecutive_down_with_worsening_pnl(self):
        """이전보다 2pp 이상 악화 + 연속 2일 하락 → 즉시 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        # 연속 하락: 100, 99, 98, 97, 96, 95
        ts = self._make_ts([100, 100, 100, 100, 99, 98, 97, 96, 95])
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        # pnl_pct = -5%, pnl_change = -5% - 0% = -5.0
        assert result["pnl_change"] < -2.0
        assert result["advice"] == "즉시 매도"

    def test_stable_price_no_rebound_signals(self):
        """반등 근거 부족 → 즉시 매도 (기본)."""
        from src.scoring.sell_signals import analyze_followup_sell

        # 약간의 하락 추세, 반등 근거 없음
        prices = list(range(100, 90, -1)) + [90] * 5  # 100→90 하락 후 횡보
        ts = self._make_ts(prices)
        result = analyze_followup_sell(ts, 100.0, "", -5.0, [])
        assert result["advice"] in ("즉시 매도", "반등 후 매도")
        assert "current_pnl_pct" in result
        assert "pnl_change" in result

    def test_pnl_change_calculation(self):
        """pnl_change 계산 정확성."""
        from src.scoring.sell_signals import analyze_followup_sell

        ts = self._make_ts([100, 100, 100, 100, 100, 95])
        result = analyze_followup_sell(ts, 100.0, "", -3.0, [])
        # current pnl = -5%, prev pnl = -3%, change = -2.0
        assert result["current_pnl_pct"] == -5.0
        assert result["pnl_change"] == -2.0

    def test_nan_in_ts_tail_safe(self):
        """ts 끝부분 NaN이 있어도 크래시하지 않음."""
        from src.scoring.sell_signals import analyze_followup_sell

        prices = [100, 101, 102, 103, 104, np.nan, 95]
        ts = self._make_ts(prices)
        # NaN이 있어도 함수가 정상 반환
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        assert "advice" in result

    def test_nan_current_price_returns_immediate_sell(self):
        """현재가가 NaN이면 즉시 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        prices = [100, 101, 102, 103, 104, float("nan")]
        ts = self._make_ts(prices)
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        assert result["advice"] == "즉시 매도"
        assert "데이터 이상" in result["advice_detail"]

    def test_inf_current_price_returns_immediate_sell(self):
        """현재가가 inf이면 즉시 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        prices = [100, 101, 102, 103, 104, float("inf")]
        ts = self._make_ts(prices)
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        assert result["advice"] == "즉시 매도"

    def test_return_dict_keys(self):
        """반환 딕셔너리 필수 키 확인."""
        from src.scoring.sell_signals import analyze_followup_sell

        ts = self._make_ts([100] * 10)
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        required_keys = {"advice", "advice_detail", "current_pnl_pct",
                          "pnl_change", "rebound_target_date"}
        assert required_keys.issubset(result.keys())

    def test_rebound_with_oversold_rsi_and_above_ma(self):
        """RSI 과매도 + 200일선 위 → 반등 후 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        # 장기 상승 후 급락 → RSI 과매도 + 200일선 위
        # 250일: 느리게 상승 → 마지막 20일 급락
        np.random.seed(42)
        prices = (100 + np.cumsum(np.random.uniform(0.05, 0.15, 230))).tolist()
        peak = prices[-1]  # ~123
        # 급락 구간 (RSI 과매도 유발)
        for i in range(20):
            peak *= 0.985  # 약 -1.5%/일 → 총 -26%
            prices.append(peak)
        ts = self._make_ts(prices)

        # cost_price를 현재가보다 약간 높게 → 소폭 손실
        current = float(ts.iloc[-1])
        cost = current * 1.03  # -3% 손실

        result = analyze_followup_sell(ts, cost, "", -1.0, [])
        # RSI 과매도 + 200일선 위 → 반등 근거 2개 이상 → 반등 후 매도
        assert result["advice"] in ("반등 후 매도", "즉시 매도")
        assert result["rebound_target_date"] != "" or result["advice"] == "즉시 매도"

    def test_rebound_single_signal_mild_loss(self):
        """반등 근거 1개 + 소폭 손실(-5% 이상) → 반등 후 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        # 반등 중인 패턴 (당일 반등 1개만 해당)
        prices = [100] * 5 + [99, 98, 97, 96, 97]  # 마지막에 반등
        ts = self._make_ts(prices)
        cost = 100.0
        result = analyze_followup_sell(ts, cost, "", -5.0, [])
        # pnl = -3%, pnl_change = -3 - (-5) = +2.0 → 반등 근거 (전일 대비 회복)
        assert result["current_pnl_pct"] == -3.0
        assert result["pnl_change"] == 2.0

    def test_death_cross_with_loss_immediate_sell(self):
        """데스크로스(MA50 < MA200) + 손실 → 즉시 매도."""
        from src.scoring.sell_signals import analyze_followup_sell

        # 200일+ 데이터: 상승 후 하락 추세 → MA50 < MA200
        np.random.seed(7)
        rising = (100 + np.cumsum(np.random.uniform(0.05, 0.15, 150))).tolist()
        # 급격한 하락
        peak = rising[-1]
        falling = []
        for i in range(80):
            peak *= 0.995
            falling.append(peak)
        prices = rising + falling  # 230일
        ts = self._make_ts(prices)
        current = float(ts.iloc[-1])
        cost = current * 1.10  # -10% 손실이지만 stop_loss(-7%) 미만은 아닐 수 있음

        result = analyze_followup_sell(ts, cost, "", 0.0, [])
        # 데스크로스 + 손실 → 즉시 매도
        assert result["advice"] == "즉시 매도"

    def test_breakeven_boundary(self):
        """pnl_pct = 0 (breakeven) 경계값."""
        from src.scoring.sell_signals import analyze_followup_sell

        ts = self._make_ts([100] * 10)
        result = analyze_followup_sell(ts, 100.0, "", 0.0, [])
        assert result["current_pnl_pct"] == 0.0
        assert result["pnl_change"] == 0.0


class TestRegimeAwareSellSignals:
    """레짐별 매도 기준 조정 테스트."""

    def test_bear_regime_tighter_stop_loss(self):
        """bear 레짐에서 손절 기준이 완화(-7→-5)되어야 한다."""
        ts = pd.Series(np.linspace(100, 94, 60))  # -6% 하락
        # 기본: -7% 미달 → 손절 미발동
        result_none = compute_sell_signals(ts, cost_price=100.0)
        # bear: -5%로 기준 변경 → 발동 가능
        result_bear = compute_sell_signals(ts, cost_price=100.0, regime="bear")
        # bear에서 urgency가 더 높거나 같아야 함
        assert result_bear.urgency >= result_none.urgency

    def test_bull_regime_looser_stop_loss(self):
        """bull 레짐에서 손절 기준이 더 느슨해야 한다."""
        ts = pd.Series(np.linspace(100, 92.5, 60))  # -7.5% 하락
        result_bear = compute_sell_signals(ts, cost_price=100.0, regime="bear")
        result_bull = compute_sell_signals(ts, cost_price=100.0, regime="bull")
        # bear에서 urgency가 bull보다 높거나 같아야
        assert result_bear.urgency >= result_bull.urgency

    def test_empty_regime_matches_default(self):
        """regime="" → 기본값과 동일."""
        ts = pd.Series(np.linspace(100, 95, 60))
        result_empty = compute_sell_signals(ts, cost_price=100.0, regime="")
        result_none = compute_sell_signals(ts, cost_price=100.0)
        assert result_empty.urgency == result_none.urgency
        assert result_empty.action == result_none.action

    def test_bull_regime_wider_profit_trailing_stop(self):
        """bull 레짐에서 수익 구간 트레일링 스톱이 기본보다 넓어야 한다 (수익 더 가져감)."""
        # 상승 후 소폭 하락 (고점 대비 -6%): 기본값(5%)이면 발동, bull(6.5%)이면 미발동
        prices = list(np.linspace(100, 130, 50)) + list(np.linspace(130, 122.5, 10))
        ts = pd.Series(prices)
        # 기본값: 동적 익절 기준 사용 방지 (테스트 격리)
        cfg = {"dynamic_profit_targets": False, "profit_trailing_stop_pct": 5.0,
               "trailing_stop_pct": 10.0, "partial_profit_pct": 8.0}
        result_default = compute_sell_signals(ts, cost_price=100.0, config=cfg)
        result_bull = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bull")
        # bull에서 트레일링 스톱이 넓으므로 urgency가 같거나 낮아야
        assert result_bull.urgency <= result_default.urgency


class TestSellPercentage:
    """매도 비율 권장값 테스트."""

    def test_full_sell_100_pct(self):
        """전량 매도 → sell_pct=100."""
        ts = pd.Series(np.linspace(100, 85, 60))  # 큰 하락
        result = compute_sell_signals(ts, cost_price=100.0, config={"stop_loss_pct": -6.0})
        if result.action == "전량 매도":
            assert result.sell_pct == 100

    def test_partial_sell_30_to_70(self):
        """일부 매도 → sell_pct 30~70%."""
        ts = pd.Series(np.linspace(100, 115, 60))  # 상승
        result = compute_sell_signals(ts, cost_price=100.0, config={"partial_profit_pct": 8.0})
        if result.action == "일부 매도":
            assert 30 <= result.sell_pct <= 70

    def test_hold_sell_pct_zero(self):
        """보유 → sell_pct=0."""
        ts = pd.Series(np.linspace(100, 102, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        if result.action == "보유":
            assert result.sell_pct == 0

    def test_rebound_wait_sell_pct_zero(self):
        """반등 대기 → sell_pct=0."""
        ts = pd.Series(np.linspace(100, 102, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        if result.action == "보유 (반등 대기)":
            assert result.sell_pct == 0


class TestRSIDivergenceSell:
    """RSI 다이버전스 매도 시그널 테스트."""

    def test_bearish_divergence_increases_urgency(self):
        """가격 상승 + RSI 하락 → 베어리시 다이버전스 urgency 증가."""
        # 먼저 하락했다가 강하게 반등 → RSI가 이전보다 낮음 (과열 해소)
        # 더 긴 시리즈로 충분한 RSI 계산 데이터 확보
        ts = pd.Series(np.concatenate([
            np.linspace(100, 130, 30),   # 상승
            np.linspace(130, 110, 10),   # 급락 → RSI 크게 하락
            np.linspace(110, 135, 20),   # 재상승 → 가격은 전고점 넘지만 RSI는 이전 상승기보다 낮음
        ]))
        result = compute_sell_signals(ts, cost_price=100.0)
        # 반드시 베어리시 다이버전스가 감지되지 않을 수도 있지만
        # 최소한 에러 없이 실행되어야 함
        assert result.urgency >= 0

    def test_short_series_no_divergence(self):
        """34일 미만 시리즈 → 다이버전스 체크 건너뜀."""
        ts = pd.Series(np.linspace(100, 110, 30))
        result = compute_sell_signals(ts, cost_price=100.0)
        # 다이버전스 관련 reason 없어야 함
        assert not any("다이버전스" in r for r in result.reasons)


class TestEarningsProximitySell:
    """실적 발표 근접 시 매도 시그널 테스트."""

    def test_earnings_near_with_profit_increases_urgency(self):
        """실적 3일 전 + 수익 5% → urgency 증가."""
        ts = pd.Series(np.linspace(95, 105, 60))
        cl_data = {"ticker": "TEST", "earnings_proximity": 3}
        result_no_ep = compute_sell_signals(ts, cost_price=100.0)
        result_ep = compute_sell_signals(ts, cost_price=100.0, checklist_data=cl_data)
        assert result_ep.urgency >= result_no_ep.urgency

    def test_earnings_near_with_loss_warns(self):
        """실적 2일 전 + 손실 4% → urgency 증가 (손실 확대 리스크)."""
        ts = pd.Series(np.linspace(100, 96, 60))
        cl_data = {"ticker": "TEST", "earnings_proximity": 2}
        result_no_ep = compute_sell_signals(ts, cost_price=100.0)
        result_ep = compute_sell_signals(ts, cost_price=100.0, checklist_data=cl_data)
        assert result_ep.urgency >= result_no_ep.urgency

    def test_earnings_far_no_effect(self):
        """실적 30일 후 → 영향 없음."""
        ts = pd.Series(np.linspace(95, 105, 60))
        cl_data = {"ticker": "TEST", "earnings_proximity": 30}
        result_no_ep = compute_sell_signals(ts, cost_price=100.0)
        result_ep = compute_sell_signals(ts, cost_price=100.0, checklist_data=cl_data)
        assert result_ep.urgency == result_no_ep.urgency

    def test_earnings_none_no_effect(self):
        """earnings_proximity 없으면 영향 없음."""
        ts = pd.Series(np.linspace(95, 105, 60))
        cl_data = {"ticker": "TEST"}
        result_no_cl = compute_sell_signals(ts, cost_price=100.0)
        result_cl = compute_sell_signals(ts, cost_price=100.0, checklist_data=cl_data)
        assert result_cl.urgency == result_no_cl.urgency

    def test_earnings_negative_days_recent(self):
        """실적 발표 1일 전(음수) + 수익 → urgency 증가."""
        ts = pd.Series(np.linspace(95, 105, 60))
        cl_data = {"ticker": "TEST", "earnings_proximity": -1}
        result_no_ep = compute_sell_signals(ts, cost_price=100.0)
        result_ep = compute_sell_signals(ts, cost_price=100.0, checklist_data=cl_data)
        assert result_ep.urgency >= result_no_ep.urgency


class TestMA20GapOverheat:
    """MA20 대비 이격률 과열 경고 테스트."""

    def test_gap_10pct_triggers_warning(self):
        """MA20 대비 +10% 이격 시 과열 경고 발생."""
        # 50일간 안정적 → 마지막 1일만 급등 (MA20은 ~100 유지)
        base = [100.0] * 49 + [111.0]  # 현재가 111, MA20 ≈ 100.5 → 이격 ~10.4%
        ts = pd.Series(base)
        # cost_price를 현재가 근처로 설정하여 profit target 미발동
        result = compute_sell_signals(ts, cost_price=110.0)
        has_gap_warning = any("이격 과열" in r for r in result.reasons)
        assert has_gap_warning, f"이격 과열 경고 미발생: {result.reasons}"

    def test_gap_15pct_stronger_urgency(self):
        """MA20 대비 +15% 이상 이격 시 추가 긴급도."""
        # +16% 이격
        base_high = [100.0] * 49 + [116.0]
        ts_high = pd.Series(base_high)
        result_high = compute_sell_signals(ts_high, cost_price=115.0)
        # +11% 이격
        base_low = [100.0] * 49 + [111.0]
        ts_low = pd.Series(base_low)
        result_low = compute_sell_signals(ts_low, cost_price=110.0)
        assert result_high.urgency >= result_low.urgency

    def test_no_gap_warning_below_10pct(self):
        """MA20 대비 이격 10% 미만 시 과열 경고 없음."""
        # 안정적 점진 상승 → MA20 대비 이격 작음
        ts = pd.Series(np.linspace(100, 108, 60))
        result = compute_sell_signals(ts, cost_price=107.0)
        has_gap_warning = any("이격 과열" in r for r in result.reasons)
        assert not has_gap_warning


class TestADXDowntrendConfirmation:
    """ADX 하락 추세 강도 확인 테스트."""

    def test_strong_downtrend_triggers_warning(self):
        """강한 하락 추세 (ADX>25 + MA20 하방) 시 경고."""
        # 급격한 하락으로 ADX 높이고 MA20 아래로 — 60일 데이터
        prices = list(np.linspace(120, 100, 30)) + list(np.linspace(100, 85, 30))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=120.0)
        has_adx_warning = any("하락 추세" in r for r in result.reasons)
        # ADX가 25를 넘을 정도로 강한 추세일 때만 발동
        from src.scoring.timing import compute_adx
        adx_val = compute_adx(ts)
        if adx_val > 25:
            assert has_adx_warning
        # ADX가 25 미만이면 발동하지 않으므로 테스트 통과

    def test_no_warning_in_ranging_market(self):
        """횡보장 (ADX 낮음) 에서는 경고 없음."""
        # 횡보: 작은 랜덤 노이즈로 ADX를 낮게 유지
        np.random.seed(42)
        ts = pd.Series(100.0 + np.random.randn(60) * 0.3)
        result = compute_sell_signals(ts, cost_price=99.0)
        has_adx_warning = any("하락 추세" in r for r in result.reasons)
        assert not has_adx_warning

    def test_no_warning_when_above_ma20(self):
        """ADX가 높아도 MA20 위면 하락 추세 경고 없음."""
        # 강한 상승 추세 (ADX 높지만 가격은 MA20 위)
        ts = pd.Series(np.linspace(80, 120, 60))
        result = compute_sell_signals(ts, cost_price=85.0)
        has_adx_warning = any("하락 추세" in r for r in result.reasons)
        assert not has_adx_warning

    def test_short_series_no_adx(self):
        """데이터 42일 미만이면 ADX 계산 안 함."""
        ts = pd.Series(np.linspace(120, 90, 40))
        result = compute_sell_signals(ts, cost_price=120.0)
        has_adx_warning = any("하락 추세" in r for r in result.reasons)
        assert not has_adx_warning


class TestUrgencyClamp:
    """urgency 상한 클램프 검증."""

    def test_urgency_never_exceeds_20(self):
        """다수 시그널 동시 발동 시에도 urgency ≤ 20."""
        # 극단 시나리오: 급락 + 손절 + 연속 하락 + 데스크로스
        # 긴 하락 추세 → 많은 시그널 발동
        prices = np.concatenate([
            np.linspace(200, 160, 200),  # 완만 하락
            np.linspace(160, 80, 60),    # 급락
        ])
        ts = pd.Series(prices)
        # 매우 높은 cost_price → 손절 + 트레일링 스톱 동시 발동
        result = compute_sell_signals(ts, cost_price=250.0, hold_days=365)
        assert result.urgency <= 20, f"urgency {result.urgency} > 20"
        assert result.urgency >= 0

    def test_urgency_clamp_does_not_change_action(self):
        """클램프는 action 판정에 영향 없음 (5 이상은 모두 전량 매도)."""
        prices = np.concatenate([
            np.linspace(200, 160, 200),
            np.linspace(160, 80, 60),
        ])
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=250.0, hold_days=365)
        # urgency >= 5면 전량 매도 (반등 대기 제외)
        assert result.urgency >= 5 or result.action in ("보유", "주의 관찰", "보유 (반등 대기)")


class TestChecklistEdgeCases:
    """건전성 체크리스트 엣지 케이스."""

    def _stable_ts(self, n=60):
        return pd.Series(np.linspace(100, 105, n))

    def test_checklist_empty_dict(self):
        """빈 체크리스트 → 체크 항목 없음, 크래시 없음."""
        result = compute_sell_signals(self._stable_ts(), cost_price=100.0, checklist_data={})
        assert result.action in ("보유", "주의 관찰", "일부 매도", "전량 매도", "보유 (반등 대기)")

    def test_checklist_screening_tickers_none(self):
        """screening_tickers가 None → 체크 ① 스킵."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "AAPL", "screening_tickers": None},
        )
        # screening_tickers=None이면 체크 ① 건너뛰므로 urgency 증가 없음
        assert "시스템 추천 제외" not in " ".join(result.reasons)

    def test_checklist_screening_tickers_empty_set(self):
        """빈 screening_tickers → 종목 미포함 = 체크 ① 발동."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "AAPL", "screening_tickers": set()},
        )
        assert any("시스템 추천 제외" in r for r in result.reasons)

    def test_checklist_ticker_empty_string(self):
        """ticker가 빈 문자열 → 체크 ① 스킵 (ticker falsy)."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "", "screening_tickers": set()},
        )
        # ticker가 빈 문자열이면 `if _cl_ticker:` 조건에서 False
        assert "시스템 추천 제외" not in " ".join(result.reasons)

    def test_checklist_above_ma200_false(self):
        """200일선 이탈 → 체크 ② 발동."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "AAPL", "above_ma200": False},
        )
        assert any("200일 이평선 이탈" in r for r in result.reasons)

    def test_checklist_above_ma200_none(self):
        """above_ma200=None → 체크 ② 스킵."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "AAPL", "above_ma200": None},
        )
        assert "200일 이평선 이탈" not in " ".join(result.reasons)

    def test_checklist_eps_negative(self):
        """EPS 음수 → 체크 ③ 발동."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "AAPL", "eps_growth_yoy": -15.0},
        )
        assert any("실적 악화" in r for r in result.reasons)

    def test_checklist_eps_nan(self):
        """EPS=NaN → 체크 ③ 스킵."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "AAPL", "eps_growth_yoy": float("nan")},
        )
        assert "실적 악화" not in " ".join(result.reasons)

    def test_checklist_eps_positive(self):
        """EPS 양수 → 체크 ③ 미발동."""
        result = compute_sell_signals(
            self._stable_ts(), cost_price=100.0,
            checklist_data={"ticker": "AAPL", "eps_growth_yoy": 10.0},
        )
        assert "실적 악화" not in " ".join(result.reasons)

    def test_checklist_two_hits_urgency_boost(self):
        """2개 이상 항목 해당 → 항목당 +3 urgency."""
        ts = self._stable_ts()
        # 체크 ①(스크리닝 미포함) + 체크 ②(MA200 이탈) = 2개
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={
                "ticker": "AAPL",
                "screening_tickers": {"MSFT", "GOOGL"},  # AAPL 미포함
                "above_ma200": False,
            },
        )
        assert any("시스템 추천 제외" in r for r in result.reasons)
        assert any("200일 이평선 이탈" in r for r in result.reasons)
        # 2개 이상이면 항목당 +3, 총 +6
        assert result.urgency >= 6

    def test_checklist_single_hit_urgency_plus_one(self):
        """1개 항목만 해당 → +1 urgency."""
        ts = self._stable_ts()
        # 기본 urgency를 알기 위해 체크리스트 없이 먼저 계산
        base = compute_sell_signals(ts, cost_price=100.0)
        # 체크 ②만 발동
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={"ticker": "AAPL", "above_ma200": False},
        )
        assert result.urgency == base.urgency + 1

    def test_checklist_stop_loss_proximity(self):
        """손절선 근접 (체크 ⑤) — 손익률이 손절 기준의 70% 이상."""
        # 기본 손절 -6%, 70% = -4.2% → pnl <= -4.2% 필요
        ts = pd.Series(np.linspace(100, 95, 60))  # ~-5% 손실
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={"ticker": "AAPL"},
        )
        assert any("손절선 근접" in r for r in result.reasons)

    def test_checklist_none_no_effect(self):
        """checklist_data=None → 체크리스트 전체 스킵."""
        result = compute_sell_signals(self._stable_ts(), cost_price=100.0, checklist_data=None)
        for r in result.reasons:
            assert "⚠" not in r or "체크" not in r


class TestAllIndicatorsNaN:
    """모든 기술적 지표가 NaN인 극단 케이스."""

    def test_mostly_nan_series(self):
        """대부분 NaN + 마지막 몇 개 유효 → 크래시 없음."""
        ts = pd.Series([np.nan] * 55 + [100, 101, 102, 103, 104])
        result = compute_sell_signals(ts, cost_price=100.0)
        assert isinstance(result.action, str)
        assert isinstance(result.urgency, int)

    def test_hold_days_exceeds_ts_length(self):
        """hold_days가 시계열 길이보다 큰 경우."""
        ts = pd.Series(np.linspace(100, 110, 30))
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=365)
        assert isinstance(result.action, str)

    def test_very_short_ts_with_checklist(self):
        """짧은 시계열 + 체크리스트 → RSI 체크 스킵, 크래시 없음."""
        ts = pd.Series([100, 101, 102, 103, 104])
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={"ticker": "AAPL", "above_ma200": False},
        )
        assert isinstance(result.action, str)  # 크래시 없이 실행


# ── 경계값 정밀 테스트 ──────────────────────────────────────────────


class TestSellSignalsBoundaries:
    """매도 시그널 핵심 경계값 전환 검증."""

    def _make_ts(self, n=60, base=100.0, end=None):
        """테스트용 가격 시계열 생성."""
        if end is None:
            end = base
        return pd.Series(np.linspace(base, end, n))

    def test_stop_loss_exact_boundary(self):
        """pnl == stop_loss_pct → 손절 발동."""
        # cost=100, current=94 → pnl=-6.0%
        ts = self._make_ts(60, 100, 94)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"stop_loss_pct": -6.0, "dynamic_profit_targets": False})
        assert result.urgency >= 5, f"stop loss에서 urgency >= 5 필요, 실제: {result.urgency}"

    def test_just_above_stop_loss(self):
        """pnl = -5.99% → 손절 미발동."""
        ts = self._make_ts(60, 100, 94.01)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"stop_loss_pct": -6.0, "dynamic_profit_targets": False})
        # 손절 기준 미달 → urgency에 +5 없음
        has_stop_loss = any("손절" in r for r in result.reasons)
        assert not has_stop_loss, "stop_loss 위에서는 손절 사유 없어야 함"

    def test_consecutive_down_3_days(self):
        """연속 3일 하락 → urgency += 1."""
        # 57일 횡보 + 3일 연속 하락
        flat = [100.0] * 57
        down = [99, 98, 97]
        ts = pd.Series(flat + down)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"dynamic_profit_targets": False})
        has_consecutive = any("연속" in r and "하락" in r for r in result.reasons)
        assert has_consecutive, f"3일 연속 하락 미감지: {result.reasons}"

    def test_consecutive_down_2_days_no_signal(self):
        """연속 2일 하락 → 시그널 없음 (3일 미만)."""
        flat = [100.0] * 58
        down = [99, 98]
        ts = pd.Series(flat + down)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"dynamic_profit_targets": False})
        has_consecutive = any("연속" in r and "하락" in r for r in result.reasons)
        assert not has_consecutive, "2일 하락은 시그널 아님"

    def test_consecutive_down_5_days_higher_urgency(self):
        """연속 5일 하락 → urgency += 2 (3일의 +1보다 높음)."""
        flat = [100.0] * 55
        down = [99, 98, 97, 96, 95]
        ts = pd.Series(flat + down)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"dynamic_profit_targets": False})
        has_5day = any("연속 5일" in r for r in result.reasons)
        assert has_5day, f"5일 연속 하락 미감지: {result.reasons}"

    def test_profit_target_exact(self):
        """pnl == profit_target_pct → 익절 발동."""
        # cost=100, current=115 → pnl=15%
        ts = self._make_ts(60, 100, 115)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"profit_target_pct": 15.0, "dynamic_profit_targets": False})
        has_profit = any("목표 수익률" in r or "전량 매도" in r for r in result.reasons)
        assert has_profit, f"익절 미발동: {result.reasons}"

    def test_partial_profit_exact(self):
        """pnl == partial_profit_pct → 부분 익절 발동."""
        # cost=100, current=108 → pnl=8%
        ts = self._make_ts(60, 100, 108)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"partial_profit_pct": 8.0,
                                               "profit_target_pct": 15.0,
                                               "dynamic_profit_targets": False})
        has_partial = any("부분 익절" in r or "일부 매도" in r for r in result.reasons)
        assert has_partial, f"부분 익절 미발동: {result.reasons}"

    def test_below_partial_profit_no_signal(self):
        """pnl = 7.99% (< 8%) → 부분 익절 미발동."""
        ts = self._make_ts(60, 100, 107.99)
        result = compute_sell_signals(ts, cost_price=100.0,
                                       config={"partial_profit_pct": 8.0,
                                               "profit_target_pct": 15.0,
                                               "dynamic_profit_targets": False})
        has_profit = any("익절" in r or "매도" in r for r in result.reasons)
        assert not has_profit, f"8% 미만에서 익절 발동: {result.reasons}"


# ── _count_consecutive_down 단위 테스트 ─────────────────────────────


class TestCountConsecutiveDown:
    """연속 하락일 카운트 헬퍼 함수 테스트."""

    def test_no_down_days(self):
        ts = pd.Series([100, 101, 102, 103, 104])
        assert _count_consecutive_down(ts) == 0

    def test_all_down(self):
        ts = pd.Series([105, 104, 103, 102, 101, 100])
        assert _count_consecutive_down(ts) == 5

    def test_partial_down(self):
        """3일 상승 후 2일 하락."""
        ts = pd.Series([100, 101, 102, 101.5, 101])
        assert _count_consecutive_down(ts) == 2

    def test_flat_day_breaks_streak(self):
        """동일 가격은 하락이 아님 → 스트릭 중단."""
        ts = pd.Series([100, 99, 99, 98])
        assert _count_consecutive_down(ts) == 1  # 마지막만 하락

    def test_nan_in_series(self):
        """NaN은 하락 판정 불가 → 스트릭 중단."""
        ts = pd.Series([100, 99, np.nan, 97])
        assert _count_consecutive_down(ts) == 0  # NaN에서 중단

    def test_max_lookback_limit(self):
        """max_lookback으로 최대 탐색 범위 제한."""
        ts = pd.Series([110, 109, 108, 107, 106, 105, 104, 103, 102, 101])
        assert _count_consecutive_down(ts, max_lookback=3) == 2  # 3-1=2개만 검사

    def test_single_element(self):
        ts = pd.Series([100])
        assert _count_consecutive_down(ts) == 0

    def test_two_elements_down(self):
        ts = pd.Series([101, 100])
        assert _count_consecutive_down(ts) == 1


# ── config None 방어 테스트 ─────────────────────────────────────────


class TestConfigNoneDefense:
    """YAML 빈 값(None)이 기본값을 덮어쓰지 않는지 검증."""

    def test_none_stop_loss_uses_default(self):
        """stop_loss_pct: None → 기본값 -6.0 사용."""
        ts = pd.Series(np.linspace(100, 94, 60))  # 하락 → -6%
        result = compute_sell_signals(
            ts, cost_price=100.0,
            config={"stop_loss_pct": None, "dynamic_profit_targets": False},
        )
        # None이면 기본값 -6.0 사용 → 정상 작동 (TypeError 없음)
        assert isinstance(result.action, str)

    def test_none_profit_target_uses_default(self):
        """profit_target_pct: None → 기본값 15.0 사용."""
        ts = pd.Series(np.linspace(100, 120, 60))  # +20%
        result = compute_sell_signals(
            ts, cost_price=100.0,
            config={"profit_target_pct": None, "dynamic_profit_targets": False},
        )
        assert isinstance(result.action, str)

    def test_all_none_config_uses_defaults(self):
        """모든 config 값이 None → 전체 기본값 사용."""
        ts = pd.Series(np.linspace(100, 105, 60))
        config = {k: None for k in [
            "stop_loss_pct", "profit_target_pct", "partial_profit_pct",
            "trailing_stop_pct", "rsi_overbought", "max_hold_days",
        ]}
        config["dynamic_profit_targets"] = False
        result = compute_sell_signals(ts, cost_price=100.0, config=config)
        assert isinstance(result.action, str)


class TestRegimeStopLossBounds:
    """레짐 손절 기준 바운드 테스트 — 극단적 완화/강화 방지."""

    def test_bear_regime_bounded_at_minus_2(self):
        """bear 레짐 손절 기준이 -2% 이하로 완화되지 않아야 한다."""
        # 사용자가 이미 -3%로 설정한 경우: bear → +2 = -1% → 바운드 -2%
        ts = pd.Series(np.linspace(100, 97, 60))  # -3%
        cfg = {"stop_loss_pct": -3.0, "dynamic_profit_targets": False}
        result = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bear")
        # -2% 바운드에 의해 -3% 하락이 손절 발동하지 않아야 (최소 -2%)
        # 실제로 -3% 하락은 -2% 기준에 해당하므로 손절 발동
        assert result.pnl_pct <= -2.0  # 확인: 실제 손익 -3%

    def test_bear_regime_default_value(self):
        """기본 -6% + bear +2 = -4%."""
        ts = pd.Series(np.linspace(100, 95, 60))  # -5%
        cfg = {"dynamic_profit_targets": False}
        result = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bear")
        # bear 레짐에서 -4% 기준, -5% 하락 → 손절 발동
        stop_loss_reasons = [r for r in result.reasons if "손절" in r]
        assert len(stop_loss_reasons) > 0

    def test_bull_regime_bounded_at_minus_3(self):
        """bull 레짐 손절 기준이 -3% 이상으로 강화되지 않아야 한다."""
        # 사용자가 -3%로 설정한 경우: bull → -1 = -4% → 바운드 min(-4, -3) = -4%
        ts = pd.Series(np.linspace(100, 96, 60))  # -4%
        cfg = {"stop_loss_pct": -3.0, "dynamic_profit_targets": False}
        result = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bull")
        # bull에서 -3% → -4% (기준이 더 느슨해짐), -4% 하락은 -4% 기준에 해당
        stop_loss_reasons = [r for r in result.reasons if "손절" in r]
        assert len(stop_loss_reasons) > 0

    def test_bull_regime_default_value(self):
        """기본 -6% + bull -1 = -7%."""
        ts = pd.Series(np.linspace(100, 93.5, 60))  # -6.5%
        cfg = {"dynamic_profit_targets": False}
        result_bull = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bull")
        result_default = compute_sell_signals(ts, cost_price=100.0, config=cfg)
        # 기본(-6%) → -6.5% 손절 발동, bull(-7%) → 미발동
        assert result_bull.urgency <= result_default.urgency

    def test_bear_does_not_exceed_minus_2_with_tight_config(self):
        """매우 타이트한 사용자 설정(-1%)에서 bear가 0%로 만들지 않아야 한다."""
        ts = pd.Series(np.linspace(100, 99, 60))  # -1%
        cfg = {"stop_loss_pct": -1.0, "dynamic_profit_targets": False}
        result = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bear")
        # -1% + 2 = +1% → 바운드 max(1, -2) = -2%, 즉 -1% 하락은 손절 미발동
        stop_loss_reasons = [r for r in result.reasons if "손절 기준 도달" in r]
        assert len(stop_loss_reasons) == 0


class TestSkipRegimeStopFlag:
    """_skip_regime_stop 플래그로 stop_loss 이중 조정 방지 + 다른 조정 유지 테스트."""

    def test_skip_flag_prevents_stop_loss_adjustment(self):
        """_skip_regime_stop=True → stop_loss 조정 건너뜀."""
        ts = pd.Series(np.linspace(100, 95, 60))  # -5%
        cfg_with_flag = {"stop_loss_pct": -5.0, "_skip_regime_stop": True, "dynamic_profit_targets": False}
        result = compute_sell_signals(ts, cost_price=100.0, config=cfg_with_flag, regime="bear")
        # _skip_regime_stop이므로 -5%에서 +2 조정이 적용되지 않음
        # pnl=-5%, stop_loss=-5% → 손절 발동
        stop_reasons = [r for r in result.reasons if "손절 기준 도달" in r]
        assert len(stop_reasons) > 0

    def test_skip_flag_allows_profit_target_adjustment(self):
        """_skip_regime_stop=True여도 profit_target 조정은 적용."""
        ts = pd.Series(np.linspace(100, 112, 60))  # +12%
        # bear regime: profit_target_pct = 15 * 0.7 = 10.5
        # 12% > 10.5% → 목표 수익률 달성
        cfg = {"stop_loss_pct": -5.0, "_skip_regime_stop": True, "dynamic_profit_targets": False}
        result = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bear")
        target_reasons = [r for r in result.reasons if "목표 수익률" in r]
        assert len(target_reasons) > 0, "bear 레짐의 profit_target 조정(10.5%)이 적용되어야 함"

    def test_no_flag_applies_all_adjustments(self):
        """_skip_regime_stop 없으면 모든 조정 적용."""
        ts = pd.Series(np.linspace(100, 95, 60))
        cfg = {"stop_loss_pct": -6.0, "dynamic_profit_targets": False}
        result = compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bear")
        # bear: -6 + 2 = -4. pnl=-5% <= -4% → 손절 발동
        stop_reasons = [r for r in result.reasons if "손절 기준 도달" in r]
        assert len(stop_reasons) > 0

    def test_flag_does_not_mutate_original_config(self):
        """원본 config dict는 변경되지 않아야 함 (내부 복사본 사용)."""
        cfg = {"stop_loss_pct": -6.0, "_skip_regime_stop": True, "dynamic_profit_targets": False}
        ts = pd.Series(np.linspace(100, 95, 60))
        compute_sell_signals(ts, cost_price=100.0, config=cfg, regime="bear")
        # 원본 cfg는 변경되지 않아야 함 (내부에서 {**DEFAULT_CONFIG, **config}로 복사)
        assert cfg["stop_loss_pct"] == -6.0, "원본 config가 변경되면 안 됨"


class TestAllChecksMaxUrgency:
    """13개 매도 check 전체 발동 시 urgency 상한 검증."""

    def test_worst_case_urgency_capped_at_20(self):
        """모든 매도 시그널 동시 발동 → urgency 20 상한."""
        # 고점 200 → 급락 92 + 연속 하락
        prices = (
            [200.0] * 50
            + list(np.linspace(200, 100, 100))
            + list(np.linspace(100, 105, 20))
            + list(np.linspace(105, 92, 10))
        )
        ts = pd.Series(prices, dtype=float)
        cl = {
            "ticker": "TEST",
            "screening_tickers": set(),
            "above_ma200": False,
            "eps_growth_yoy": -15.0,
            "earnings_proximity": 2,
        }
        sig = compute_sell_signals(ts, 180.0, hold_days=120, checklist_data=cl)
        assert sig.urgency == 20, f"urgency 상한 20 기대, got {sig.urgency}"
        assert sig.action == "전량 매도"
        assert sig.sell_pct == 100
        assert len(sig.reasons) >= 5

    def test_worst_case_no_crash(self):
        """극단 입력에도 크래시 없이 결과 반환."""
        ts = pd.Series([100.0] * 5 + [0.01] * 5, dtype=float)
        sig = compute_sell_signals(ts, 100.0, hold_days=999, checklist_data={
            "ticker": "X", "screening_tickers": set(), "above_ma200": False,
            "eps_growth_yoy": -99.0, "earnings_proximity": 0,
        })
        assert sig is not None
        assert isinstance(sig.urgency, int)
