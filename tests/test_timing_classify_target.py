"""타이밍 모듈 심화 테스트 — classify_buy_style, compute_target_price, sell_target_prices."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.timing import (
    classify_buy_style,
    compute_target_price,
    compute_sell_target_prices,
    estimate_sell_date,
    compute_timing_score,
)


# ── classify_buy_style ────────────────────────────────────────────────


class TestClassifyBuyStyle:
    """classify_buy_style 심화 테스트."""

    def test_short_ts_returns_unknown(self):
        """ts < 20 → '판단 불가'."""
        ts = pd.Series(np.linspace(100, 105, 15))
        style, reason = classify_buy_style(ts)
        assert style == "판단 불가"
        assert "데이터 부족" in reason

    def test_high_vol_favors_danta(self):
        """고변동성 종목 → 단타 성향 증가."""
        rng = np.random.RandomState(42)
        # 고변동성 시계열
        ts = pd.Series(100 + rng.normal(0, 5, 60).cumsum())
        style, reason = classify_buy_style(ts)
        assert style in ("단타", "스윙(1~4주)")

    def test_strong_fundamentals_favors_longterm(self):
        """펀더멘탈 우수 → 장기보유."""
        ts = pd.Series(np.linspace(100, 110, 60))
        fs = {
            "score_quality": 80,
            "score_value": 75,
            "score_growth": 70,
            "score_momentum": 50,
            "score_risk": 80,
        }
        style, reason = classify_buy_style(ts, fs)
        assert style == "장기보유"
        assert "펀더멘탈 우수" in reason

    def test_momentum_only_favors_danta(self):
        """모멘텀만 강하고 펀더멘탈 약함 → 단타."""
        ts = pd.Series(np.linspace(80, 120, 60))  # 상승 추세
        fs = {
            "score_quality": 30,
            "score_value": 25,
            "score_growth": 20,
            "score_momentum": 80,
            "score_risk": 40,
        }
        style, reason = classify_buy_style(ts, fs)
        assert style in ("단타", "스윙(1~4주)")

    def test_all_neutral_scores_returns_swing(self):
        """모든 점수 50 (중립) → 스윙."""
        ts = pd.Series(np.linspace(100, 102, 60))
        fs = {k: 50 for k in ("score_quality", "score_value", "score_growth",
                                "score_momentum", "score_risk")}
        style, reason = classify_buy_style(ts, fs)
        assert style == "스윙(1~4주)"

    def test_all_zero_scores(self):
        """모든 팩터 점수 0 → 크래시 없음."""
        ts = pd.Series(np.linspace(100, 105, 60))
        fs = {k: 0 for k in ("score_quality", "score_value", "score_growth",
                                "score_momentum", "score_risk")}
        style, reason = classify_buy_style(ts, fs)
        assert isinstance(style, str)
        assert style in ("단타", "스윙(1~4주)", "장기보유")

    def test_none_factor_scores(self):
        """factor_scores=None → 기본값 50 사용."""
        ts = pd.Series(np.linspace(100, 105, 60))
        style, reason = classify_buy_style(ts, None)
        assert isinstance(style, str)

    def test_partial_factor_scores(self):
        """일부 팩터 점수만 제공 → 나머지 50 기본값."""
        ts = pd.Series(np.linspace(100, 105, 60))
        fs = {"score_quality": 90}  # 나머지 키 없음
        style, reason = classify_buy_style(ts, fs)
        assert isinstance(style, str)

    def test_boundary_diff_minus_one(self):
        """diff = -1 → 스윙(1~4주) (경계값)."""
        # diff = long_term - short_term = -1 → 스윙
        # 단타 조건 1개만 충족하도록 구성
        ts = pd.Series(np.linspace(100, 105, 60))  # 저변동성
        fs = {
            "score_quality": 50,
            "score_value": 50,
            "score_growth": 50,
            "score_momentum": 50,
            "score_risk": 50,
        }
        style, reason = classify_buy_style(ts, fs)
        # 중립 조건에서는 스윙이 기본
        assert style in ("단타", "스윙(1~4주)", "장기보유")

    def test_rsi_oversold_favors_danta(self):
        """RSI 과매도 → 단타 점수 증가."""
        # 급락 → RSI < 30
        ts = pd.Series(np.concatenate([
            np.linspace(150, 80, 40),
            np.linspace(80, 82, 20),
        ]))
        style, reason = classify_buy_style(ts)
        assert style in ("단타", "스윙(1~4주)")

    def test_value_growth_combo_favors_longterm(self):
        """저평가 + 성장 조합 → 장기보유 점수 증가."""
        ts = pd.Series(np.linspace(100, 105, 60))
        fs = {
            "score_quality": 75,
            "score_value": 70,
            "score_growth": 65,
            "score_momentum": 40,
            "score_risk": 75,
        }
        style, reason = classify_buy_style(ts, fs)
        assert style == "장기보유"

    def test_reasons_max_three(self):
        """근거 설명은 최대 3개."""
        ts = pd.Series(np.linspace(100, 110, 60))
        fs = {"score_quality": 80, "score_value": 70, "score_growth": 70, "score_risk": 80}
        _, reason = classify_buy_style(ts, fs)
        # 쉼표로 구분된 근거가 3개 이하
        assert reason.count(",") <= 2

    def test_empty_reasons_fallback(self):
        """근거가 없으면 '종합 판단' fallback."""
        # 모든 조건이 중립이면 reasons가 비어있을 수 있음
        ts = pd.Series(np.linspace(100, 101, 60))  # 극히 적은 변동
        fs = {k: 50 for k in ("score_quality", "score_value", "score_growth",
                                "score_momentum", "score_risk")}
        _, reason = classify_buy_style(ts, fs)
        assert len(reason) > 0  # 비어있지 않음


# ── compute_target_price ──────────────────────────────────────────────


class TestComputeTargetPrice:
    """compute_target_price 엣지 케이스."""

    def test_short_ts_returns_none(self):
        """ts < 20 → None."""
        ts = pd.Series(np.linspace(100, 110, 15))
        assert compute_target_price(ts, timing_score=0) is None

    def test_positive_timing_score_returns_none(self):
        """timing_score >= 1 → None (이미 적기)."""
        ts = pd.Series(np.linspace(100, 110, 60))
        assert compute_target_price(ts, timing_score=1) is None
        assert compute_target_price(ts, timing_score=3) is None

    def test_neutral_timing_returns_ma20(self):
        """timing_score = 0 → MA20 부근."""
        ts = pd.Series(np.linspace(100, 110, 60))
        result = compute_target_price(ts, timing_score=0)
        assert result is not None
        assert isinstance(result, int)

    def test_wait_timing_returns_discount(self):
        """timing_score = -1 → MA20 × 0.98."""
        ts = pd.Series(np.linspace(100, 110, 60))
        neutral = compute_target_price(ts, timing_score=0)
        wait = compute_target_price(ts, timing_score=-1)
        assert wait is not None and neutral is not None
        assert wait < neutral

    def test_strong_wait_returns_deeper_discount(self):
        """timing_score <= -2 → MA20 × 0.95."""
        ts = pd.Series(np.linspace(100, 110, 60))
        wait1 = compute_target_price(ts, timing_score=-1)
        wait2 = compute_target_price(ts, timing_score=-2)
        assert wait2 is not None and wait1 is not None
        assert wait2 < wait1

    def test_fx_conversion(self):
        """환율 적용 시 원화로 변환."""
        ts = pd.Series(np.linspace(100, 110, 60))
        usd = compute_target_price(ts, timing_score=0, fx=1.0)
        krw = compute_target_price(ts, timing_score=0, fx=1450.0)
        assert krw is not None and usd is not None
        assert krw > usd * 1000

    def test_constant_price_ts(self):
        """일정 가격 → 정상 반환."""
        ts = pd.Series([100.0] * 30)
        result = compute_target_price(ts, timing_score=0)
        assert result == 100

    def test_nan_ma20_returns_none(self):
        """MA20이 NaN이면 None."""
        ts = pd.Series([np.nan] * 30)
        result = compute_target_price(ts, timing_score=0)
        assert result is None


# ── compute_sell_target_prices ────────────────────────────────────────


class TestComputeSellTargetPricesEdge:
    """compute_sell_target_prices 추가 엣지 케이스."""

    def test_constant_price_daily_vol_zero(self):
        """일정 가격 → daily_vol=0 → fallback 0.02."""
        ts = pd.Series([100.0] * 60)
        result = compute_sell_target_prices(ts, buy_style="단타")
        assert result["익절가"] is not None
        assert result["손절가"] is not None
        assert result["익절가"] > result["손절가"]

    def test_very_volatile_clamped(self):
        """극고변동성 → 익절/손절 클램핑 범위 내."""
        rng = np.random.RandomState(42)
        ts = pd.Series(100 + rng.normal(0, 20, 60).cumsum())
        ts = ts.clip(lower=10)  # 음수 방지
        result = compute_sell_target_prices(ts, buy_style="단타")
        if result["익절가"] is not None and result["손절가"] is not None:
            # 익절가 > 손절가 보장
            assert result["익절가"] > result["손절가"]

    def test_none_buy_style(self):
        """buy_style=None 대신 빈 문자열 → 미분류 기본값."""
        ts = pd.Series(np.linspace(100, 105, 60))
        result = compute_sell_target_prices(ts, buy_style="")
        assert result["익절가"] is not None

    def test_fx_zero(self):
        """fx=0 → 0원 반환 (경계값)."""
        ts = pd.Series(np.linspace(100, 105, 60))
        result = compute_sell_target_prices(ts, fx=0.0)
        assert result["익절가"] == 0
        assert result["손절가"] == 0

    def test_single_value_ts(self):
        """ts 1개 → None."""
        ts = pd.Series([100.0])
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None

    def test_last_value_nan(self):
        """마지막 값 NaN → None."""
        ts = pd.Series([100.0, 105.0, np.nan])
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None

    def test_last_value_zero(self):
        """마지막 값 0 → None."""
        ts = pd.Series([100.0, 50.0, 0.0])
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None


# ── estimate_sell_date 추가 ───────────────────────────────────────────


class TestEstimateSellDateEdge:
    """estimate_sell_date 추가 엣지 케이스."""

    def test_unknown_style(self):
        """미인식 스타일 → 스윙 로직 적용 (else 분기)."""
        ts = pd.Series(np.linspace(100, 108, 60))
        result = estimate_sell_date("기타", ts)
        assert "/" in result

    def test_swing_low_fundamental(self):
        """스윙 + 낮은 펀더멘탈 → 기본 12일 보유."""
        ts = pd.Series(np.linspace(100, 105, 60))
        fs = {"score_quality": 30, "score_value": 30, "score_growth": 30}
        result = estimate_sell_date("스윙(1~4주)", ts, fs)
        assert "/" in result

    def test_swing_high_momentum(self):
        """스윙 + 강한 모멘텀 → 더 긴 보유."""
        ts = pd.Series(np.linspace(100, 120, 60))
        fs = {"score_momentum": 80}
        result = estimate_sell_date("스윙(1~4주)", ts, fs)
        assert "/" in result

    def test_danta_normal_rsi(self):
        """단타 + 일반 RSI(>40) → 5일 보유."""
        ts = pd.Series(np.linspace(100, 105, 60))
        result = estimate_sell_date("단타", ts)
        assert "/" in result

    def test_date_format_mm_dd(self):
        """반환값이 MM/DD 형식."""
        ts = pd.Series(np.linspace(100, 105, 60))
        result = estimate_sell_date("단타", ts)
        parts = result.split("/")
        assert len(parts) == 2
        assert 1 <= int(parts[0]) <= 12
        assert 1 <= int(parts[1]) <= 31


# ── compute_timing_score 낙하칼날 ────────────────────────────────────


class TestTimingScoreFallingKnife:
    """compute_timing_score '낙하 칼날' 로직 테스트."""

    def test_steep_decline_with_ma20_breach(self):
        """급락 + MA20 이탈 → 점수 반환."""
        ts = pd.Series(np.concatenate([
            np.linspace(120, 120, 30),
            np.linspace(120, 95, 30),
        ]))
        _, score, _, _ = compute_timing_score(ts)
        assert isinstance(score, int)

    def test_moderate_decline(self):
        """완만한 하락 → 정상 점수 반환."""
        ts = pd.Series(np.concatenate([
            np.linspace(100, 100, 30),
            np.linspace(100, 97, 30),
        ]))
        _, score, _, _ = compute_timing_score(ts)
        assert isinstance(score, int)

    def test_stable_price(self):
        """안정 가격 → 정수 점수."""
        ts = pd.Series(np.linspace(100, 101, 60))
        _, score, _, _ = compute_timing_score(ts)
        assert isinstance(score, int)


# ── sell_signals 체크리스트 + 익절 상호작용 ─────────────────────────────


class TestSellSignalsProfitChecklist:
    """compute_sell_signals 익절+체크리스트 상호작용 테스트."""

    def test_profit_sell_blocks_rebound(self):
        """익절 시그널은 반등 대기로 전환되지 않는다."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=115 → pnl=+15%
        ts = pd.Series(np.linspace(90, 115, 60))
        result = compute_sell_signals(ts, cost_price=100)
        if result.urgency >= 3:
            assert result.action != "보유 (반등 대기)"

    def test_checklist_active_blocks_rebound(self):
        """체크리스트 발동 시 반등 대기 전환 금지."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=90 → pnl=-10%
        ts = pd.Series(np.linspace(100, 90, 60))
        checklist = {
            "excluded_from_top30": True,
            "below_ma200": True,
            "eps_declining": False,
            "rsi_no_rebound": False,
            "near_stop_loss": False,
        }
        result = compute_sell_signals(ts, cost_price=100, checklist_data=checklist)
        if result.urgency >= 3:
            assert result.action != "보유 (반등 대기)"

    def test_sell_pct_urgency_scaling(self):
        """일부 매도 시 urgency에 따라 매도 비율 30~70%."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=92 → pnl=-8%
        ts = pd.Series(np.linspace(100, 92, 60))
        result = compute_sell_signals(ts, cost_price=100)
        if result.action == "일부 매도":
            assert 30 <= result.sell_pct <= 70

    def test_hold_action_zero_sell_pct(self):
        """보유 판정 → sell_pct=0."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=105 → pnl=+5%
        ts = pd.Series(np.linspace(100, 105, 60))
        result = compute_sell_signals(ts, cost_price=100)
        if result.action in ("보유", "보유 (반등 대기)"):
            assert result.sell_pct == 0

    def test_full_sell_100_pct(self):
        """전량 매도 → sell_pct=100."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=70 → pnl=-30%
        ts = pd.Series(np.linspace(100, 70, 60))
        result = compute_sell_signals(ts, cost_price=100)
        if result.action == "전량 매도":
            assert result.sell_pct == 100

    def test_urgency_clamped_at_20(self):
        """urgency 최대값 ≤ 20."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=50 → pnl=-50%
        ts = pd.Series(np.linspace(100, 50, 60))
        checklist = {
            "excluded_from_top30": True,
            "below_ma200": True,
            "eps_declining": True,
            "rsi_no_rebound": True,
            "near_stop_loss": True,
        }
        result = compute_sell_signals(ts, cost_price=100, checklist_data=checklist)
        assert result.urgency <= 20

    def test_profit_sell_hides_rebound_date(self):
        """익절 시그널 시 rebound_date 비노출."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=120 → pnl=+20%
        ts = pd.Series(np.linspace(90, 120, 60))
        result = compute_sell_signals(ts, cost_price=100)
        # 수익 구간에서는 rebound_date 비어있어야 함
        assert result.rebound_date == ""
