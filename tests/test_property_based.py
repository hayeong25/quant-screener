"""속성 기반 테스트 — Hypothesis로 수학 함수의 불변식 검증."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from hypothesis.extra.pandas import series as pd_series

from src.backtest.metrics import PerformanceMetrics
from src.scoring.normalizer import Normalizer
from src.scoring.timing import compute_rsi, compute_bollinger, compute_timing_score, compute_adx
from src.scoring.sell_signals import compute_sell_signals, SellSignal, sell_urgency_label
from src.scoring.holdings import compute_holding_score, upside_label
from src.scoring.sell_signals import analyze_followup_sell, _count_consecutive_down
from src.scoring.etf_scoring import compute_etf_score, compute_etf_qty
from src.scoring.moving_averages import safe_ma_value, compute_ma_percentage, detect_ma_crossover


# ── Hypothesis 전략 ──────────────────────────────────────────────────

float_series = st.lists(
    st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    min_size=5, max_size=300,
).map(pd.Series)

price_series = st.lists(
    st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
    min_size=20, max_size=200,
).map(pd.Series)

normalizable_series = st.lists(
    st.floats(min_value=-1000, max_value=1000, allow_nan=False, allow_infinity=False),
    min_size=5, max_size=100,
).map(pd.Series)


# ── PerformanceMetrics 불변식 ────────────────────────────────────────


class TestMetricsInvariants:
    """성과 지표의 수학적 불변식 검증."""

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_cagr_is_finite(self, returns):
        """CAGR은 항상 유한한 값이다."""
        result = PerformanceMetrics.cagr(returns)
        assert np.isfinite(result)

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_sharpe_is_finite(self, returns):
        """Sharpe ratio는 항상 유한한 값이다."""
        result = PerformanceMetrics.sharpe_ratio(returns)
        assert np.isfinite(result)

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_sortino_is_finite(self, returns):
        """Sortino ratio는 항상 유한한 값이다."""
        result = PerformanceMetrics.sortino_ratio(returns)
        assert np.isfinite(result)

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_mdd_is_non_positive(self, returns):
        """MDD는 항상 0 이하이다."""
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd <= 0.0 + 1e-10

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_mdd_is_finite(self, returns):
        """MDD는 항상 유한한 값이다."""
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert np.isfinite(mdd)

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_calmar_bounded(self, returns):
        """Calmar ratio는 [-100, 100] 범위 내이다."""
        calmar = PerformanceMetrics.calmar_ratio(returns)
        assert -100 <= calmar <= 100

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_calculate_all_keys(self, returns):
        """calculate_all은 항상 필수 키를 포함한다."""
        result = PerformanceMetrics.calculate_all(returns)
        expected = {"cagr", "sharpe_ratio", "sortino_ratio", "max_drawdown",
                    "calmar_ratio", "volatility", "total_return"}
        assert expected.issubset(result.keys())

    @given(returns=float_series)
    @settings(max_examples=50)
    def test_calculate_all_finite(self, returns):
        """calculate_all의 모든 값은 유한하다."""
        result = PerformanceMetrics.calculate_all(returns)
        for k, v in result.items():
            assert np.isfinite(v), f"{k}={v}"


# ── Normalizer 불변식 ────────────────────────────────────────────────


class TestNormalizerInvariants:
    """정규화의 수학적 불변식 검증."""

    @given(data=normalizable_series)
    @settings(max_examples=50)
    def test_percentile_range(self, data):
        """percentile_rank은 [0, 100] 범위이다."""
        assume(len(data) >= 2)
        result = Normalizer.percentile_rank(data)
        valid = result.dropna()
        if len(valid) > 0:
            assert valid.min() >= -1e-10
            assert valid.max() <= 100 + 1e-10

    @given(data=normalizable_series)
    @settings(max_examples=50)
    def test_minmax_range(self, data):
        """minmax는 [0, 1] 범위이다."""
        assume(len(data) >= 2)
        result = Normalizer.minmax(data)
        valid = result.dropna()
        if len(valid) > 0:
            assert valid.min() >= -1e-10
            assert valid.max() <= 1 + 1e-10

    @given(data=normalizable_series)
    @settings(max_examples=50)
    def test_zscore_is_finite(self, data):
        """zscore는 항상 유한한 값이다 (NaN 제외)."""
        result = Normalizer.zscore(data)
        valid = result.dropna()
        if len(valid) > 0:
            assert all(np.isfinite(v) for v in valid)

    @given(data=normalizable_series)
    @settings(max_examples=50)
    def test_percentile_preserves_length(self, data):
        """percentile_rank은 길이를 보존한다."""
        result = Normalizer.percentile_rank(data)
        assert len(result) == len(data)

    @given(data=normalizable_series)
    @settings(max_examples=50)
    def test_normalize_no_crash(self, data):
        """normalize는 어떤 입력에도 크래시하지 않는다."""
        norm = Normalizer()
        for method in ("percentile", "zscore", "minmax"):
            result = norm.normalize(data, method=method)
            assert len(result) == len(data)


# ── RSI 불변식 ────────────────────────────────────────────────────────


class TestRSIInvariants:
    """RSI의 수학적 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=50)
    def test_rsi_range(self, prices):
        """RSI는 [0, 100] 범위이다."""
        rsi = compute_rsi(prices)
        if not np.isnan(rsi):
            assert 0 <= rsi <= 100

    @given(prices=price_series)
    @settings(max_examples=50)
    def test_rsi_is_numeric(self, prices):
        """RSI는 항상 숫자이다."""
        rsi = compute_rsi(prices)
        assert isinstance(rsi, (int, float, np.integer, np.floating))


# ── Bollinger 불변식 ──────────────────────────────────────────────────


class TestBollingerInvariants:
    """볼린저 밴드의 수학적 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=50)
    def test_bollinger_order(self, prices):
        """upper >= mid >= lower (NaN이 아닌 경우)."""
        upper, mid, lower = compute_bollinger(prices)
        if not np.isnan(upper) and not np.isnan(lower):
            assert upper >= mid - 1e-10
            assert mid >= lower - 1e-10

    @given(prices=price_series)
    @settings(max_examples=50)
    def test_bollinger_finite(self, prices):
        """볼린저 밴드 값은 유한하다 (NaN이 아닌 경우)."""
        upper, mid, lower = compute_bollinger(prices)
        for val in (upper, mid, lower):
            if not np.isnan(val):
                assert np.isfinite(val)


# ── sell_signals 불변식 ──────────────────────────────────────────────


class TestSellSignalInvariants:
    """매도 시그널의 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_sell_signal_valid_action(self, prices):
        """action은 항상 유효한 값이다."""
        assume(len(prices) >= 5)
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        valid_actions = {"보유", "주의 관찰", "일부 매도", "전량 매도", "보유 (반등 대기)"}
        assert result.action in valid_actions

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_sell_signal_urgency_bounded(self, prices):
        """urgency는 0~20 범위이다."""
        assume(len(prices) >= 5)
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        assert 0 <= result.urgency <= 20

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_sell_signal_pnl_finite(self, prices):
        """pnl_pct는 유한한 값이다."""
        assume(len(prices) >= 5)
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        assert np.isfinite(result.pnl_pct)

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_sell_signal_sell_pct_range(self, prices):
        """sell_pct는 0~100 범위이다."""
        assume(len(prices) >= 5)
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        assert 0 <= result.sell_pct <= 100

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_sell_signal_reasons_nonempty(self, prices):
        """reasons는 항상 비어있지 않다."""
        assume(len(prices) >= 5)
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        assert len(result.reasons) >= 1

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_sell_signal_consistency(self, prices):
        """action과 urgency의 일관성 검증."""
        assume(len(prices) >= 5)
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        if result.action == "전량 매도":
            assert result.urgency >= 5
            assert result.sell_pct == 100
        elif result.action == "보유":
            assert result.urgency == 0
            assert result.sell_pct == 0

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_sell_signal_summary_is_string(self, prices):
        """summary 프로퍼티는 항상 비어있지 않은 문자열이다."""
        assume(len(prices) >= 5)
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        assert isinstance(result.summary, str)
        assert len(result.summary) > 0

    @given(urgency=st.integers(min_value=-5, max_value=25))
    def test_sell_urgency_label_always_valid(self, urgency):
        """sell_urgency_label은 모든 정수 입력에 유효한 라벨을 반환한다."""
        label = sell_urgency_label(urgency)
        assert label in {"즉시 매도", "매도 권장", "주의 관찰", "안전"}

    @given(prices=st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=200, max_size=400,
    ).map(pd.Series))
    @settings(max_examples=30)
    def test_rebound_date_consistency(self, prices):
        """반등대기 action이면 sell_pct가 0이어야 한다."""
        result = compute_sell_signals(prices, cost_price=float(prices.iloc[0]))
        if result.action == "보유 (반등 대기)":
            assert result.sell_pct == 0


# ── timing_score 불변식 ──────────────────────────────────────────────


class TestTimingScoreInvariants:
    """타이밍 점수의 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_timing_score_range(self, prices):
        """타이밍 점수는 [-3, 3] 범위이다."""
        assume(len(prices) >= 20)
        _, score, _, _ = compute_timing_score(prices)
        assert -3 <= score <= 3

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_timing_rsi_range(self, prices):
        """타이밍 RSI는 [0, 100] 범위이다."""
        assume(len(prices) >= 20)
        _, _, rsi, _ = compute_timing_score(prices)
        assert 0 <= rsi <= 100

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_timing_returns_tuple(self, prices):
        """compute_timing_score는 항상 4-tuple을 반환한다."""
        result = compute_timing_score(prices)
        assert len(result) == 4
        assert isinstance(result[0], str)
        assert isinstance(result[1], int)


# ── compute_adx 불변식 ───────────────────────────────────────────────


class TestADXInvariants:
    """ADX의 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_adx_non_negative(self, prices):
        """ADX는 0 이상이다."""
        adx = compute_adx(prices)
        assert adx >= 0

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_adx_finite(self, prices):
        """ADX는 유한한 값이다."""
        adx = compute_adx(prices)
        assert np.isfinite(adx)


# ── holdings 불변식 ──────────────────────────────────────────────────


class TestHoldingsInvariants:
    """보유 종목 점수의 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_holding_score_is_int(self, prices):
        """holding_score는 항상 int이다."""
        score = compute_holding_score(prices, 0.0, {})
        assert isinstance(score, int)

    @given(score=st.one_of(
        st.floats(min_value=-100, max_value=200, allow_nan=False),
        st.just(float("nan")),
    ))
    @settings(max_examples=30)
    def test_upside_label_never_crashes(self, score):
        """upside_label은 어떤 입력에도 크래시하지 않는다."""
        result = upside_label(score)
        assert isinstance(result, str)

    @given(urgency=st.integers(min_value=-10, max_value=100))
    @settings(max_examples=30)
    def test_urgency_label_never_crashes(self, urgency):
        """sell_urgency_label은 어떤 정수에도 크래시하지 않는다."""
        result = sell_urgency_label(urgency)
        assert isinstance(result, str)
        assert result in {"안전", "주의 관찰", "매도 권장", "즉시 매도"}


# ── analyze_followup_sell 불변식 ────────────────────────────────────


class TestFollowupSellInvariants:
    """후속 매도 분석의 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_followup_returns_dict(self, prices):
        """analyze_followup_sell은 항상 dict를 반환한다."""
        assume(len(prices) >= 5)
        result = analyze_followup_sell(
            prices, cost_price=float(prices.iloc[0]),
            prev_signal_date="20260101", prev_pnl_pct=-5.0,
            prev_reasons=["테스트"],
        )
        assert isinstance(result, dict)

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_followup_has_required_keys(self, prices):
        """반환 dict에 필수 키가 포함된다."""
        assume(len(prices) >= 5)
        result = analyze_followup_sell(
            prices, cost_price=float(prices.iloc[0]),
            prev_signal_date="20260101", prev_pnl_pct=-3.0,
            prev_reasons=["테스트"],
        )
        required = {"advice", "advice_detail", "current_pnl_pct", "pnl_change", "rebound_target_date"}
        assert required.issubset(result.keys())

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_followup_advice_valid(self, prices):
        """advice는 유효한 값이다."""
        assume(len(prices) >= 5)
        result = analyze_followup_sell(
            prices, cost_price=float(prices.iloc[0]),
            prev_signal_date="20260101", prev_pnl_pct=-5.0,
            prev_reasons=["테스트"],
        )
        assert result["advice"] in {"즉시 매도", "반등 후 매도"}

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_followup_pnl_finite(self, prices):
        """current_pnl_pct는 유한하다."""
        assume(len(prices) >= 5)
        result = analyze_followup_sell(
            prices, cost_price=float(prices.iloc[0]),
            prev_signal_date="20260101", prev_pnl_pct=0.0,
            prev_reasons=[],
        )
        assert np.isfinite(result["current_pnl_pct"])


# ── ETF 스코어링 불변식 ─────────────────────────────────────────────


class TestEtfScoringInvariants:
    """ETF 스코어링의 불변식 검증."""

    @given(
        div_yield=st.floats(min_value=-0.1, max_value=0.3, allow_nan=False),
        vol=st.floats(min_value=0, max_value=1.0, allow_nan=False),
        ret_3m=st.floats(min_value=-50, max_value=50, allow_nan=False),
    )
    @settings(max_examples=50)
    def test_etf_score_is_finite(self, div_yield, vol, ret_3m):
        """ETF 점수는 항상 유한하다."""
        score = compute_etf_score(div_yield, vol, ret_3m)
        assert np.isfinite(score)

    @given(
        div_yield=st.floats(min_value=-0.1, max_value=0.3, allow_nan=False),
        vol=st.floats(min_value=0, max_value=1.0, allow_nan=False),
        ret_3m=st.floats(min_value=-50, max_value=50, allow_nan=False),
        beta=st.one_of(
            st.floats(min_value=-2, max_value=3, allow_nan=False),
            st.just(None),
            st.just(float("nan")),
        ),
    )
    @settings(max_examples=50)
    def test_etf_score_bounded(self, div_yield, vol, ret_3m, beta):
        """ETF 점수는 합리적 범위 내이다."""
        score = compute_etf_score(div_yield, vol, ret_3m, beta)
        assert -50 <= score <= 100

    @given(
        etf_score=st.floats(min_value=-50, max_value=100, allow_nan=False),
        timing=st.integers(min_value=-3, max_value=3),
    )
    @settings(max_examples=50)
    def test_etf_qty_valid(self, etf_score, timing):
        """ETF 추천 수량은 유효한 값이다."""
        result = compute_etf_qty(etf_score, timing)
        assert result in {"5주", "3주", "2주", "1주", "-"}


# ── 이동평균 불변식 ─────────────────────────────────────────────────


class TestMovingAverageInvariants:
    """이동평균 유틸리티의 불변식 검증."""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_safe_ma_value_finite_or_none(self, prices):
        """safe_ma_value는 유한값 또는 None을 반환한다."""
        for window in (20, 50):
            result = safe_ma_value(prices, window)
            assert result is None or np.isfinite(result)

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_ma_percentage_finite(self, prices):
        """compute_ma_percentage는 항상 유한한 값이다."""
        assume(len(prices) >= 20)
        ma = safe_ma_value(prices, 20)
        current = float(prices.iloc[-1])
        result = compute_ma_percentage(current, ma)
        assert np.isfinite(result)

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_crossover_returns_booleans(self, prices):
        """detect_ma_crossover는 (bool, bool) 튜플을 반환한다."""
        golden, dead = detect_ma_crossover(prices, fast_window=5, slow_window=20)
        assert isinstance(golden, (bool, np.bool_))
        assert isinstance(dead, (bool, np.bool_))

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_crossover_mutual_exclusion(self, prices):
        """골든크로스와 데드크로스는 동시에 True일 수 없다."""
        golden, dead = detect_ma_crossover(prices, fast_window=5, slow_window=20)
        assert not (golden and dead)


# ── _count_consecutive_down 속성 ───────────────────────────────────


class TestConsecutiveDownProperties:
    """_count_consecutive_down의 속성 기반 불변식."""

    @given(prices=price_series)
    @settings(max_examples=50)
    def test_result_is_non_negative(self, prices):
        """결과는 항상 0 이상이다."""
        count = _count_consecutive_down(prices)
        assert count >= 0

    @given(prices=price_series)
    @settings(max_examples=50)
    def test_result_bounded_by_series_length(self, prices):
        """결과는 시계열 길이 - 1을 초과할 수 없다."""
        count = _count_consecutive_down(prices)
        assert count <= max(0, len(prices) - 1)

    @given(prices=price_series)
    @settings(max_examples=50)
    def test_max_lookback_limits_result(self, prices):
        """max_lookback으로 결과 상한이 제한된다."""
        count = _count_consecutive_down(prices, max_lookback=3)
        assert count <= 2  # max_lookback=3 → range(1, 3) → 최대 2

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_monotonic_up_gives_zero(self, prices):
        """단조 증가 시계열은 연속 하락일 0이다."""
        mono_up = pd.Series(sorted(prices.values))
        count = _count_consecutive_down(mono_up)
        assert count == 0


# ── classify_buy_style 속성 ──────────────────────────────────────


from src.scoring.timing import classify_buy_style, estimate_sell_date


class TestClassifyBuyStyleProperties:
    """classify_buy_style의 속성 기반 불변식."""

    VALID_STYLES = {"단타", "스윙(1~4주)", "장기보유", "판단 불가"}

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_returns_valid_style(self, prices):
        """스타일은 항상 유효한 값이다."""
        style, reason = classify_buy_style(prices)
        assert style in self.VALID_STYLES

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_returns_nonempty_reason(self, prices):
        """근거 문자열은 항상 비어있지 않다."""
        _, reason = classify_buy_style(prices)
        assert isinstance(reason, str) and len(reason) > 0

    @given(
        prices=price_series,
        q=st.floats(min_value=0, max_value=100, allow_nan=False),
        v=st.floats(min_value=0, max_value=100, allow_nan=False),
        g=st.floats(min_value=0, max_value=100, allow_nan=False),
    )
    @settings(max_examples=30)
    def test_with_random_factor_scores(self, prices, q, v, g):
        """임의의 팩터 점수에서도 유효한 스타일을 반환한다."""
        assume(len(prices) >= 20)
        fs = {"score_quality": q, "score_value": v, "score_growth": g}
        style, reason = classify_buy_style(prices, factor_scores=fs)
        assert style in self.VALID_STYLES

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_short_series_returns_unknown(self, prices):
        """20일 미만 시계열은 '판단 불가'이다."""
        short = prices.iloc[:15]
        if len(short) < 20:
            style, _ = classify_buy_style(short)
            assert style == "판단 불가"


class TestEstimateSellDateProperties:
    """estimate_sell_date의 속성 기반 불변식."""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_long_term_returns_empty(self, prices):
        """장기보유 스타일은 항상 빈 문자열을 반환한다."""
        result = estimate_sell_date("장기보유", prices)
        assert result == ""

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_short_term_returns_date_format(self, prices):
        """단타 스타일은 MM/DD 형식 또는 빈 문자열을 반환한다."""
        assume(len(prices) >= 10)
        result = estimate_sell_date("단타", prices)
        if result:
            assert "/" in result
            parts = result.split("/")
            assert len(parts) == 2
            assert parts[0].isdigit() and parts[1].isdigit()

    @given(prices=price_series)
    @settings(max_examples=30)
    def test_swing_returns_date_format(self, prices):
        """스윙 스타일은 MM/DD 형식 또는 빈 문자열을 반환한다."""
        assume(len(prices) >= 10)
        result = estimate_sell_date("스윙(1~4주)", prices)
        if result:
            assert "/" in result


# ── _compute_dynamic_profit_targets 속성 테스트 ──────────────────────

from src.scoring.sell_signals import _compute_dynamic_profit_targets


class TestDynamicProfitTargetProperties:
    """동적 익절 기준의 수학적 불변식 검증."""

    # _compute_dynamic_profit_targets는 최소 ~40일 필요 → min_size=45
    _profit_prices = st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=45, max_size=400,
    ).map(pd.Series)

    @given(prices=_profit_prices)
    @settings(max_examples=50)
    def test_partial_less_than_target(self, prices):
        """부분 익절 기준은 항상 목표 수익률보다 낮다."""
        partial, target, trailing = _compute_dynamic_profit_targets(prices)
        assert partial < target, f"partial {partial} >= target {target}"

    @given(prices=_profit_prices)
    @settings(max_examples=50)
    def test_all_positive(self, prices):
        """모든 기준값은 양수."""
        partial, target, trailing = _compute_dynamic_profit_targets(prices)
        assert partial > 0
        assert target > 0
        assert trailing > 0

    @given(prices=_profit_prices)
    @settings(max_examples=50)
    def test_partial_bounded(self, prices):
        """부분 익절은 3~20% 범위."""
        partial, _, _ = _compute_dynamic_profit_targets(prices)
        assert 3.0 <= partial <= 20.0, f"partial {partial} out of [3, 20]"

    @given(prices=_profit_prices)
    @settings(max_examples=50)
    def test_target_bounded(self, prices):
        """목표 수익률은 5~30% 범위 (partial+2 이상)."""
        partial, target, _ = _compute_dynamic_profit_targets(prices)
        assert target >= partial + 2.0, f"target {target} < partial+2 ({partial + 2})"
        assert target <= 30.0, f"target {target} > 30"

    @given(prices=_profit_prices)
    @settings(max_examples=50)
    def test_trailing_bounded(self, prices):
        """트레일링 스톱은 3~10% 범위."""
        _, _, trailing = _compute_dynamic_profit_targets(prices)
        assert 3.0 <= trailing <= 10.0, f"trailing {trailing} out of [3, 10]"

    def test_short_series_returns_defaults(self):
        """40일 미만은 기본값 반환."""
        ts = pd.Series([100 + i * 0.1 for i in range(30)])
        partial, target, trailing = _compute_dynamic_profit_targets(ts)
        assert partial == 8.0
        assert target == 15.0
        assert trailing == 5.0

    def test_constant_price_uses_fallback(self):
        """변동 없는 가격은 변동성 기반 fallback 사용."""
        ts = pd.Series([100.0] * 60)
        partial, target, trailing = _compute_dynamic_profit_targets(ts)
        assert partial == 3.0  # 최소 바운드
        assert target >= partial + 2.0
        assert trailing == 3.0  # 최소 바운드


# ── Normalizer 불변식 ──────────────────────────────────────────────


class TestNormalizerInvariants:
    """정규화 함수의 수학적 불변식 검증."""

    @given(data=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=10, max_size=200,
    ))
    @settings(max_examples=30)
    def test_percentile_rank_bounded(self, data):
        """백분위 순위는 0~100 범위."""
        s = pd.Series(data)
        result = Normalizer.percentile_rank(s)
        valid = result.dropna()
        if not valid.empty:
            assert valid.min() >= 0.0
            assert valid.max() <= 100.0

    @given(data=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=10, max_size=200,
    ))
    @settings(max_examples=30)
    def test_minmax_bounded(self, data):
        """Min-Max 스케일링 결과는 0~1 범위."""
        s = pd.Series(data)
        result = Normalizer.minmax(s)
        valid = result.dropna()
        if not valid.empty:
            assert valid.min() >= -1e-10
            assert valid.max() <= 1.0 + 1e-10

    @given(data=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=10, max_size=200,
    ))
    @settings(max_examples=30)
    def test_zscore_mean_near_zero(self, data):
        """Z-score의 평균은 0에 수렴."""
        s = pd.Series(data)
        assume(s.std() > 1e-6)
        result = Normalizer.zscore(s)
        valid = result.dropna()
        if not valid.empty:
            assert abs(valid.mean()) < 1e-6

    @given(data=st.lists(
        st.floats(min_value=1.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        min_size=10, max_size=200,
    ))
    @settings(max_examples=30)
    def test_winsorize_clips_extremes(self, data):
        """윈저라이제이션 후 값은 원본 범위 이내."""
        s = pd.Series(data)
        result = Normalizer.winsorize(s, lower=0.05, upper=0.95)
        assert result.min() >= s.quantile(0.05) - 1e-10
        assert result.max() <= s.quantile(0.95) + 1e-10

    def test_all_same_values(self):
        """동일 값의 경우 zscore=0, minmax=0.5, percentile=중앙."""
        s = pd.Series([42.0] * 20)
        z = Normalizer.zscore(s)
        assert (z == 0.0).all()
        m = Normalizer.minmax(s)
        assert (m == 0.5).all()

    def test_inf_handling(self):
        """inf/-inf 값은 NaN으로 대체되어 계산에 영향을 주지 않는다."""
        s = pd.Series([1.0, 2.0, float("inf"), 4.0, float("-inf")])
        z = Normalizer.zscore(s)
        # inf가 NaN으로 변환되므로 유한한 값에 대해 정상 계산
        assert z.iloc[0:2].notna().all()
        p = Normalizer.percentile_rank(s)
        assert p.iloc[0:2].notna().all()


# ── compute_timing_score 불변식 ──────────────────────────────────


class TestTimingScoreInvariants:
    """타이밍 스코어의 수학적 불변식 검증."""

    @given(prices=st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=50, max_size=400,
    ).map(pd.Series))
    @settings(max_examples=30)
    def test_score_bounded(self, prices):
        """타이밍 점수는 -3 ~ +3 범위."""
        label, score, rsi, pct = compute_timing_score(prices)
        assert -3 <= score <= 3, f"score {score} out of [-3, 3]"

    @given(prices=st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=50, max_size=400,
    ).map(pd.Series))
    @settings(max_examples=30)
    def test_rsi_bounded(self, prices):
        """RSI는 0~100 범위."""
        _, _, rsi, _ = compute_timing_score(prices)
        assert 0 <= rsi <= 100, f"RSI {rsi} out of [0, 100]"

    @given(prices=st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=50, max_size=400,
    ).map(pd.Series))
    @settings(max_examples=30)
    def test_label_is_valid(self, prices):
        """라벨은 정의된 문자열 중 하나."""
        label, _, _, _ = compute_timing_score(prices)
        valid_labels = {"지금 매수", "매수 괜찮음", "중립", "조금 대기", "대기 권장"}
        assert label in valid_labels, f"invalid label: {label}"

    def test_short_series_returns_default(self):
        """20일 미만 → 판단 불가."""
        ts = pd.Series([100.0] * 10)
        label, score, rsi, pct = compute_timing_score(ts)
        assert label == "판단 불가"
        assert score == 0


# ── safe_ma_value 불변식 ─────────────────────────────────────────


class TestMovingAverageInvariants:
    """이동평균 함수의 불변식 검증."""

    @given(prices=st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=20, max_size=200,
    ).map(pd.Series))
    @settings(max_examples=30)
    def test_ma_within_price_range(self, prices):
        """이동평균은 가격 범위 내에 있다."""
        ma = safe_ma_value(prices, 20)
        if ma is not None:
            assert prices.min() <= ma + 1e-6
            assert ma <= prices.max() + 1e-6

    @given(prices=st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=20, max_size=200,
    ).map(pd.Series))
    @settings(max_examples=30)
    def test_ma_percentage_finite(self, prices):
        """MA 대비 편차율은 유한한 값."""
        ma = safe_ma_value(prices, 20)
        pct = compute_ma_percentage(float(prices.iloc[-1]), ma)
        assert pd.notna(pct)
        assert abs(pct) < 1e10  # 합리적 범위

    def test_insufficient_data_returns_none(self):
        """데이터 부족 시 None 반환."""
        ts = pd.Series([100.0] * 10)
        assert safe_ma_value(ts, 20) is None

    def test_crossover_insufficient_data(self):
        """데이터 부족 시 크로스오버 없음."""
        ts = pd.Series([100.0] * 50)
        golden, dead = detect_ma_crossover(ts, 50, 200)
        assert golden is False
        assert dead is False


# ── compute_holding_score 불변식 ──────────────────────────────────


class TestHoldingScoreInvariants:
    """보유 종목 점수의 수학적 불변식 검증."""

    @given(prices=st.lists(
        st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        min_size=20, max_size=200,
    ).map(pd.Series),
        pnl=st.floats(min_value=-50, max_value=100, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=30)
    def test_returns_int(self, prices, pnl):
        """점수는 항상 int 반환."""
        score = compute_holding_score(prices, pnl, {})
        assert isinstance(score, int)

    def test_empty_series_returns_zero(self):
        """빈 시리즈 → 0점."""
        assert compute_holding_score(pd.Series(dtype=float), 0.0, {}) == 0

    def test_none_series_returns_zero(self):
        """None 시리즈 → 0점."""
        assert compute_holding_score(None, 0.0, {}) == 0

    def test_deep_loss_reduces_score(self):
        """큰 손실은 점수를 낮춘다."""
        ts = pd.Series([100 + i * 0.1 for i in range(50)])
        score_break_even = compute_holding_score(ts, 0.0, {})
        score_deep_loss = compute_holding_score(ts, -30.0, {})
        assert score_deep_loss < score_break_even

    def test_none_fund_info_handled(self):
        """fund_info=None → 크래시 없이 처리."""
        ts = pd.Series([100 + i * 0.1 for i in range(50)])
        score = compute_holding_score(ts, 5.0, None)
        assert isinstance(score, int)


# ── compute_etf_score 불변식 ──────────────────────────────────────


class TestEtfScoreInvariants:
    """ETF 점수의 수학적 불변식 검증."""

    @given(
        div_yield=st.floats(min_value=0, max_value=0.1, allow_nan=False, allow_infinity=False),
        vol=st.floats(min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False),
        ret_3m=st.floats(min_value=-30, max_value=30, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=30)
    def test_score_is_finite(self, div_yield, vol, ret_3m):
        """ETF 점수는 유한한 float."""
        score = compute_etf_score(div_yield, vol, ret_3m)
        assert pd.notna(score)
        assert not np.isinf(score)

    def test_higher_div_yield_higher_score(self):
        """배당수익률이 높을수록 점수가 높다."""
        low_div = compute_etf_score(0.01, 0.1, 5.0)
        high_div = compute_etf_score(0.05, 0.1, 5.0)
        assert high_div > low_div

    def test_inverse_etf_penalized(self):
        """인버스 ETF (beta < 0)는 감점."""
        normal = compute_etf_score(0.03, 0.1, 5.0, beta=0.8)
        inverse = compute_etf_score(0.03, 0.1, 5.0, beta=-1.0)
        assert inverse < normal

    def test_nan_inputs_use_default(self):
        """NaN 입력은 기본값으로 대체하여 크래시 없음."""
        score = compute_etf_score(float("nan"), float("nan"), float("nan"))
        assert pd.notna(score)
        assert isinstance(score, float)
