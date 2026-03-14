"""속성 기반 테스트 — Hypothesis로 수학 함수의 불변식 검증."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from hypothesis.extra.pandas import series as pd_series

from src.backtest.metrics import PerformanceMetrics
from src.scoring.normalizer import Normalizer
from src.scoring.timing import compute_rsi, compute_bollinger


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
