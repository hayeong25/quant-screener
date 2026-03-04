"""R160 Property-Based 테스트 — timing/sell_signals 모듈 자동 경계값 탐색."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hypothesis import given, settings, assume
from hypothesis import strategies as st


# ── 1) RSI 속성 ──────────────────────────────────────────────────

class TestRSIProperties:
    """compute_rsi의 수학적 불변량."""

    positive_floats = st.floats(
        min_value=0.01, max_value=1e6,
        allow_nan=False, allow_infinity=False,
    )

    @given(prices=st.lists(positive_floats, min_size=20, max_size=200))
    @settings(max_examples=200)
    def test_rsi_always_in_0_100(self, prices):
        """compute_rsi 출력은 항상 [0, 100]."""
        from src.scoring.timing import compute_rsi

        ts = pd.Series(prices)
        rsi = compute_rsi(ts, period=14)
        assert 0.0 <= rsi <= 100.0, f"RSI={rsi}"

    @given(n=st.integers(min_value=20, max_value=200))
    @settings(max_examples=50)
    def test_constant_price_rsi_50(self, n):
        """상수 가격 → RSI = 50."""
        from src.scoring.timing import compute_rsi

        ts = pd.Series([100.0] * n)
        rsi = compute_rsi(ts, period=14)
        assert rsi == pytest.approx(50.0, abs=0.1)

    @given(n=st.integers(min_value=20, max_value=200))
    @settings(max_examples=50)
    def test_monotone_up_rsi_near_100(self, n):
        """단조 증가 → RSI ≈ 100."""
        from src.scoring.timing import compute_rsi

        ts = pd.Series(range(1, n + 1), dtype=float)
        rsi = compute_rsi(ts, period=14)
        assert rsi >= 99.0, f"RSI={rsi}"

    @given(n=st.integers(min_value=20, max_value=200))
    @settings(max_examples=50)
    def test_monotone_down_rsi_near_0(self, n):
        """단조 감소 → RSI ≈ 0."""
        from src.scoring.timing import compute_rsi

        ts = pd.Series(range(n, 0, -1), dtype=float)
        rsi = compute_rsi(ts, period=14)
        assert rsi <= 1.0, f"RSI={rsi}"


# ── 2) Bollinger Band 속성 ────────────────────────────────────────

class TestBollingerProperties:
    """compute_bollinger의 수학적 불변량."""

    positive_floats = st.floats(
        min_value=0.01, max_value=1e6,
        allow_nan=False, allow_infinity=False,
    )

    @given(prices=st.lists(positive_floats, min_size=25, max_size=200))
    @settings(max_examples=200)
    def test_upper_geq_middle_geq_lower(self, prices):
        """upper >= middle >= lower."""
        from src.scoring.timing import compute_bollinger

        ts = pd.Series(prices)
        upper, middle, lower = compute_bollinger(ts)
        if upper != 0.0:  # non-degenerate case
            assert upper >= middle >= lower, (
                f"upper={upper}, middle={middle}, lower={lower}"
            )

    @given(n=st.integers(min_value=25, max_value=100))
    @settings(max_examples=50)
    def test_constant_price_bands_equal(self, n):
        """상수 가격 → upper = middle = lower = 0 (std=0)."""
        from src.scoring.timing import compute_bollinger

        ts = pd.Series([50.0] * n)
        upper, middle, lower = compute_bollinger(ts)
        # std = 0 → returns (0, 0, 0) per code
        assert upper == 0.0 and middle == 0.0 and lower == 0.0

    @given(prices=st.lists(positive_floats, min_size=5, max_size=15))
    @settings(max_examples=50)
    def test_short_series_returns_zeros(self, prices):
        """짧은 시계열 → (0, 0, 0)."""
        from src.scoring.timing import compute_bollinger

        ts = pd.Series(prices)
        assume(len(ts) < 20)
        upper, middle, lower = compute_bollinger(ts)
        assert upper == 0.0 and middle == 0.0 and lower == 0.0


# ── 3) MACD 속성 ─────────────────────────────────────────────────

class TestMACDProperties:
    """compute_macd_crossover 속성."""

    positive_floats = st.floats(
        min_value=0.01, max_value=1e6,
        allow_nan=False, allow_infinity=False,
    )

    @given(prices=st.lists(positive_floats, min_size=40, max_size=200))
    @settings(max_examples=200)
    def test_macd_returns_finite(self, prices):
        """MACD 출력은 항상 유한."""
        from src.scoring.timing import compute_macd_crossover

        ts = pd.Series(prices)
        curr, prev = compute_macd_crossover(ts)
        assert np.isfinite(curr), f"curr={curr}"
        assert np.isfinite(prev), f"prev={prev}"

    @given(prices=st.lists(positive_floats, min_size=5, max_size=30))
    @settings(max_examples=50)
    def test_short_series_zeros(self, prices):
        """짧은 시계열 → (0, 0)."""
        from src.scoring.timing import compute_macd_crossover

        ts = pd.Series(prices)
        assume(len(ts) < 36)
        curr, prev = compute_macd_crossover(ts)
        assert curr == 0.0 and prev == 0.0


# ── 4) SellSignal 속성 ───────────────────────────────────────────

class TestSellSignalProperties:
    """compute_sell_signals의 불변량."""

    @given(
        cost_multiplier=st.floats(min_value=0.5, max_value=2.0),
        hold_days=st.integers(min_value=0, max_value=365),
        seed=st.integers(min_value=0, max_value=2**31),
    )
    @settings(max_examples=200)
    def test_urgency_non_negative(self, cost_multiplier, hold_days, seed):
        """urgency는 항상 >= 0."""
        from src.scoring.sell_signals import compute_sell_signals

        rng = np.random.default_rng(seed)
        prices = 100 + np.cumsum(rng.normal(0, 2, 60))
        prices = np.maximum(prices, 1.0)  # 양수 보장
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=60))
        cost = float(prices[0]) * cost_multiplier

        sig = compute_sell_signals(ts, cost_price=cost, hold_days=hold_days)
        assert sig.urgency >= 0

    @given(
        cost_multiplier=st.floats(min_value=0.5, max_value=2.0),
        seed=st.integers(min_value=0, max_value=2**31),
    )
    @settings(max_examples=200)
    def test_action_in_valid_set(self, cost_multiplier, seed):
        """action은 유효한 문자열 집합."""
        from src.scoring.sell_signals import compute_sell_signals

        rng = np.random.default_rng(seed)
        prices = 100 + np.cumsum(rng.normal(0, 2, 60))
        prices = np.maximum(prices, 1.0)
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=60))
        cost = float(prices[0]) * cost_multiplier

        sig = compute_sell_signals(ts, cost_price=cost, hold_days=30)

        valid_actions = {"보유", "일부 매도", "전량 매도", "보유 (반등 대기)", "주의 관찰"}
        assert sig.action in valid_actions, f"action={sig.action}"

    @given(seed=st.integers(min_value=0, max_value=2**31))
    @settings(max_examples=100)
    def test_pnl_pct_matches_cost(self, seed):
        """pnl_pct가 cost_price 대비 정확."""
        from src.scoring.sell_signals import compute_sell_signals

        rng = np.random.default_rng(seed)
        prices = 100 + np.cumsum(rng.normal(0, 2, 60))
        prices = np.maximum(prices, 1.0)
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=60))
        cost = float(prices[0])

        sig = compute_sell_signals(ts, cost_price=cost, hold_days=30)
        expected_pnl = (float(ts.iloc[-1]) / cost - 1) * 100
        assert sig.pnl_pct == pytest.approx(expected_pnl, abs=0.01)
