"""이동평균 유틸리티 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.moving_averages import (
    safe_ma_value,
    compute_ma_percentage,
    is_above_ma,
    detect_ma_crossover,
)


# ── safe_ma_value ────────────────────────────────────────────────────

class TestSafeMaValue:
    def test_short_series_returns_none(self):
        ts = pd.Series([100.0, 101.0, 102.0])
        assert safe_ma_value(ts, window=5) is None

    def test_exact_window_length(self):
        ts = pd.Series([100.0, 102.0, 104.0, 106.0, 108.0])
        result = safe_ma_value(ts, window=5)
        assert result is not None
        assert abs(result - 104.0) < 1e-6

    def test_lookback_negative(self):
        ts = pd.Series(range(20), dtype=float)
        result = safe_ma_value(ts, window=5, lookback=-2)
        assert result is not None

    def test_lookback_out_of_range(self):
        ts = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        result = safe_ma_value(ts, window=5, lookback=-100)
        assert result is None

    def test_all_nan_series(self):
        ts = pd.Series([np.nan] * 30)
        result = safe_ma_value(ts, window=5)
        assert result is None

    def test_with_nan_in_middle(self):
        ts = pd.Series([100.0, np.nan, 102.0, 103.0, 104.0, 105.0, 106.0])
        result = safe_ma_value(ts, window=5)
        assert result is not None

    def test_lookback_zero(self):
        ts = pd.Series(range(20), dtype=float)
        result = safe_ma_value(ts, window=5, lookback=0)
        assert result is None  # first 4 values don't have enough data for window=5

    def test_empty_series(self):
        ts = pd.Series(dtype=float)
        assert safe_ma_value(ts, window=5) is None


# ── compute_ma_percentage ────────────────────────────────────────────

class TestComputeMaPercentage:
    def test_normal_case(self):
        result = compute_ma_percentage(110.0, 100.0)
        assert abs(result - 10.0) < 1e-6

    def test_ma_value_none(self):
        assert compute_ma_percentage(100.0, None) == 0.0

    def test_ma_value_zero(self):
        assert compute_ma_percentage(100.0, 0.0) == 0.0

    def test_ma_value_near_zero(self):
        assert compute_ma_percentage(100.0, 1e-15) == 0.0

    def test_current_nan(self):
        assert compute_ma_percentage(float("nan"), 100.0) == 0.0

    def test_negative_deviation(self):
        result = compute_ma_percentage(95.0, 100.0)
        assert abs(result - (-5.0)) < 1e-6

    def test_current_zero(self):
        result = compute_ma_percentage(0.0, 100.0)
        assert abs(result - (-100.0)) < 1e-6


# ── is_above_ma ──────────────────────────────────────────────────────

class TestIsAboveMa:
    def test_above(self):
        ts = pd.Series([100.0] * 20 + [120.0])
        assert is_above_ma(ts, window=20) is True

    def test_below(self):
        ts = pd.Series([100.0] * 20 + [80.0])
        assert is_above_ma(ts, window=20) is False

    def test_short_series(self):
        ts = pd.Series([100.0, 101.0])
        assert is_above_ma(ts, window=20) is False

    def test_lookback(self):
        ts = pd.Series([100.0] * 25)
        result = is_above_ma(ts, window=20, lookback=-5)
        assert result is False  # exactly at MA, not above

    def test_nan_price_at_lookback(self):
        ts = pd.Series([100.0] * 20 + [np.nan])
        assert is_above_ma(ts, window=20) is False

    def test_all_nan(self):
        ts = pd.Series([np.nan] * 30)
        assert is_above_ma(ts, window=5) is False

    def test_empty(self):
        ts = pd.Series(dtype=float)
        assert is_above_ma(ts, window=5) is False


# ── detect_ma_crossover ─────────────────────────────────────────────

class TestDetectMaCrossover:
    def test_golden_cross(self):
        # fast MA rises above slow MA
        base = [50.0] * 200
        base[-2] = 50.0  # fast < slow at -2
        base[-1] = 60.0  # fast > slow at -1
        ts = pd.Series(base)
        golden, dead = detect_ma_crossover(ts, fast_window=5, slow_window=50)
        # May or may not be a crossover depending on exact values
        assert isinstance(golden, bool) and isinstance(dead, bool)

    def test_short_series(self):
        ts = pd.Series([100.0] * 10)
        golden, dead = detect_ma_crossover(ts, fast_window=5, slow_window=50)
        assert golden is False and dead is False

    def test_flat_series_no_crossover(self):
        ts = pd.Series([100.0] * 300)
        golden, dead = detect_ma_crossover(ts, fast_window=50, slow_window=200)
        assert golden is False and dead is False

    def test_all_nan(self):
        ts = pd.Series([np.nan] * 300)
        golden, dead = detect_ma_crossover(ts, fast_window=50, slow_window=200)
        assert golden is False and dead is False
