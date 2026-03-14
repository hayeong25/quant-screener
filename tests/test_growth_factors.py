"""성장 팩터 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.factors.growth import GrowthFactors


class TestYoYGrowth:
    def test_normal_growth(self):
        current = pd.Series([120])
        previous = pd.Series([100])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(20.0)

    def test_decline(self):
        current = pd.Series([80])
        previous = pd.Series([100])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(-20.0)

    def test_zero_previous(self):
        """이전값 0 → NaN (0으로 나누기 방지)."""
        current = pd.Series([100])
        previous = pd.Series([0])
        result = GrowthFactors.yoy_growth(current, previous)
        assert pd.isna(result.iloc[0])

    def test_negative_previous(self):
        """음수 이전값 → NaN (의미 없는 성장률)."""
        current = pd.Series([100])
        previous = pd.Series([-50])
        result = GrowthFactors.yoy_growth(current, previous)
        assert pd.isna(result.iloc[0])

    def test_tiny_previous(self):
        """극소 이전값 → NaN (1e-10 미만)."""
        current = pd.Series([100])
        previous = pd.Series([1e-11])
        result = GrowthFactors.yoy_growth(current, previous)
        assert pd.isna(result.iloc[0])

    def test_same_value(self):
        current = pd.Series([100])
        previous = pd.Series([100])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(0.0)

    def test_multiple_stocks(self):
        current = pd.Series([120, 80, 100])
        previous = pd.Series([100, 100, 0])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(20.0)
        assert result.iloc[1] == pytest.approx(-20.0)
        assert pd.isna(result.iloc[2])

    def test_nan_input(self):
        current = pd.Series([120, np.nan])
        previous = pd.Series([100, 100])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(20.0)
        assert pd.isna(result.iloc[1])


class TestCAGR:
    def test_normal(self):
        start = pd.Series([100])
        end = pd.Series([200])
        result = GrowthFactors.cagr(start, end, years=3)
        expected = (2 ** (1/3) - 1) * 100
        assert result.iloc[0] == pytest.approx(expected, abs=0.01)

    def test_zero_years(self):
        start = pd.Series([100])
        end = pd.Series([200])
        result = GrowthFactors.cagr(start, end, years=0)
        assert pd.isna(result.iloc[0])

    def test_negative_years(self):
        start = pd.Series([100])
        end = pd.Series([200])
        result = GrowthFactors.cagr(start, end, years=-1)
        assert pd.isna(result.iloc[0])

    def test_zero_start(self):
        start = pd.Series([0])
        end = pd.Series([200])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])

    def test_negative_start(self):
        start = pd.Series([-100])
        end = pd.Series([200])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])

    def test_negative_end(self):
        """종료값 음수 → NaN."""
        start = pd.Series([100])
        end = pd.Series([-50])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])

    def test_no_growth(self):
        start = pd.Series([100])
        end = pd.Series([100])
        result = GrowthFactors.cagr(start, end, years=5)
        assert result.iloc[0] == pytest.approx(0.0)

    def test_one_year(self):
        start = pd.Series([100])
        end = pd.Series([150])
        result = GrowthFactors.cagr(start, end, years=1)
        assert result.iloc[0] == pytest.approx(50.0)

    def test_extreme_ratio_capped(self):
        """극단적 비율 (>1e6) → NaN."""
        start = pd.Series([1])
        end = pd.Series([2_000_000])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])

    def test_multiple_stocks(self):
        start = pd.Series([100, 200, 50])
        end = pd.Series([200, 100, 100])
        result = GrowthFactors.cagr(start, end, years=2)
        assert result.iloc[0] > 0  # 성장
        assert result.iloc[1] < 0  # 감소
        assert result.iloc[2] > 0  # 성장
