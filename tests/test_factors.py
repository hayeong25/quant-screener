"""팩터 계산 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.factors.value import ValueFactors
from src.factors.momentum import MomentumFactors
from src.factors.quality import QualityFactors
from src.factors.growth import GrowthFactors
from src.factors.risk import RiskFactors


class TestValueFactors:
    def test_pe_ratio(self):
        price = pd.Series([100.0, 200.0, 50.0])
        eps = pd.Series([10.0, 20.0, 5.0])
        result = ValueFactors.pe_ratio(price, eps)
        assert list(result) == [10.0, 10.0, 10.0]

    def test_pe_ratio_zero_eps(self):
        price = pd.Series([100.0])
        eps = pd.Series([0.0])
        result = ValueFactors.pe_ratio(price, eps)
        assert pd.isna(result.iloc[0])

    def test_fcf_yield(self):
        fcf = pd.Series([50.0, 100.0])
        mcap = pd.Series([1000.0, 2000.0])
        result = ValueFactors.fcf_yield(fcf, mcap)
        assert result.iloc[0] == pytest.approx(0.05)
        assert result.iloc[1] == pytest.approx(0.05)


class TestMomentumFactors:
    def test_rsi_range(self):
        np.random.seed(42)
        close = pd.Series(np.cumsum(np.random.randn(100)) + 100)
        rsi = MomentumFactors.rsi(close, period=14)
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()


class TestGrowthFactors:
    def test_yoy_growth(self):
        current = pd.Series([120.0, 200.0])
        previous = pd.Series([100.0, 100.0])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(20.0)
        assert result.iloc[1] == pytest.approx(100.0)

    def test_cagr(self):
        start = pd.Series([100.0])
        end = pd.Series([200.0])
        result = GrowthFactors.cagr(start, end, years=5)
        expected = (2.0 ** (1 / 5) - 1) * 100
        assert result.iloc[0] == pytest.approx(expected, rel=1e-4)


class TestRiskFactors:
    def test_max_drawdown_negative(self):
        close = pd.Series([100, 110, 90, 80, 95, 100])
        mdd = RiskFactors.max_drawdown(close)
        # 최대 낙폭은 110 -> 80 = -27.27%
        assert mdd.min() < 0
