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

    def test_cagr_negative_start_returns_nan(self):
        """음수 시작값에서 CAGR은 NaN이어야 한다 (허위 양성 방지)."""
        start = pd.Series([-100.0, -200.0])
        end = pd.Series([-200.0, -100.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])
        assert pd.isna(result.iloc[1])

    def test_cagr_zero_start_returns_nan(self):
        """시작값 0에서 CAGR은 NaN이어야 한다."""
        start = pd.Series([0.0])
        end = pd.Series([100.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])


class TestValueFactorsNegative:
    def test_pe_negative_eps_returns_nan(self):
        price = pd.Series([50.0, 50.0])
        eps = pd.Series([-5.0, 5.0])
        result = ValueFactors.pe_ratio(price, eps)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == pytest.approx(10.0)

    def test_pb_negative_book_returns_nan(self):
        price = pd.Series([50.0, 50.0])
        bv = pd.Series([-10.0, 10.0])
        result = ValueFactors.pb_ratio(price, bv)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == pytest.approx(5.0)

    def test_ev_to_ebitda_negative_ev_returns_nan(self):
        mcap = pd.Series([100.0])
        debt = pd.Series([0.0])
        cash = pd.Series([200.0])
        ebitda = pd.Series([50.0])
        result = ValueFactors.ev_to_ebitda(mcap, debt, cash, ebitda)
        assert pd.isna(result.iloc[0])

    def test_ev_to_ebitda_negative_ebitda_returns_nan(self):
        mcap = pd.Series([1000.0])
        debt = pd.Series([100.0])
        cash = pd.Series([50.0])
        ebitda = pd.Series([-30.0])
        result = ValueFactors.ev_to_ebitda(mcap, debt, cash, ebitda)
        assert pd.isna(result.iloc[0])


class TestQualityFactors:
    def test_roe_positive_equity(self):
        ni = pd.Series([100.0, -50.0])
        eq = pd.Series([500.0, 500.0])
        result = QualityFactors.roe(ni, eq)
        assert result.iloc[0] == pytest.approx(0.2)
        assert result.iloc[1] == pytest.approx(-0.1)

    def test_roe_negative_equity_nan(self):
        ni = pd.Series([100.0])
        eq = pd.Series([-200.0])
        result = QualityFactors.roe(ni, eq)
        assert pd.isna(result.iloc[0])

    def test_debt_to_equity_zero_equity_nan(self):
        debt = pd.Series([100.0])
        eq = pd.Series([0.0])
        result = QualityFactors.debt_to_equity(debt, eq)
        assert pd.isna(result.iloc[0])

    def test_gross_margin(self):
        gp = pd.Series([30.0, 50.0])
        rev = pd.Series([100.0, 200.0])
        result = QualityFactors.gross_margin(gp, rev)
        assert result.iloc[0] == pytest.approx(0.3)
        assert result.iloc[1] == pytest.approx(0.25)

    def test_piotroski_perfect_score(self):
        idx = pd.RangeIndex(2)
        result = QualityFactors.piotroski_f_score(
            net_income=pd.Series([100, 100], index=idx),
            roa=pd.Series([0.15, 0.15], index=idx),
            roa_prev=pd.Series([0.10, 0.10], index=idx),
            operating_cf=pd.Series([200, 200], index=idx),
            long_term_debt=pd.Series([50, 50], index=idx),
            long_term_debt_prev=pd.Series([100, 100], index=idx),
            current_ratio=pd.Series([2.0, 2.0], index=idx),
            current_ratio_prev=pd.Series([1.5, 1.5], index=idx),
            shares_outstanding=pd.Series([1000, 1000], index=idx),
            shares_outstanding_prev=pd.Series([1000, 1000], index=idx),
            gross_margin=pd.Series([0.40, 0.40], index=idx),
            gross_margin_prev=pd.Series([0.35, 0.35], index=idx),
            asset_turnover=pd.Series([1.2, 1.2], index=idx),
            asset_turnover_prev=pd.Series([1.0, 1.0], index=idx),
        )
        assert result.iloc[0] == 9

    def test_piotroski_worst_score(self):
        idx = pd.RangeIndex(1)
        result = QualityFactors.piotroski_f_score(
            net_income=pd.Series([-100], index=idx),
            roa=pd.Series([-0.05], index=idx),
            roa_prev=pd.Series([0.10], index=idx),
            operating_cf=pd.Series([-200], index=idx),
            long_term_debt=pd.Series([200], index=idx),
            long_term_debt_prev=pd.Series([100], index=idx),
            current_ratio=pd.Series([0.5], index=idx),
            current_ratio_prev=pd.Series([1.5], index=idx),
            shares_outstanding=pd.Series([2000], index=idx),
            shares_outstanding_prev=pd.Series([1000], index=idx),
            gross_margin=pd.Series([0.20], index=idx),
            gross_margin_prev=pd.Series([0.35], index=idx),
            asset_turnover=pd.Series([0.8], index=idx),
            asset_turnover_prev=pd.Series([1.0], index=idx),
        )
        assert result.iloc[0] == 0


class TestRiskFactors:
    def test_max_drawdown_negative(self):
        close = pd.Series([100, 110, 90, 80, 95, 100])
        mdd = RiskFactors.max_drawdown(close)
        # 최대 낙폭은 110 -> 80 = -27.27%
        assert mdd.min() < 0
