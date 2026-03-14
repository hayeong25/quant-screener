"""퀄리티 팩터 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.factors.quality import QualityFactors


class TestROIC:
    def test_normal(self):
        nopat = pd.Series([100, 200])
        ic = pd.Series([1000, 500])
        result = QualityFactors.roic(nopat, ic)
        assert result.iloc[0] == pytest.approx(0.1)
        assert result.iloc[1] == pytest.approx(0.4)

    def test_zero_invested_capital(self):
        nopat = pd.Series([100])
        ic = pd.Series([0])
        result = QualityFactors.roic(nopat, ic)
        assert pd.isna(result.iloc[0])

    def test_negative_invested_capital(self):
        nopat = pd.Series([100])
        ic = pd.Series([-500])
        result = QualityFactors.roic(nopat, ic)
        assert pd.isna(result.iloc[0])

    def test_negative_nopat(self):
        nopat = pd.Series([-50])
        ic = pd.Series([1000])
        result = QualityFactors.roic(nopat, ic)
        assert result.iloc[0] == pytest.approx(-0.05)


class TestROE:
    def test_normal(self):
        ni = pd.Series([50])
        eq = pd.Series([500])
        assert QualityFactors.roe(ni, eq).iloc[0] == pytest.approx(0.1)

    def test_zero_equity(self):
        ni = pd.Series([50])
        eq = pd.Series([0])
        assert pd.isna(QualityFactors.roe(ni, eq).iloc[0])

    def test_negative_equity(self):
        ni = pd.Series([50])
        eq = pd.Series([-100])
        assert pd.isna(QualityFactors.roe(ni, eq).iloc[0])

    def test_loss(self):
        ni = pd.Series([-30])
        eq = pd.Series([500])
        assert QualityFactors.roe(ni, eq).iloc[0] == pytest.approx(-0.06)


class TestGrossMargin:
    def test_normal(self):
        gp = pd.Series([300])
        rev = pd.Series([1000])
        assert QualityFactors.gross_margin(gp, rev).iloc[0] == pytest.approx(0.3)

    def test_zero_revenue(self):
        gp = pd.Series([100])
        rev = pd.Series([0])
        assert pd.isna(QualityFactors.gross_margin(gp, rev).iloc[0])

    def test_negative_gross_profit(self):
        gp = pd.Series([-50])
        rev = pd.Series([1000])
        assert QualityFactors.gross_margin(gp, rev).iloc[0] == pytest.approx(-0.05)


class TestDebtToEquity:
    def test_normal(self):
        debt = pd.Series([200])
        eq = pd.Series([800])
        assert QualityFactors.debt_to_equity(debt, eq).iloc[0] == pytest.approx(0.25)

    def test_zero_equity(self):
        debt = pd.Series([200])
        eq = pd.Series([0])
        assert pd.isna(QualityFactors.debt_to_equity(debt, eq).iloc[0])

    def test_zero_debt(self):
        debt = pd.Series([0])
        eq = pd.Series([500])
        assert QualityFactors.debt_to_equity(debt, eq).iloc[0] == pytest.approx(0.0)


class TestPiotroskiFScore:
    def _make_series(self, val):
        return pd.Series([val])

    def test_perfect_score(self):
        """모든 조건 충족 → 9점."""
        score = QualityFactors.piotroski_f_score(
            net_income=self._make_series(100),
            roa=self._make_series(0.1),
            roa_prev=self._make_series(0.05),
            operating_cf=self._make_series(150),
            long_term_debt=self._make_series(100),
            long_term_debt_prev=self._make_series(200),
            current_ratio=self._make_series(2.0),
            current_ratio_prev=self._make_series(1.5),
            shares_outstanding=self._make_series(1000),
            shares_outstanding_prev=self._make_series(1000),
            gross_margin=self._make_series(0.4),
            gross_margin_prev=self._make_series(0.3),
            asset_turnover=self._make_series(0.8),
            asset_turnover_prev=self._make_series(0.7),
        )
        assert score.iloc[0] == 9

    def test_zero_score(self):
        """모든 조건 미충족 → 0점."""
        score = QualityFactors.piotroski_f_score(
            net_income=self._make_series(100),  # CF < NI 조건 위해 양수
            roa=self._make_series(-0.1),
            roa_prev=self._make_series(0.05),
            operating_cf=self._make_series(-50),  # CF < 0 ✗, CF < NI ✗
            long_term_debt=self._make_series(300),
            long_term_debt_prev=self._make_series(200),
            current_ratio=self._make_series(1.0),
            current_ratio_prev=self._make_series(1.5),
            shares_outstanding=self._make_series(1100),
            shares_outstanding_prev=self._make_series(1000),
            gross_margin=self._make_series(0.2),
            gross_margin_prev=self._make_series(0.3),
            asset_turnover=self._make_series(0.5),
            asset_turnover_prev=self._make_series(0.7),
        )
        assert score.iloc[0] == 0

    def test_partial_score(self):
        """일부 조건만 충족."""
        score = QualityFactors.piotroski_f_score(
            net_income=self._make_series(100),
            roa=self._make_series(0.1),       # > 0 ✓
            roa_prev=self._make_series(0.15),  # not improving ✗
            operating_cf=self._make_series(50),  # > 0 ✓, < net_income ✗
            long_term_debt=self._make_series(200),
            long_term_debt_prev=self._make_series(200),  # equal ✓
            current_ratio=self._make_series(1.5),
            current_ratio_prev=self._make_series(1.5),  # equal ✗
            shares_outstanding=self._make_series(1000),
            shares_outstanding_prev=self._make_series(1000),  # equal ✓
            gross_margin=self._make_series(0.3),
            gross_margin_prev=self._make_series(0.3),  # equal ✗
            asset_turnover=self._make_series(0.7),
            asset_turnover_prev=self._make_series(0.7),  # equal ✗
        )
        # ROA>0(1) + CF>0(1) + debt<=prev(1) + shares<=prev(1) = 4
        assert score.iloc[0] == 4

    def test_multiple_stocks(self):
        """여러 종목 동시 계산."""
        n = 3
        score = QualityFactors.piotroski_f_score(
            net_income=pd.Series([100, -50, 0]),
            roa=pd.Series([0.1, -0.05, 0.0]),
            roa_prev=pd.Series([0.05, 0.0, 0.0]),
            operating_cf=pd.Series([150, -30, 10]),
            long_term_debt=pd.Series([100, 200, 100]),
            long_term_debt_prev=pd.Series([100, 100, 100]),
            current_ratio=pd.Series([2.0, 1.0, 1.5]),
            current_ratio_prev=pd.Series([1.5, 1.5, 1.5]),
            shares_outstanding=pd.Series([1000, 1100, 1000]),
            shares_outstanding_prev=pd.Series([1000, 1000, 1000]),
            gross_margin=pd.Series([0.4, 0.2, 0.3]),
            gross_margin_prev=pd.Series([0.3, 0.3, 0.3]),
            asset_turnover=pd.Series([0.8, 0.5, 0.7]),
            asset_turnover_prev=pd.Series([0.7, 0.7, 0.7]),
        )
        assert len(score) == 3
        assert score.iloc[0] > score.iloc[1]  # 좋은 종목 > 나쁜 종목
