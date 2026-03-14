"""가치 팩터 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.factors.value import ValueFactors


class TestPERatio:
    def test_normal(self):
        price = pd.Series([100])
        eps = pd.Series([10])
        assert ValueFactors.pe_ratio(price, eps).iloc[0] == pytest.approx(10.0)

    def test_zero_eps(self):
        price = pd.Series([100])
        eps = pd.Series([0])
        assert pd.isna(ValueFactors.pe_ratio(price, eps).iloc[0])

    def test_negative_eps(self):
        price = pd.Series([100])
        eps = pd.Series([-5])
        assert pd.isna(ValueFactors.pe_ratio(price, eps).iloc[0])

    def test_high_pe(self):
        price = pd.Series([1000])
        eps = pd.Series([1])
        assert ValueFactors.pe_ratio(price, eps).iloc[0] == pytest.approx(1000.0)

    def test_multiple_stocks(self):
        price = pd.Series([100, 200, 50])
        eps = pd.Series([10, -5, 25])
        result = ValueFactors.pe_ratio(price, eps)
        assert result.iloc[0] == pytest.approx(10.0)
        assert pd.isna(result.iloc[1])
        assert result.iloc[2] == pytest.approx(2.0)


class TestPBRatio:
    def test_normal(self):
        price = pd.Series([50])
        bvps = pd.Series([25])
        assert ValueFactors.pb_ratio(price, bvps).iloc[0] == pytest.approx(2.0)

    def test_zero_book_value(self):
        price = pd.Series([50])
        bvps = pd.Series([0])
        assert pd.isna(ValueFactors.pb_ratio(price, bvps).iloc[0])

    def test_negative_book_value(self):
        price = pd.Series([50])
        bvps = pd.Series([-10])
        assert pd.isna(ValueFactors.pb_ratio(price, bvps).iloc[0])


class TestEVToEBITDA:
    def test_normal(self):
        result = ValueFactors.ev_to_ebitda(
            market_cap=pd.Series([1000]),
            total_debt=pd.Series([200]),
            cash=pd.Series([100]),
            ebitda=pd.Series([100]),
        )
        # EV = 1000 + 200 - 100 = 1100, EV/EBITDA = 11.0
        assert result.iloc[0] == pytest.approx(11.0)

    def test_zero_ebitda(self):
        result = ValueFactors.ev_to_ebitda(
            market_cap=pd.Series([1000]),
            total_debt=pd.Series([200]),
            cash=pd.Series([100]),
            ebitda=pd.Series([0]),
        )
        assert pd.isna(result.iloc[0])

    def test_negative_ebitda(self):
        result = ValueFactors.ev_to_ebitda(
            market_cap=pd.Series([1000]),
            total_debt=pd.Series([200]),
            cash=pd.Series([100]),
            ebitda=pd.Series([-50]),
        )
        assert pd.isna(result.iloc[0])

    def test_negative_ev(self):
        """EV < 0 (현금 > 시총+부채) → NaN."""
        result = ValueFactors.ev_to_ebitda(
            market_cap=pd.Series([100]),
            total_debt=pd.Series([50]),
            cash=pd.Series([500]),
            ebitda=pd.Series([100]),
        )
        assert pd.isna(result.iloc[0])

    def test_high_cash(self):
        """현금이 매우 많아 EV가 음수인 경우."""
        result = ValueFactors.ev_to_ebitda(
            market_cap=pd.Series([500]),
            total_debt=pd.Series([100]),
            cash=pd.Series([700]),
            ebitda=pd.Series([50]),
        )
        assert pd.isna(result.iloc[0])


class TestFCFYield:
    def test_normal(self):
        fcf = pd.Series([50])
        mcap = pd.Series([1000])
        assert ValueFactors.fcf_yield(fcf, mcap).iloc[0] == pytest.approx(0.05)

    def test_zero_market_cap(self):
        fcf = pd.Series([50])
        mcap = pd.Series([0])
        assert pd.isna(ValueFactors.fcf_yield(fcf, mcap).iloc[0])

    def test_negative_fcf(self):
        """음수 FCF는 유효한 결과."""
        fcf = pd.Series([-30])
        mcap = pd.Series([1000])
        assert ValueFactors.fcf_yield(fcf, mcap).iloc[0] == pytest.approx(-0.03)

    def test_multiple_stocks(self):
        fcf = pd.Series([100, -50, 0])
        mcap = pd.Series([2000, 1000, 500])
        result = ValueFactors.fcf_yield(fcf, mcap)
        assert result.iloc[0] == pytest.approx(0.05)
        assert result.iloc[1] == pytest.approx(-0.05)
        assert result.iloc[2] == pytest.approx(0.0)
