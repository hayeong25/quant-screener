"""DART → yfinance 재무데이터 병합 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.data.fetcher_dart import merge_dart_fundamentals


def _make_fundamentals(tickers, cols=None):
    """테스트용 fundamentals DataFrame 생성."""
    if cols is None:
        cols = ["totalRevenue", "netIncomeToCommon", "returnOnEquity",
                "returnOnAssets", "grossMargins", "operatingMargins",
                "currentRatio", "sharesOutstanding"]
    data = {col: [np.nan] * len(tickers) for col in cols}
    return pd.DataFrame(data, index=tickers)


def _make_dart_df(tickers, metrics_list):
    """테스트용 DART DataFrame 생성."""
    records = []
    for tk, metrics in zip(tickers, metrics_list):
        m = metrics.copy()
        m["ticker"] = tk
        records.append(m)
    return pd.DataFrame(records).set_index("ticker")


class TestMergeDartFundamentals:
    def test_empty_dart_returns_original(self):
        fund = _make_fundamentals(["AAPL"])
        result = merge_dart_fundamentals(fund, pd.DataFrame())
        assert result is fund  # 동일 객체 반환

    def test_fills_missing_revenue(self):
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["005930.KS"], [{"revenue": 300e12}])
        result = merge_dart_fundamentals(fund, dart)
        assert result.loc["005930.KS", "totalRevenue"] == 300e12

    def test_does_not_overwrite_existing(self):
        fund = _make_fundamentals(["005930.KS"])
        fund.loc["005930.KS", "totalRevenue"] = 200e12
        dart = _make_dart_df(["005930.KS"], [{"revenue": 300e12}])
        result = merge_dart_fundamentals(fund, dart)
        assert result.loc["005930.KS", "totalRevenue"] == 200e12  # 기존값 유지

    def test_roe_calculation(self):
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["005930.KS"], [
            {"net_income": 10e12, "total_equity": 100e12}
        ])
        result = merge_dart_fundamentals(fund, dart)
        assert abs(result.loc["005930.KS", "returnOnEquity"] - 0.1) < 1e-6

    def test_roa_calculation(self):
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["005930.KS"], [
            {"net_income": 5e12, "total_assets": 200e12}
        ])
        result = merge_dart_fundamentals(fund, dart)
        assert abs(result.loc["005930.KS", "returnOnAssets"] - 0.025) < 1e-6

    def test_current_ratio(self):
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["005930.KS"], [
            {"current_assets": 150e12, "current_liabilities": 100e12}
        ])
        result = merge_dart_fundamentals(fund, dart)
        assert abs(result.loc["005930.KS", "currentRatio"] - 1.5) < 1e-6

    def test_zero_equity_no_roe(self):
        """자본총계 0인 경우 ROE 계산 안 함."""
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["005930.KS"], [
            {"net_income": 10e12, "total_equity": 0}
        ])
        result = merge_dart_fundamentals(fund, dart)
        assert pd.isna(result.loc["005930.KS", "returnOnEquity"])

    def test_missing_ticker_in_fundamentals(self):
        """fundamentals에 없는 종목은 무시."""
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["000660.KS"], [{"revenue": 50e12}])
        result = merge_dart_fundamentals(fund, dart)
        assert pd.isna(result.loc["005930.KS", "totalRevenue"])

    def test_gross_margin(self):
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["005930.KS"], [
            {"revenue": 100e12, "gross_profit": 40e12}
        ])
        result = merge_dart_fundamentals(fund, dart)
        assert abs(result.loc["005930.KS", "grossMargins"] - 0.4) < 1e-6

    def test_operating_margin(self):
        fund = _make_fundamentals(["005930.KS"])
        dart = _make_dart_df(["005930.KS"], [
            {"revenue": 100e12, "operating_income": 15e12}
        ])
        result = merge_dart_fundamentals(fund, dart)
        assert abs(result.loc["005930.KS", "operatingMargins"] - 0.15) < 1e-6

    def test_multiple_tickers(self):
        fund = _make_fundamentals(["005930.KS", "000660.KS"])
        dart = _make_dart_df(
            ["005930.KS", "000660.KS"],
            [{"revenue": 300e12}, {"revenue": 50e12}]
        )
        result = merge_dart_fundamentals(fund, dart)
        assert result.loc["005930.KS", "totalRevenue"] == 300e12
        assert result.loc["000660.KS", "totalRevenue"] == 50e12
