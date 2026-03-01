"""fetcher_dart.py 테스트 — _extract_metrics 연간화 및 merge_dart_fundamentals."""

import os
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from src.data.fetcher_dart import DartFetcher, merge_dart_fundamentals


@pytest.fixture
def fetcher():
    """DartFetcher 인스턴스 (API 키 mock)."""
    with patch.dict(os.environ, {"DART_API_KEY": "test_key"}):
        f = DartFetcher()
    return f


def _make_items(revenue="1,200,000", op_income="300,000", net_income="150,000",
                assets="10,000,000", equity="4,000,000", liabilities="6,000,000",
                revenue_prev="1,000,000", assets_prev="9,000,000"):
    """DART API 응답 형태의 항목 리스트를 생성한다."""
    items = [
        {"account_nm": "매출액", "thstrm_amount": revenue, "frmtrm_amount": revenue_prev},
        {"account_nm": "영업이익", "thstrm_amount": op_income, "frmtrm_amount": "250,000"},
        {"account_nm": "당기순이익", "thstrm_amount": net_income, "frmtrm_amount": "120,000"},
        {"account_nm": "자산총계", "thstrm_amount": assets, "frmtrm_amount": assets_prev},
        {"account_nm": "자본총계", "thstrm_amount": equity, "frmtrm_amount": "3,500,000"},
        {"account_nm": "부채총계", "thstrm_amount": liabilities, "frmtrm_amount": "5,500,000"},
    ]
    return items


def _make_fundamentals(tickers, nan_cols=None, filled_cols=None):
    """yfinance fundamentals DataFrame을 생성한다.

    nan_cols: NaN으로 설정할 컬럼 리스트
    filled_cols: {컬럼: 값} dict로 채울 컬럼
    """
    cols = [
        "totalRevenue", "netIncomeToCommon", "returnOnEquity", "returnOnAssets",
        "grossMargins", "operatingMargins", "debtToEquity", "currentRatio",
        "fs_ebit", "fs_invested_capital", "fs_revenue_latest",
        "fs_revenue_3y_ago", "fs_cagr_years", "fs_asset_turnover",
        "fs_asset_turnover_prev", "sharesOutstanding", "fs_shares_prev",
    ]
    df = pd.DataFrame(np.nan, index=tickers, columns=cols)
    df.index.name = "ticker"
    if filled_cols:
        for col, val in filled_cols.items():
            if col in df.columns:
                df[col] = val
    return df


# ═══════════════════════════════════════════════════════════════════════
# _extract_metrics: 연간화 로직
# ═══════════════════════════════════════════════════════════════════════

class TestExtractMetricsAnnualization:
    """reprt_code별 연간화 계수 테스트."""

    def test_annual_report_no_annualization(self, fetcher):
        """11011(사업보고서) → 연간화 없음 (factor=1.0)."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11011")
        assert result["revenue"] == 1_200_000.0
        assert result["operating_income"] == 300_000.0
        assert result["net_income"] == 150_000.0

    def test_q3_report_annualizes_income(self, fetcher):
        """11014(3분기) → 손익항목 12/9 연간화."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11014")
        factor = 12.0 / 9.0
        assert abs(result["revenue"] - 1_200_000.0 * factor) < 1.0
        assert abs(result["operating_income"] - 300_000.0 * factor) < 1.0
        assert abs(result["net_income"] - 150_000.0 * factor) < 1.0

    def test_h1_report_annualizes_income(self, fetcher):
        """11012(반기) → 손익항목 12/6 연간화."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11012")
        factor = 12.0 / 6.0
        assert abs(result["revenue"] - 1_200_000.0 * factor) < 1.0
        assert abs(result["operating_income"] - 300_000.0 * factor) < 1.0
        assert abs(result["net_income"] - 150_000.0 * factor) < 1.0

    def test_balance_sheet_never_annualized_q3(self, fetcher):
        """대차대조표 항목은 3분기 보고서에서도 연간화하지 않는다."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11014")
        # 대차대조표: 원래 값 그대로
        assert result["total_assets"] == 10_000_000.0
        assert result["total_equity"] == 4_000_000.0
        assert result["total_liabilities"] == 6_000_000.0

    def test_balance_sheet_never_annualized_h1(self, fetcher):
        """대차대조표 항목은 반기 보고서에서도 연간화하지 않는다."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11012")
        assert result["total_assets"] == 10_000_000.0
        assert result["total_equity"] == 4_000_000.0
        assert result["total_liabilities"] == 6_000_000.0

    def test_mixed_income_and_balance_q3(self, fetcher):
        """동일 보고서에서 손익(연간화) + 대차대조표(원본) 혼합 추출."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11014")
        factor = 12.0 / 9.0
        # 손익: 연간화 적용
        assert abs(result["revenue"] - 1_200_000.0 * factor) < 1.0
        # 대차대조표: 원본
        assert result["total_assets"] == 10_000_000.0

    def test_prev_values_also_annualized_for_income(self, fetcher):
        """전기(frmtrm) 손익항목도 연간화가 적용된다."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11014")
        factor = 12.0 / 9.0
        assert abs(result["revenue_prev"] - 1_000_000.0 * factor) < 1.0
        assert abs(result["operating_income_prev"] - 250_000.0 * factor) < 1.0

    def test_prev_balance_sheet_not_annualized(self, fetcher):
        """전기 대차대조표 항목은 연간화하지 않는다."""
        items = _make_items()
        result = fetcher._extract_metrics(items, reprt_code="11014")
        assert result["total_assets_prev"] == 9_000_000.0
        assert result["total_equity_prev"] == 3_500_000.0


# ═══════════════════════════════════════════════════════════════════════
# merge_dart_fundamentals
# ═══════════════════════════════════════════════════════════════════════

class TestMergeDartFundamentals:
    """DART 데이터와 yfinance fundamentals 병합 테스트."""

    def test_dart_fills_nan_fields(self):
        """DART 데이터가 yfinance의 NaN 필드를 채운다."""
        tickers = ["005930.KS"]
        fund = _make_fundamentals(tickers)
        dart_df = pd.DataFrame({
            "revenue": [5_000_000.0],
            "net_income": [1_000_000.0],
            "total_equity": [8_000_000.0],
            "total_assets": [20_000_000.0],
            "operating_income": [2_000_000.0],
            "gross_profit": [3_000_000.0],
            "total_liabilities": [12_000_000.0],
            "current_assets": [6_000_000.0],
            "current_liabilities": [4_000_000.0],
        }, index=pd.Index(["005930.KS"], name="ticker"))

        result = merge_dart_fundamentals(fund, dart_df)

        assert result.loc["005930.KS", "totalRevenue"] == 5_000_000.0
        assert result.loc["005930.KS", "netIncomeToCommon"] == 1_000_000.0
        # ROE = net_income / equity = 1M / 8M = 0.125
        assert abs(result.loc["005930.KS", "returnOnEquity"] - 0.125) < 1e-6
        # ROA = net_income / assets = 1M / 20M = 0.05
        assert abs(result.loc["005930.KS", "returnOnAssets"] - 0.05) < 1e-6
        # grossMargins = gross_profit / revenue = 3M / 5M = 0.6
        assert abs(result.loc["005930.KS", "grossMargins"] - 0.6) < 1e-6
        # operatingMargins = op_income / revenue = 2M / 5M = 0.4
        assert abs(result.loc["005930.KS", "operatingMargins"] - 0.4) < 1e-6
        # debtToEquity: DART에서는 금융부채 분리 불가 → NaN 유지 (yfinance 값만 사용)
        assert pd.isna(result.loc["005930.KS", "debtToEquity"])
        # currentRatio = ca / cl = 6M / 4M = 1.5
        assert abs(result.loc["005930.KS", "currentRatio"] - 1.5) < 1e-6

    def test_dart_does_not_overwrite_existing_values(self):
        """DART는 기존 유효한 yfinance 값을 덮어쓰지 않는다 (NaN만 채움)."""
        tickers = ["005930.KS"]
        fund = _make_fundamentals(tickers, filled_cols={
            "totalRevenue": 9_999_999.0,
            "netIncomeToCommon": 2_222_222.0,
            "returnOnEquity": 0.999,
            "returnOnAssets": 0.888,
            "grossMargins": 0.777,
            "operatingMargins": 0.666,
            "debtToEquity": 50.0,
            "currentRatio": 3.0,
        })
        dart_df = pd.DataFrame({
            "revenue": [5_000_000.0],
            "net_income": [1_000_000.0],
            "total_equity": [8_000_000.0],
            "total_assets": [20_000_000.0],
            "operating_income": [2_000_000.0],
            "gross_profit": [3_000_000.0],
            "total_liabilities": [12_000_000.0],
            "current_assets": [6_000_000.0],
            "current_liabilities": [4_000_000.0],
        }, index=pd.Index(["005930.KS"], name="ticker"))

        result = merge_dart_fundamentals(fund, dart_df)

        # 기존 값이 유지되어야 한다
        assert result.loc["005930.KS", "totalRevenue"] == 9_999_999.0
        assert result.loc["005930.KS", "netIncomeToCommon"] == 2_222_222.0
        assert result.loc["005930.KS", "returnOnEquity"] == 0.999
        assert result.loc["005930.KS", "returnOnAssets"] == 0.888
        assert result.loc["005930.KS", "grossMargins"] == 0.777
        assert result.loc["005930.KS", "operatingMargins"] == 0.666
        assert result.loc["005930.KS", "debtToEquity"] == 50.0
        assert result.loc["005930.KS", "currentRatio"] == 3.0

    def test_empty_dart_df_returns_unchanged(self):
        """빈 dart_df이면 fundamentals를 그대로 반환한다."""
        tickers = ["005930.KS"]
        fund = _make_fundamentals(tickers, filled_cols={"totalRevenue": 123.0})
        empty_dart = pd.DataFrame()

        result = merge_dart_fundamentals(fund, empty_dart)
        assert result.loc["005930.KS", "totalRevenue"] == 123.0
        assert result is fund  # 동일 객체 반환

    def test_zero_equity_no_crash(self):
        """equity=0이면 ROE/debtToEquity 계산을 건너뛰고 크래시하지 않는다."""
        tickers = ["005930.KS"]
        fund = _make_fundamentals(tickers)
        dart_df = pd.DataFrame({
            "revenue": [5_000_000.0],
            "net_income": [1_000_000.0],
            "total_equity": [0.0],  # 자본총계 0
            "total_assets": [10_000_000.0],
            "total_liabilities": [10_000_000.0],
            "operating_income": [500_000.0],
        }, index=pd.Index(["005930.KS"], name="ticker"))

        result = merge_dart_fundamentals(fund, dart_df)
        # equity=0이므로 ROE, debtToEquity는 NaN 유지
        assert pd.isna(result.loc["005930.KS", "returnOnEquity"])
        assert pd.isna(result.loc["005930.KS", "debtToEquity"])
        # ROA는 계산 가능 (assets > 0)
        assert abs(result.loc["005930.KS", "returnOnAssets"] - 0.1) < 1e-6

    def test_ticker_not_in_fundamentals_skipped(self):
        """dart_df에 있지만 fundamentals에 없는 티커는 무시한다."""
        tickers = ["005930.KS"]
        fund = _make_fundamentals(tickers)
        dart_df = pd.DataFrame({
            "revenue": [1_000_000.0, 2_000_000.0],
            "net_income": [100_000.0, 200_000.0],
        }, index=pd.Index(["005930.KS", "000660.KS"], name="ticker"))

        # 000660.KS가 fundamentals에 없어도 크래시하지 않아야 한다
        result = merge_dart_fundamentals(fund, dart_df)
        assert "000660.KS" not in result.index
        assert result.loc["005930.KS", "totalRevenue"] == 1_000_000.0

    def test_revenue_prev_fills_fs_revenue_3y_ago(self):
        """DART revenue_prev가 fs_revenue_3y_ago NaN을 채우고 fs_cagr_years=1.0 설정."""
        tickers = ["005930.KS"]
        fund = _make_fundamentals(tickers)
        dart_df = pd.DataFrame({
            "revenue": [5_000_000.0],
            "revenue_prev": [4_000_000.0],
            "net_income": [np.nan],
        }, index=pd.Index(["005930.KS"], name="ticker"))

        result = merge_dart_fundamentals(fund, dart_df)
        assert result.loc["005930.KS", "fs_revenue_3y_ago"] == 4_000_000.0
        assert result.loc["005930.KS", "fs_cagr_years"] == 1.0

    def test_fs_ebit_and_invested_capital(self):
        """DART operating_income → fs_ebit, equity → fs_invested_capital (금융부채 분리 불가)."""
        tickers = ["005930.KS"]
        fund = _make_fundamentals(tickers)
        dart_df = pd.DataFrame({
            "operating_income": [2_000_000.0],
            "total_equity": [8_000_000.0],
            "total_liabilities": [12_000_000.0],
            "revenue": [np.nan],
            "net_income": [np.nan],
        }, index=pd.Index(["005930.KS"], name="ticker"))

        result = merge_dart_fundamentals(fund, dart_df)
        assert result.loc["005930.KS", "fs_ebit"] == 2_000_000.0
        # DART에서는 금융부채 분리 불가 → equity만 사용 (total_assets 왜곡 방지)
        assert result.loc["005930.KS", "fs_invested_capital"] == 8_000_000.0
