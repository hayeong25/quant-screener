"""run_screener.py 순수 함수 테스트."""

import numpy as np
import pandas as pd
import pytest
import yaml
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from scripts.run_screener import _safe_float, apply_universe_filter, _extract_financial_statements, _fetch_wiki_table, calculate_factors


class TestSafeFloat:
    """_safe_float 변환 테스트."""

    def test_normal_int(self):
        assert _safe_float(123) == 123.0

    def test_normal_float(self):
        assert _safe_float(3.14) == pytest.approx(3.14)

    def test_none_returns_none(self):
        assert _safe_float(None) is None

    def test_nan_returns_none(self):
        assert _safe_float(float("nan")) is None

    def test_np_nan_returns_none(self):
        assert _safe_float(np.nan) is None

    def test_string_number(self):
        assert _safe_float("42.5") == pytest.approx(42.5)

    def test_non_numeric_string(self):
        assert _safe_float("abc") is None

    def test_empty_string(self):
        assert _safe_float("") is None

    def test_zero(self):
        assert _safe_float(0) == 0.0

    def test_negative(self):
        assert _safe_float(-999.99) == pytest.approx(-999.99)

    def test_inf_returns_none(self):
        """inf는 금융 데이터에 유해하므로 None 반환."""
        assert _safe_float(float("inf")) is None
        assert _safe_float(float("-inf")) is None


class TestApplyUniverseFilter:
    """유니버스 필터링 테스트."""

    @pytest.fixture
    def mock_config(self, tmp_path):
        cfg = {
            "filters": {
                "min_market_cap": 1_000_000_000,  # $1B
                "min_price": 5.0,
                "min_listing_days": 60,
                "min_avg_daily_volume": 1_000_000,
            },
            "exclude_types": ["ETF"],
            "exclude_sectors": ["Utilities"],
        }
        path = tmp_path / "universe.yaml"
        with open(path, "w") as f:
            yaml.dump(cfg, f)
        return str(path)

    @pytest.fixture(autouse=False)
    def sample_data(self):
        np.random.seed(42)
        tickers = ["AAPL", "TINY", "PENNY", "SPY_ETF", "UTIL", "NEW"]
        factor_df = pd.DataFrame(
            {"pe_ratio": [15, 25, 10, 12, 20, 30],
             "sector": ["Tech", "Tech", "Finance", "Tech", "Utilities", "Health"]},
            index=tickers,
        )
        fundamentals = pd.DataFrame(
            {"marketCap": [2.8e12, 500e6, 5e9, 50e9, 10e9, 2e9],
             "quoteType": ["EQUITY", "EQUITY", "EQUITY", "ETF", "EQUITY", "EQUITY"],
             "averageVolume": [1e7, 1e5, 1e6, 5e6, 2e6, 500]},
            index=tickers,
        )
        dates = pd.date_range("2024-01-01", periods=100)
        close_prices = pd.DataFrame(
            {t: np.random.uniform(10, 200, 100) for t in tickers},
            index=dates,
        )
        # PENNY: 가격 $3 → min_price 필터 걸림
        close_prices["PENNY"] = 3.0
        # NEW: 30일만 데이터 → min_listing 필터
        close_prices.loc[dates[:70], "NEW"] = np.nan
        return factor_df, fundamentals, close_prices

    def test_market_cap_filter(self, mock_config, sample_data):
        """$1B 미만 시총은 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "TINY" not in result.index  # 500M < 1B

    def test_penny_stock_filter(self, mock_config, sample_data):
        """$5 미만 종목 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "PENNY" not in result.index

    def test_etf_excluded(self, mock_config, sample_data):
        """ETF 유형 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "SPY_ETF" not in result.index

    def test_sector_excluded(self, mock_config, sample_data):
        """Utilities 섹터 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "UTIL" not in result.index

    def test_good_stock_passes(self, mock_config, sample_data):
        """조건 충족 종목은 통과."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "AAPL" in result.index

    def test_empty_config_no_filter(self, tmp_path, sample_data):
        """빈 설정 → 필터 없음."""
        path = tmp_path / "empty.yaml"
        path.write_text("{}", encoding="utf-8")
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, str(path))
        assert len(result) == len(factor_df)

    def test_kr_market_fx_scaling(self, tmp_path, sample_data):
        """KR 시장은 FX 환율 1400 적용."""
        cfg = {"filters": {"min_market_cap": 1_000_000_000}}  # $1B → ₩1.4T
        path = tmp_path / "kr.yaml"
        with open(path, "w") as f:
            yaml.dump(cfg, f)
        factor_df, fundamentals, close_prices = sample_data
        # KR 모드에서 min_mcap = $1B × 1400 = 1.4T → AAPL(2.8T)만 통과
        result = apply_universe_filter(factor_df, fundamentals, close_prices, str(path), market="KR")
        assert "AAPL" in result.index
        assert "TINY" not in result.index  # 500M < 1.4T


class TestExtractFinancialStatements:
    """_extract_financial_statements 모킹 테스트."""

    def _make_ticker(self, income_data=None, balance_data=None):
        """가짜 yfinance Ticker 객체 생성."""
        tk = SimpleNamespace()
        if income_data is not None:
            cols = [pd.Timestamp(f"{2024 - i}-12-31") for i in range(len(list(income_data.values())[0]))]
            tk.income_stmt = pd.DataFrame(income_data, index=cols).T
        else:
            tk.income_stmt = pd.DataFrame()
        if balance_data is not None:
            cols = [pd.Timestamp(f"{2024 - i}-12-31") for i in range(len(list(balance_data.values())[0]))]
            tk.balance_sheet = pd.DataFrame(balance_data, index=cols).T
        else:
            tk.balance_sheet = pd.DataFrame()
        return tk

    def test_full_extraction(self):
        """모든 항목이 있는 정상 케이스."""
        tk = self._make_ticker(
            income_data={
                "EBIT": [500, 400, 300, 200],
                "Tax Provision": [100, 80, 60, 40],
                "Total Revenue": [5000, 4000, 3000, 2000],
            },
            balance_data={
                "Invested Capital": [10000, 9000, 8000, 7000],
                "Stockholders Equity": [6000, 5000, 4000, 3000],
                "Total Debt": [4000, 4000, 4000, 4000],
            },
        )
        row = {}
        result = _extract_financial_statements(tk, row)
        assert result["fs_ebit"] == 500.0
        assert result["fs_tax_provision"] == 100.0
        assert result["fs_revenue_latest"] == 5000.0
        assert result["fs_revenue_3y_ago"] == 2000.0
        assert result["fs_invested_capital"] == 10000.0
        assert result["fs_cagr_years"] == pytest.approx(3.0, abs=0.1)

    def test_empty_income_stmt(self):
        """빈 income_stmt → 모든 필드 None."""
        tk = self._make_ticker()
        row = {}
        result = _extract_financial_statements(tk, row)
        assert result["fs_ebit"] is None
        assert result["fs_revenue_latest"] is None

    def test_operating_income_fallback(self):
        """EBIT 없으면 Operating Income 사용."""
        tk = self._make_ticker(
            income_data={"Operating Income": [300, 200]},
        )
        row = {}
        result = _extract_financial_statements(tk, row)
        assert result["fs_ebit"] == 300.0

    def test_invested_capital_fallback(self):
        """Invested Capital 없으면 equity + debt."""
        tk = self._make_ticker(
            balance_data={
                "Stockholders Equity": [6000, 5000],
                "Total Debt": [3000, 2000],
            },
        )
        row = {}
        result = _extract_financial_statements(tk, row)
        assert result["fs_invested_capital"] == 9000.0  # 6000 + 3000

    def test_single_year_revenue_no_cagr(self):
        """매출 1년만 → cagr_years None."""
        tk = self._make_ticker(income_data={"Total Revenue": [5000]})
        row = {}
        result = _extract_financial_statements(tk, row)
        assert result["fs_revenue_latest"] == 5000.0
        assert result["fs_revenue_3y_ago"] is None
        assert result["fs_cagr_years"] is None

    def test_nan_values_converted_to_none(self):
        """NaN 값은 None으로 변환."""
        tk = self._make_ticker(
            income_data={"EBIT": [float("nan"), 400]},
        )
        row = {}
        result = _extract_financial_statements(tk, row)
        assert result["fs_ebit"] is None


# ── _fetch_wiki_table: multi-table search ───────────────────────────────

class TestFetchWikiTable:
    """Wikipedia 테이블 스크래핑 — 여러 테이블에서 올바른 테이블을 찾는지 테스트."""

    def _make_html(self, tables_html: list[str]) -> str:
        body = "\n".join(tables_html)
        return f"<html><body>{body}</body></html>"

    @patch("urllib.request.urlopen")
    def test_finds_correct_table_not_first(self, mock_urlopen):
        """첫 번째 테이블이 차트 범례이고 세 번째가 티커 목록인 경우."""
        t0 = "<table><tr><td>1000</td><td>2000</td></tr></table>"
        t1 = "<table><tr><th>Year</th><th>Return</th></tr><tr><td>2024</td><td>10%</td></tr></table>"
        t2 = """<table>
        <tr><th>Ticker</th><th>Company</th></tr>
        <tr><td>AAPL</td><td>Apple Inc.</td></tr>
        <tr><td>MSFT</td><td>Microsoft</td></tr>
        <tr><td>GOOG</td><td>Alphabet</td></tr>
        </table>"""
        html = self._make_html([t0, t1, t2])
        mock_resp = MagicMock()
        mock_resp.read.return_value = html.encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        result = _fetch_wiki_table("http://example.com", "ticker", "company")
        assert len(result) == 3
        assert "AAPL" in result["symbol"].values

    @patch("urllib.request.urlopen")
    def test_first_table_works(self, mock_urlopen):
        """첫 번째 테이블에 Symbol/Security 컬럼이 있으면 그대로 사용."""
        html = self._make_html([
            """<table>
            <tr><th>Symbol</th><th>Security</th></tr>
            <tr><td>TSLA</td><td>Tesla</td></tr>
            </table>"""
        ])
        mock_resp = MagicMock()
        mock_resp.read.return_value = html.encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        result = _fetch_wiki_table("http://example.com", "symbol", "security")
        assert len(result) == 1
        assert result.iloc[0]["symbol"] == "TSLA"

    @patch("urllib.request.urlopen")
    def test_picks_largest_matching_table(self, mock_urlopen):
        """여러 테이블이 매칭되면 가장 큰 테이블을 선택."""
        small = """<table>
        <tr><th>Ticker</th><th>Company</th></tr>
        <tr><td>AAA</td><td>Small Co</td></tr>
        </table>"""
        large = """<table>
        <tr><th>Ticker</th><th>Company</th></tr>
        <tr><td>AAPL</td><td>Apple</td></tr>
        <tr><td>MSFT</td><td>Microsoft</td></tr>
        <tr><td>GOOG</td><td>Alphabet</td></tr>
        <tr><td>AMZN</td><td>Amazon</td></tr>
        </table>"""
        html = self._make_html([small, large])
        mock_resp = MagicMock()
        mock_resp.read.return_value = html.encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        result = _fetch_wiki_table("http://example.com", "ticker", "company")
        assert len(result) == 4

    @patch("urllib.request.urlopen")
    def test_invalid_symbols_filtered(self, mock_urlopen):
        """숫자나 소문자 티커는 필터링된다."""
        html = self._make_html([
            """<table>
            <tr><th>Ticker</th><th>Company</th></tr>
            <tr><td>AAPL</td><td>Apple</td></tr>
            <tr><td>1000</td><td>Chart data</td></tr>
            <tr><td>abc</td><td>lowercase</td></tr>
            </table>"""
        ])
        mock_resp = MagicMock()
        mock_resp.read.return_value = html.encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        result = _fetch_wiki_table("http://example.com", "ticker", "company")
        assert len(result) == 1
        assert result.iloc[0]["symbol"] == "AAPL"


class TestMA20DistanceFactor:
    """calculate_factors에서 ma20_distance_pct 팩터 계산 테스트."""

    def test_ma20_distance_pct_computed(self):
        """253일 이상 가격 데이터가 있으면 ma20_distance_pct가 계산된다."""
        np.random.seed(42)
        n_days = 300
        dates = pd.bdate_range("2025-01-01", periods=n_days)
        # 상승 추세: 100에서 시작, 매일 0.1% 상승 + 노이즈
        prices = 100 * (1 + 0.001 * np.arange(n_days) + np.random.randn(n_days) * 0.005)
        close = pd.DataFrame({"AAPL": prices}, index=dates)
        spy = pd.Series(prices * 0.5, index=dates)
        volume = pd.DataFrame({"AAPL": np.random.randint(1_000_000, 10_000_000, n_days)}, index=dates)

        fundamentals = pd.DataFrame({
            "trailingPE": [25.0],
            "priceToBook": [5.0],
            "enterpriseToEbitda": [15.0],
            "freeCashflow": [1e9],
            "marketCap": [1e12],
            "totalDebt": [1e10],
            "totalCash": [5e9],
            "ebitda": [5e10],
            "trailingEps": [6.0],
            "returnOnEquity": [0.25],
            "returnOnAssets": [0.10],
            "grossMargins": [0.40],
            "debtToEquity": [50.0],
            "operatingCashflow": [1e10],
            "revenueGrowth": [0.15],
            "earningsGrowth": [0.20],
            "totalRevenue": [3e11],
            "grossProfits": [1.2e11],
            "netIncomeToCommon": [5e10],
            "sharesOutstanding": [1.6e10],
            "currentRatio": [1.5],
            "sector": ["Technology"],
            "beta": [1.1],
            "averageVolume": [5e7],
            "quoteType": ["EQUITY"],
            "priceToSalesTrailing12Months": [8.0],
            "operatingMargins": [0.30],
            "interestExpense": [-1e9],
            "pegRatio": [1.5],
            "trailingPegRatio": [1.4],
            "targetMeanPrice": [200.0],
            "recommendationMean": [2.0],
            "currentPrice": [float(prices[-1])],
        }, index=["AAPL"])

        result = calculate_factors(fundamentals, close, spy, volume)
        assert "ma20_distance_pct" in result.columns
        val = result.loc["AAPL", "ma20_distance_pct"]
        assert pd.notna(val), "ma20_distance_pct should not be NaN"
        # MA20 대비 거리이므로 합리적 범위 (-30% ~ +30%)
        assert -30 < val < 30, f"ma20_distance_pct={val} out of range"
