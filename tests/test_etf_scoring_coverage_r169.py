"""R169 etf_scoring.py compute_kr_etf_div_beta 커버리지 보강."""

from __future__ import annotations

from unittest.mock import patch, MagicMock, PropertyMock

import pandas as pd
import pytest


class TestComputeKrEtfDivBeta:
    """compute_kr_etf_div_beta 함수의 정상/예외 경로 커버리지."""

    def test_normal_dividend_and_beta(self):
        """정상 배당 + 베타 반환."""
        from src.scoring.etf_scoring import compute_kr_etf_div_beta

        mock_ticker = MagicMock()
        # 최근 1년 배당 데이터
        divs = pd.Series(
            [100.0, 200.0],
            index=pd.DatetimeIndex(["2026-01-15", "2026-02-15"]),
        )
        mock_ticker.dividends = divs
        mock_ticker.info = {"beta": 0.85}

        prices = pd.DataFrame(
            {"360750.KS": [10000.0, 10500.0, 11000.0]},
            index=pd.bdate_range("2026-01-01", periods=3),
        )

        with patch("yfinance.Ticker", return_value=mock_ticker):
            div_map, beta_map = compute_kr_etf_div_beta(
                ["360750.KS"], prices, latest_prices={"360750.KS": 11000.0}
            )

        assert "360750.KS" in div_map
        assert div_map["360750.KS"] == pytest.approx(300.0 / 11000.0, abs=0.001)
        assert beta_map["360750.KS"] == pytest.approx(0.85, abs=0.01)

    def test_no_dividends(self):
        """배당 없는 ETF → div_yield_map에 미포함."""
        from src.scoring.etf_scoring import compute_kr_etf_div_beta

        mock_ticker = MagicMock()
        mock_ticker.dividends = pd.Series(dtype=float)
        mock_ticker.info = {"beta": 1.0}

        prices = pd.DataFrame(
            {"TEST.KS": [5000.0]},
            index=pd.bdate_range("2026-01-01", periods=1),
        )

        with patch("yfinance.Ticker", return_value=mock_ticker):
            div_map, beta_map = compute_kr_etf_div_beta(
                ["TEST.KS"], prices, latest_prices=None
            )

        assert "TEST.KS" not in div_map
        assert "TEST.KS" in beta_map

    def test_exception_returns_empty(self):
        """yfinance 예외 시 빈 결과."""
        from src.scoring.etf_scoring import compute_kr_etf_div_beta

        with patch("yfinance.Ticker", side_effect=Exception("network error")):
            div_map, beta_map = compute_kr_etf_div_beta(
                ["FAIL.KS"], pd.DataFrame(), latest_prices=None
            )

        assert div_map == {}
        assert beta_map == {}

    def test_beta_none_excluded(self):
        """beta가 None이면 beta_map에 미포함."""
        from src.scoring.etf_scoring import compute_kr_etf_div_beta

        mock_ticker = MagicMock()
        mock_ticker.dividends = pd.Series(dtype=float)
        mock_ticker.info = {"beta": None}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            div_map, beta_map = compute_kr_etf_div_beta(
                ["TEST.KS"], pd.DataFrame(), latest_prices=None
            )

        assert "TEST.KS" not in beta_map

    def test_tz_aware_dividends(self):
        """tz-aware 배당 인덱스 처리."""
        from src.scoring.etf_scoring import compute_kr_etf_div_beta

        mock_ticker = MagicMock()
        divs = pd.Series(
            [500.0],
            index=pd.DatetimeIndex(["2026-02-01"], tz="US/Eastern"),
        )
        mock_ticker.dividends = divs
        mock_ticker.info = {}

        prices = pd.DataFrame(
            {"TZ.KS": [20000.0]},
            index=pd.bdate_range("2026-01-01", periods=1),
        )

        with patch("yfinance.Ticker", return_value=mock_ticker):
            div_map, beta_map = compute_kr_etf_div_beta(
                ["TZ.KS"], prices, latest_prices={"TZ.KS": 20000.0}
            )

        assert "TZ.KS" in div_map
        assert div_map["TZ.KS"] == pytest.approx(500.0 / 20000.0, abs=0.001)

    def test_price_from_prices_df_fallback(self):
        """latest_prices에 없으면 prices DataFrame에서 가격 사용."""
        from src.scoring.etf_scoring import compute_kr_etf_div_beta

        mock_ticker = MagicMock()
        divs = pd.Series(
            [300.0],
            index=pd.DatetimeIndex(["2026-02-15"]),
        )
        mock_ticker.dividends = divs
        mock_ticker.info = {}

        prices = pd.DataFrame(
            {"FB.KS": [15000.0, 15500.0]},
            index=pd.bdate_range("2026-01-01", periods=2),
        )

        with patch("yfinance.Ticker", return_value=mock_ticker):
            div_map, beta_map = compute_kr_etf_div_beta(
                ["FB.KS"], prices, latest_prices=None
            )

        assert "FB.KS" in div_map
        # 가격 = prices의 마지막 값 = 15500
        assert div_map["FB.KS"] == pytest.approx(300.0 / 15500.0, abs=0.001)

    def test_zero_price_excluded(self):
        """가격이 0이면 div_yield 계산 건너뜀."""
        from src.scoring.etf_scoring import compute_kr_etf_div_beta

        mock_ticker = MagicMock()
        divs = pd.Series(
            [100.0],
            index=pd.DatetimeIndex(["2026-02-15"]),
        )
        mock_ticker.dividends = divs
        mock_ticker.info = {}

        # ticker not in prices.columns → price_now = 0
        with patch("yfinance.Ticker", return_value=mock_ticker):
            div_map, beta_map = compute_kr_etf_div_beta(
                ["ZERO.KS"], pd.DataFrame(), latest_prices=None
            )

        assert "ZERO.KS" not in div_map
