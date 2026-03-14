"""매크로 시그널 수집 (fetch_macro_signals) 분기별 mock 테스트."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from src.data.fetcher_alt import fetch_macro_signals


def _make_close_df(values, periods=60):
    """Close 컬럼 DataFrame 생성."""
    dates = pd.bdate_range("2025-01-01", periods=periods)
    if isinstance(values, (int, float)):
        data = pd.Series(float(values), index=dates)
    else:
        data = pd.Series(values, index=dates[:len(values)])
    return pd.DataFrame({"Close": data})


class TestYieldCurveSignal:
    """수익률 곡선 분기 테스트."""

    def test_positive_spread(self):
        """TNX > IRX + 0.5 → positive."""
        def mock_download(ticker, **kwargs):
            if "TNX" in ticker:
                return _make_close_df(4.5)
            return _make_close_df(3.5)

        with patch("yfinance.download", side_effect=mock_download):
            result = fetch_macro_signals()
            assert result["yield_curve_signal"] == "positive"
            assert result["yield_curve_spread"] == 1.0

    def test_inverted_spread(self):
        """TNX < IRX - 0.2 → inverted."""
        def mock_download(ticker, **kwargs):
            if "TNX" in ticker:
                return _make_close_df(3.0)
            return _make_close_df(4.0)

        with patch("yfinance.download", side_effect=mock_download):
            result = fetch_macro_signals()
            assert result["yield_curve_signal"] == "inverted"
            assert result["yield_curve_spread"] < 0

    def test_flat_spread(self):
        """-0.2 ≤ spread ≤ 0.5 → flat."""
        def mock_download(ticker, **kwargs):
            if "TNX" in ticker:
                return _make_close_df(4.0)
            return _make_close_df(3.9)

        with patch("yfinance.download", side_effect=mock_download):
            result = fetch_macro_signals()
            assert result["yield_curve_signal"] == "flat"

    def test_empty_data_unknown(self):
        """빈 데이터 → unknown 유지."""
        with patch("yfinance.download", return_value=pd.DataFrame()):
            result = fetch_macro_signals()
            assert result["yield_curve_signal"] == "unknown"


class TestVIXSignal:
    """VIX 추세 분기 테스트."""

    def test_vix_rising(self):
        """VIX > MA20 * 1.1 → rising."""
        dates = pd.bdate_range("2025-01-01", periods=60)
        vix_vals = pd.Series(20.0, index=dates)
        vix_vals.iloc[-1] = 25.0  # 25 > 20*1.1=22

        def mock_download(ticker, **kwargs):
            if "VIX" in ticker:
                return pd.DataFrame({"Close": vix_vals})
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_download):
            result = fetch_macro_signals()
            assert result["vix_trend"] == "rising"

    def test_vix_falling(self):
        """VIX < MA20 * 0.9 → falling."""
        dates = pd.bdate_range("2025-01-01", periods=60)
        vix_vals = pd.Series(20.0, index=dates)
        vix_vals.iloc[-1] = 15.0  # 15 < 20*0.9=18

        def mock_download(ticker, **kwargs):
            if "VIX" in ticker:
                return pd.DataFrame({"Close": vix_vals})
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_download):
            result = fetch_macro_signals()
            assert result["vix_trend"] == "falling"

    def test_vix_stable(self):
        """VIX ≈ MA20 → stable."""
        dates = pd.bdate_range("2025-01-01", periods=60)
        vix_vals = pd.Series(20.0, index=dates)

        def mock_download(ticker, **kwargs):
            if "VIX" in ticker:
                return pd.DataFrame({"Close": vix_vals})
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_download):
            result = fetch_macro_signals()
            assert result["vix_trend"] == "stable"


class TestMacroBreadthScore:
    """매크로 건전성 점수 테스트."""

    def test_all_signals_fail(self):
        """수익률곡선/VIX 수집 실패 → unknown 유지."""
        with patch("yfinance.download", side_effect=Exception("network error")):
            result = fetch_macro_signals()
            assert result["yield_curve_signal"] == "unknown"
            assert result["vix_trend"] == "unknown"
            # breadth_score는 다른 기본 시그널 소스에서 계산될 수 있음
            assert isinstance(result["market_breadth_score"], float)

    def test_return_keys_complete(self):
        """반환 dict 필수 키 포함."""
        with patch("yfinance.download", return_value=pd.DataFrame()):
            result = fetch_macro_signals()
            expected_keys = {
                "yield_curve_spread", "yield_curve_signal",
                "vix_level", "vix_trend", "vix_ma20",
                "market_breadth_score",
            }
            assert expected_keys.issubset(set(result.keys()))

    def test_bullish_macro_positive_score(self):
        """강세 매크로 → positive breadth score."""
        dates = pd.bdate_range("2025-01-01", periods=60)
        vix_vals = pd.Series(15.0, index=dates)  # 낮은 VIX

        def mock_download(ticker, **kwargs):
            if "TNX" in ticker:
                return _make_close_df(4.5)  # 높은 10Y
            if "IRX" in ticker:
                return _make_close_df(3.5)  # 낮은 3M → positive spread
            if "VIX" in ticker:
                return pd.DataFrame({"Close": vix_vals})
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_download):
            result = fetch_macro_signals()
            assert result["market_breadth_score"] > 0
