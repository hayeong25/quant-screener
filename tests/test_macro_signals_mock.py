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


def _make_batch_mock(data_map: dict, periods: int = 60):
    """배치 yf.download mock — 리스트/문자열 입력 모두 지원.

    data_map: {"^TNX": 4.5, "^VIX": pd.Series(...)} 등
    값이 숫자이면 상수 시계열로 변환.
    """
    def mock_dl(tickers, **kw):
        if isinstance(tickers, list):
            dates = pd.bdate_range("2025-01-01", periods=periods)
            close_frames = {}
            for tk in tickers:
                if tk in data_map:
                    v = data_map[tk]
                    if isinstance(v, pd.Series):
                        close_frames[tk] = v
                    elif isinstance(v, (int, float)):
                        close_frames[tk] = pd.Series(float(v), index=dates)
                    elif isinstance(v, list):
                        padded = [float("nan")] * (periods - len(v)) + list(v)
                        close_frames[tk] = pd.Series(padded, index=dates)
                    else:
                        close_frames[tk] = pd.Series(float("nan"), index=dates)
                else:
                    close_frames[tk] = pd.Series(float("nan"), index=dates)
            close_df = pd.DataFrame(close_frames, index=dates)
            return pd.concat({"Close": close_df}, axis=1)
        # 개별 호출 fallback
        tk = tickers
        if tk in data_map:
            v = data_map[tk]
            if isinstance(v, pd.Series):
                return pd.DataFrame({"Close": v})
            elif isinstance(v, (int, float)):
                return _make_close_df(v, periods)
            elif isinstance(v, list):
                return _make_close_df(v, max(periods, len(v)))
        return pd.DataFrame()
    return mock_dl


class TestYieldCurveSignal:
    """수익률 곡선 분기 테스트."""

    def test_positive_spread(self):
        """TNX > IRX + 0.5 → positive."""
        mock_dl = _make_batch_mock({"^TNX": 4.5, "^IRX": 3.5})
        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()
            assert result["yield_curve_signal"] == "positive"
            assert result["yield_curve_spread"] == 1.0

    def test_inverted_spread(self):
        """TNX < IRX - 0.2 → inverted."""
        mock_dl = _make_batch_mock({"^TNX": 3.0, "^IRX": 4.0})
        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()
            assert result["yield_curve_signal"] == "inverted"
            assert result["yield_curve_spread"] < 0

    def test_flat_spread(self):
        """-0.2 ≤ spread ≤ 0.5 → flat."""
        mock_dl = _make_batch_mock({"^TNX": 4.0, "^IRX": 3.9})
        with patch("yfinance.download", side_effect=mock_dl):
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
        mock_dl = _make_batch_mock({"^VIX": vix_vals})
        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()
            assert result["vix_trend"] == "rising"

    def test_vix_falling(self):
        """VIX < MA20 * 0.9 → falling."""
        dates = pd.bdate_range("2025-01-01", periods=60)
        vix_vals = pd.Series(20.0, index=dates)
        vix_vals.iloc[-1] = 15.0  # 15 < 20*0.9=18
        mock_dl = _make_batch_mock({"^VIX": vix_vals})
        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()
            assert result["vix_trend"] == "falling"

    def test_vix_stable(self):
        """VIX ≈ MA20 → stable."""
        dates = pd.bdate_range("2025-01-01", periods=60)
        vix_vals = pd.Series(20.0, index=dates)
        mock_dl = _make_batch_mock({"^VIX": vix_vals})
        with patch("yfinance.download", side_effect=mock_dl):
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
        mock_dl = _make_batch_mock({"^TNX": 4.5, "^IRX": 3.5, "^VIX": vix_vals})
        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()
            assert result["market_breadth_score"] > 0
