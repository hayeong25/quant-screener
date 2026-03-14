"""레짐 감지에서 매크로 시그널 None/NaN 값 방어 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.scoring.regime import detect_regime


def _make_prices(n: int = 252, trend: float = 0.001) -> pd.Series:
    """테스트용 가격 시계열."""
    np.random.seed(42)
    dates = pd.bdate_range("2025-01-01", periods=n)
    returns = np.random.normal(trend, 0.01, n)
    return pd.Series(100 * np.cumprod(1 + returns), index=dates)


class TestMacroSignalsNone:
    """매크로 시그널 값이 None/NaN일 때 TypeError 방지."""

    def test_yield_curve_spread_none(self):
        """yield_curve_spread=None → TypeError 없이 정상."""
        prices = _make_prices()
        macro = {"yield_curve_signal": "inverted", "yield_curve_spread": None}
        result = detect_regime(prices, macro_signals=macro)
        assert result.regime in ("bull", "bear", "sideways")

    def test_yield_curve_spread_nan(self):
        """yield_curve_spread=NaN → 'nan%' 대신 '0.00%'."""
        prices = _make_prices()
        macro = {"yield_curve_signal": "flat", "yield_curve_spread": np.nan}
        result = detect_regime(prices, macro_signals=macro)
        if "수익률곡선" in result.signals:
            assert "nan" not in result.signals["수익률곡선"]

    def test_market_breadth_score_none(self):
        """market_breadth_score=None → abs(None) TypeError 방지."""
        prices = _make_prices()
        macro = {"market_breadth_score": None}
        result = detect_regime(prices, macro_signals=macro)
        assert result.regime in ("bull", "bear", "sideways")

    def test_all_macro_signals_none(self):
        """모든 매크로 시그널이 None → 정상 작동."""
        prices = _make_prices()
        macro = {
            "yield_curve_signal": "inverted",
            "yield_curve_spread": None,
            "market_breadth_score": None,
        }
        result = detect_regime(prices, macro_signals=macro)
        assert result.regime in ("bull", "bear", "sideways")

    def test_empty_macro_signals(self):
        """빈 dict → 매크로 블록 건너뜀."""
        prices = _make_prices()
        result = detect_regime(prices, macro_signals={})
        assert result.regime in ("bull", "bear", "sideways")

    def test_no_macro_signals(self):
        """macro_signals=None → 정상."""
        prices = _make_prices()
        result = detect_regime(prices, macro_signals=None)
        assert result.regime in ("bull", "bear", "sideways")
