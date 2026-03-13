"""컨빅션 필터가 all-NaN score 컬럼을 안전하게 건너뛰는지 테스트."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from scripts.auto_screener import comprehensive_scoring
from src.scoring.regime import MarketRegime, REGIME_ADJUSTMENTS


class TestConvictionNaNSkip:
    """score_ 컬럼이 전부 NaN이면 RuntimeWarning 없이 건너뛰어야 한다."""

    def _make_data(self):
        np.random.seed(42)
        tickers = [f"TICK{i}" for i in range(50)]
        factors = pd.DataFrame({
            "pe_ratio": np.random.uniform(10, 30, 50),
            "pb_ratio": np.random.uniform(1, 5, 50),
            "roe": np.random.uniform(5, 25, 50),
            "beta": np.random.uniform(0.5, 1.5, 50),
            "volatility_annual": np.random.uniform(0.15, 0.35, 50),
            "max_drawdown": np.random.uniform(-0.4, -0.05, 50),
            "downside_volatility": np.random.uniform(0.1, 0.3, 50),
            "rsi_14": np.random.uniform(30, 70, 50),
            "price_momentum_12_1": np.random.uniform(-10, 30, 50),
            "sector": ["Technology"] * 25 + ["Healthcare"] * 25,
        }, index=tickers)
        trend = pd.DataFrame({
            "r_squared": np.random.uniform(0.3, 0.9, 50),
            "trend_return": np.random.uniform(-5, 20, 50),
            "smoothness": np.random.uniform(2, 30, 50),
            "pos_months": np.random.randint(3, 10, 50),
            "above_ma200": [True] * 30 + [False] * 20,
            "golden_cross": [True] * 25 + [False] * 25,
        }, index=tickers)
        return factors, trend

    def test_bear_no_nanmean_warning(self):
        """bear 레짐 + 희소 데이터에서 nanmean 경고 없음."""
        factors, trend = self._make_data()
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        bear = MarketRegime(
            regime="bear", label="하락장", confidence=0.8,
            signals={}, adjustments=REGIME_ADJUSTMENTS["bear"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result, portfolio = comprehensive_scoring(
                factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
                config_dir, top_n=15, market="US", regime=bear,
            )
        assert not result.empty

    def test_bull_no_nanmean_warning(self):
        """bull 레짐 + 희소 데이터에서 nanmean 경고 없음."""
        factors, trend = self._make_data()
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        bull = MarketRegime(
            regime="bull", label="상승장", confidence=0.9,
            signals={}, adjustments=REGIME_ADJUSTMENTS["bull"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result, portfolio = comprehensive_scoring(
                factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
                config_dir, top_n=15, market="US", regime=bull,
            )
        assert not result.empty
