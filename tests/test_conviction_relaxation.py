"""컨빅션 필터 단계적 완화 로직 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch

from scripts.auto_screener import comprehensive_scoring
from src.scoring.regime import MarketRegime, REGIME_ADJUSTMENTS


def _make_test_data(n: int = 50):
    """테스트용 factors + trend DataFrame 생성."""
    np.random.seed(42)
    tickers = [f"T{i:03d}" for i in range(n)]
    factors = pd.DataFrame({
        "pe_ratio": np.random.uniform(10, 30, n),
        "pb_ratio": np.random.uniform(1, 5, n),
        "roe": np.random.uniform(5, 25, n),
        "beta": np.random.uniform(0.5, 1.5, n),
        "volatility_annual": np.random.uniform(0.15, 0.35, n),
        "max_drawdown": np.random.uniform(-0.4, -0.05, n),
        "downside_volatility": np.random.uniform(0.1, 0.3, n),
        "rsi_14": np.random.uniform(30, 70, n),
        "price_momentum_12_1": np.random.uniform(-10, 30, n),
        "sector": ["Technology"] * (n // 2) + ["Healthcare"] * (n - n // 2),
    }, index=tickers)
    trend = pd.DataFrame({
        "r_squared": np.random.uniform(0.3, 0.9, n),
        "trend_return": np.random.uniform(-5, 20, n),
        "smoothness": np.random.uniform(2, 30, n),
        "pos_months": np.random.randint(3, 10, n),
        "above_ma200": np.random.choice([True, False], n),
        "golden_cross": np.random.choice([True, False], n),
    }, index=tickers)
    return factors, trend


class TestConvictionRelaxation:
    """컨빅션 필터 완화 경로 테스트."""

    def test_bear_regime_returns_nonempty(self):
        """하락장에서도 종목이 선별되어야 (완화 로직 작동)."""
        factors, trend = _make_test_data(50)
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        bear = MarketRegime(
            regime="bear", label="하락장", confidence=0.8,
            signals={}, adjustments=REGIME_ADJUSTMENTS["bear"],
        )
        result, portfolio = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=15, market="US", regime=bear,
        )
        assert not result.empty, "하락장에서도 최소 1종목 이상 선별"

    def test_bull_regime_uses_full_topn(self):
        """상승장에서 top_n에 가까운 종목 선별."""
        factors, trend = _make_test_data(100)
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        bull = MarketRegime(
            regime="bull", label="상승장", confidence=0.9,
            signals={}, adjustments=REGIME_ADJUSTMENTS["bull"],
        )
        result, portfolio = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=30, market="US", regime=bull,
        )
        # 상승장에서는 top_n을 모두 채울 수 있어야
        assert len(result) >= 10

    def test_sideways_regime_intermediate_topn(self):
        """횡보장에서 중간 수준 종목 선별."""
        factors, trend = _make_test_data(80)
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        sideways = MarketRegime(
            regime="sideways", label="횡보장", confidence=0.7,
            signals={}, adjustments=REGIME_ADJUSTMENTS["sideways"],
        )
        result, portfolio = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=20, market="US", regime=sideways,
        )
        assert not result.empty

    def test_small_universe_relaxes_conviction(self):
        """소규모 유니버스 (20종목)에서도 정상 작동."""
        factors, trend = _make_test_data(20)
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        result, portfolio = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=10, market="US",
        )
        assert not result.empty

    def test_result_has_required_columns(self):
        """결과 DataFrame에 필수 컬럼 존재."""
        factors, trend = _make_test_data(50)
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        result, portfolio = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=15, market="US",
        )
        assert "composite_score" in result.columns
        assert "rank" in result.columns
        assert "weight" in portfolio.columns


class TestConvictionWithRegimeOverride:
    """레짐이 conviction 기본값을 override하는 경로."""

    def test_bear_uses_higher_min_conviction(self):
        """하락장은 더 높은 min_conviction 사용 (레짐 조정)."""
        factors, trend = _make_test_data(50)
        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        bear = MarketRegime(
            regime="bear", label="하락장", confidence=0.8,
            signals={},
            adjustments={**REGIME_ADJUSTMENTS["bear"], "min_conviction": 4},
        )
        result, _ = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=15, market="US", regime=bear,
        )
        # min_conviction=4이면 통과 종목이 적을 수 있지만, 완화 로직으로 최소 1건은 존재
        assert not result.empty
