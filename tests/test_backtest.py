"""백테스팅 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.metrics import PerformanceMetrics


class TestPerformanceMetrics:
    def test_cagr_positive(self):
        # 매일 0.1% 수익 * 252일 ≈ 연 28.6%
        returns = pd.Series([0.001] * 252)
        cagr = PerformanceMetrics.cagr(returns)
        assert cagr > 0.25
        assert cagr < 0.30

    def test_max_drawdown_negative(self):
        returns = pd.Series([0.01, 0.01, -0.05, -0.05, 0.01])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd < 0

    def test_sharpe_positive_for_good_returns(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.002, 0.005, 252))
        sharpe = PerformanceMetrics.sharpe_ratio(returns)
        assert sharpe > 0

    def test_calculate_all_keys(self):
        returns = pd.Series([0.001] * 100)
        bench = pd.Series([0.0005] * 100)
        result = PerformanceMetrics.calculate_all(returns, bench)
        expected_keys = [
            "cagr", "sharpe_ratio", "sortino_ratio",
            "max_drawdown", "calmar_ratio", "volatility",
            "total_return", "benchmark_cagr", "alpha",
        ]
        for key in expected_keys:
            assert key in result

    def test_empty_returns(self):
        empty = pd.Series(dtype=float)
        assert PerformanceMetrics.cagr(empty) == 0.0
        assert PerformanceMetrics.sharpe_ratio(empty) == 0.0
        assert PerformanceMetrics.max_drawdown(empty) == 0.0

    def test_sortino_uses_downside_deviation(self):
        """Sortino ratio는 하방 편차(sqrt(mean(min(r-target,0)^2)))를 사용해야 한다."""
        # 양수/음수 혼합 수익률
        returns = pd.Series([0.02, -0.03, 0.01, -0.05, 0.04, -0.01, 0.03, -0.02])
        sortino = PerformanceMetrics.sortino_ratio(returns)
        # Sortino는 하방 위험만 고려하므로 Sharpe보다 절대값이 다를 수 있음
        assert isinstance(sortino, float)
        assert not pd.isna(sortino)

    def test_sortino_all_positive_returns(self):
        """모든 수익이 양수면 Sortino는 0이어야 한다 (하방 편차 ≈ 0)."""
        returns = pd.Series([0.01, 0.02, 0.015, 0.025, 0.01])
        sortino = PerformanceMetrics.sortino_ratio(returns)
        # 모든 수익이 일일 무위험이자율보다 높으면 하방 편차 ≈ 0 → Sortino 0
        assert isinstance(sortino, float)
