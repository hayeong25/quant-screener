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
