"""백테스트 성과 지표 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.metrics import PerformanceMetrics


class TestCagrEdgeCases:
    """CAGR 계산 엣지 케이스."""

    def test_empty_series(self):
        assert PerformanceMetrics.cagr(pd.Series([], dtype=float)) == 0.0

    def test_all_nan(self):
        assert PerformanceMetrics.cagr(pd.Series([np.nan, np.nan])) == 0.0

    def test_single_day(self):
        """단일 일간 수익률 → 연환산."""
        result = PerformanceMetrics.cagr(pd.Series([0.05]))
        assert result > 0  # 양수
        assert np.isfinite(result)

    def test_total_loss(self):
        """완전 손실 (-100%) → 0.0."""
        assert PerformanceMetrics.cagr(pd.Series([-1.0])) == 0.0

    def test_with_nan_mixed(self):
        """일부 NaN 포함 → dropna 후 정상 계산."""
        result = PerformanceMetrics.cagr(pd.Series([0.01, np.nan, 0.02, np.nan, 0.01]))
        assert result > 0


class TestMaxDrawdownEdgeCases:
    """MDD 엣지 케이스."""

    def test_all_positive_returns(self):
        """전부 양수 수익 → MDD=0."""
        result = PerformanceMetrics.max_drawdown(pd.Series([0.01, 0.02, 0.03, 0.01]))
        assert result == pytest.approx(0.0)

    def test_actual_drawdown(self):
        """실제 낙폭 검증."""
        returns = pd.Series([0.10, -0.20, 0.05])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd < 0
        assert abs(mdd - (-0.2)) < 1e-10

    def test_empty(self):
        assert PerformanceMetrics.max_drawdown(pd.Series([], dtype=float)) == 0.0

    def test_all_nan(self):
        assert PerformanceMetrics.max_drawdown(pd.Series([np.nan, np.nan])) == 0.0


class TestSharpeEdgeCases:
    """샤프 비율 엣지 케이스."""

    def test_constant_returns(self):
        """동일 수익률 → std≈0 → 0.0."""
        assert PerformanceMetrics.sharpe_ratio(pd.Series([0.01, 0.01, 0.01])) == 0.0

    def test_empty(self):
        assert PerformanceMetrics.sharpe_ratio(pd.Series([], dtype=float)) == 0.0


class TestCalculateAll:
    """calculate_all 통합 테스트."""

    def test_without_benchmark(self):
        """벤치마크 없이 → alpha/benchmark_cagr 키 없음."""
        returns = pd.Series([0.01, 0.02, -0.01, 0.005])
        result = PerformanceMetrics.calculate_all(returns)
        assert "cagr" in result
        assert "sharpe_ratio" in result
        assert "max_drawdown" in result
        assert "benchmark_cagr" not in result
        assert "alpha" not in result

    def test_with_benchmark(self):
        """벤치마크 포함 → alpha = cagr - benchmark_cagr."""
        returns = pd.Series([0.01, 0.02, -0.01])
        bench = pd.Series([0.005, 0.01, -0.005])
        result = PerformanceMetrics.calculate_all(returns, bench)
        assert "benchmark_cagr" in result
        assert "alpha" in result
        assert result["alpha"] == pytest.approx(
            result["cagr"] - result["benchmark_cagr"]
        )

    def test_empty_benchmark_ignored(self):
        """빈 벤치마크 → alpha 없음."""
        returns = pd.Series([0.01, 0.02])
        bench = pd.Series([], dtype=float)
        result = PerformanceMetrics.calculate_all(returns, bench)
        assert "benchmark_cagr" not in result


class TestCalmarEdgeCases:
    """칼마 비율 엣지 케이스."""

    def test_no_drawdown(self):
        """MDD=0 → 칼마=0."""
        result = PerformanceMetrics.calmar_ratio(pd.Series([0.01, 0.02, 0.03]))
        assert result == 0.0

    def test_with_drawdown(self):
        """MDD < 0 → 양의 칼마."""
        returns = pd.Series([0.02, -0.10, 0.03, 0.04, 0.01] * 50)
        result = PerformanceMetrics.calmar_ratio(returns)
        assert isinstance(result, float)
        assert np.isfinite(result)

    def test_empty(self):
        assert PerformanceMetrics.calmar_ratio(pd.Series([], dtype=float)) == 0.0


class TestSortinoEdgeCases:
    """소르티노 비율 엣지 케이스."""

    def test_empty(self):
        assert PerformanceMetrics.sortino_ratio(pd.Series([], dtype=float)) == 0.0

    def test_all_positive_zero_downside(self):
        """모든 수익 양수 + 무위험이자율 0% → 하방 편차 ≈ 0 → 0.0."""
        returns = pd.Series([0.01, 0.02, 0.015, 0.025, 0.01])
        result = PerformanceMetrics.sortino_ratio(returns, risk_free=0.0)
        assert result == 0.0

    def test_mixed_returns(self):
        """혼합 수익 → 유한한 결과."""
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        result = PerformanceMetrics.sortino_ratio(returns)
        assert isinstance(result, float)
        assert np.isfinite(result)


class TestVolatilityEdgeCases:
    """변동성 엣지 케이스."""

    def test_empty(self):
        result = PerformanceMetrics.calculate_all(pd.Series([], dtype=float))
        assert result["volatility"] == 0.0

    def test_all_nan(self):
        result = PerformanceMetrics.calculate_all(pd.Series([np.nan, np.nan]))
        assert result["volatility"] == 0.0

    def test_positive_volatility(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0, 0.01, 252))
        result = PerformanceMetrics.calculate_all(returns)
        assert result["volatility"] > 0
        assert result["volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=0.2)
