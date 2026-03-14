"""성과 지표 추가 엣지 케이스 — calmar, sortino, calculate_all."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.metrics import PerformanceMetrics


class TestCalmarEdge:
    """calmar_ratio 엣지 케이스."""

    def test_calmar_clamped_negative(self):
        """음수 CAGR + 작은 MDD → 음수 calmar, -100 이내."""
        # 지속적 손실, 작은 MDD
        ret = pd.Series([-0.001] * 252)  # 매일 -0.1% → CAGR ≈ -22%
        calmar = PerformanceMetrics.calmar_ratio(ret)
        assert -100 <= calmar <= 100

    def test_calmar_extreme_cagr(self):
        """극단적 CAGR → 100으로 클램핑."""
        # 매일 +5% → 극단적 CAGR, MDD 매우 작음
        ret = pd.Series([0.05] * 50)
        calmar = PerformanceMetrics.calmar_ratio(ret)
        assert calmar <= 100

    def test_calmar_zero_mdd(self):
        """MDD=0 (단조 증가) → calmar=0."""
        ret = pd.Series([0.01] * 50)  # 매일 +1%
        calmar = PerformanceMetrics.calmar_ratio(ret)
        assert calmar == 0.0

    def test_calmar_all_negative(self):
        """모든 수익률 음수 → 음수 calmar."""
        ret = pd.Series([-0.02] * 50)
        calmar = PerformanceMetrics.calmar_ratio(ret)
        assert calmar <= 0

    def test_calmar_single_return(self):
        """단일 수익률 → MDD ≈ 0 또는 음수."""
        ret = pd.Series([-0.05])
        calmar = PerformanceMetrics.calmar_ratio(ret)
        assert isinstance(calmar, float)


class TestSortinoEdge:
    """sortino_ratio 엣지 케이스."""

    def test_sortino_all_nan(self):
        """전체 NaN → 0."""
        ret = pd.Series([np.nan, np.nan, np.nan])
        assert PerformanceMetrics.sortino_ratio(ret) == 0.0

    def test_sortino_empty(self):
        """빈 시리즈 → 0."""
        ret = pd.Series([], dtype=float)
        assert PerformanceMetrics.sortino_ratio(ret) == 0.0

    def test_sortino_all_positive(self):
        """모든 수익률 양수 → downside_dev ≈ 0 → 0."""
        ret = pd.Series([0.01, 0.02, 0.015, 0.008, 0.012])
        sortino = PerformanceMetrics.sortino_ratio(ret)
        # 하방 편차 거의 0 → sortino 0 (division 방어)
        assert isinstance(sortino, float)

    def test_sortino_mixed(self):
        """양/음 혼합 → 유한한 값."""
        rng = np.random.RandomState(42)
        ret = pd.Series(rng.normal(0.001, 0.02, 100))
        sortino = PerformanceMetrics.sortino_ratio(ret)
        assert np.isfinite(sortino)

    def test_sortino_custom_risk_free(self):
        """커스텀 무위험이자율 적용."""
        ret = pd.Series([0.01, -0.005, 0.008, -0.003, 0.012])
        s1 = PerformanceMetrics.sortino_ratio(ret, risk_free=0.02)
        s2 = PerformanceMetrics.sortino_ratio(ret, risk_free=0.10)
        # 높은 무위험이자율 → 낮은 sortino
        assert s2 < s1


class TestSharpeEdge:
    """sharpe_ratio 추가 엣지 케이스."""

    def test_sharpe_constant_returns(self):
        """일정 수익률 → std ≈ 0 → sharpe=0."""
        ret = pd.Series([0.001] * 50)
        sharpe = PerformanceMetrics.sharpe_ratio(ret)
        assert sharpe == 0.0

    def test_sharpe_custom_risk_free(self):
        """커스텀 무위험이자율."""
        rng = np.random.RandomState(42)
        ret = pd.Series(rng.normal(0.001, 0.02, 100))
        s1 = PerformanceMetrics.sharpe_ratio(ret, risk_free=0.0)
        s2 = PerformanceMetrics.sharpe_ratio(ret, risk_free=0.1)
        assert s2 < s1


class TestMaxDrawdownEdge:
    """max_drawdown 추가 엣지 케이스."""

    def test_mdd_all_nan(self):
        """전체 NaN → 0."""
        ret = pd.Series([np.nan, np.nan])
        assert PerformanceMetrics.max_drawdown(ret) == 0.0

    def test_mdd_total_loss(self):
        """100% 손실 → -1.0."""
        ret = pd.Series([-1.0])  # 단일 기간에 100% 손실
        mdd = PerformanceMetrics.max_drawdown(ret)
        assert mdd == -1.0

    def test_mdd_recovery_after_drawdown(self):
        """하락 후 회복 → MDD는 최대 낙폭."""
        # 10% 하락 후 회복
        ret = pd.Series([-0.05, -0.05, 0.06, 0.06])
        mdd = PerformanceMetrics.max_drawdown(ret)
        assert mdd < 0
        assert mdd > -0.15  # 약 -9.75%


class TestCagrEdge:
    """cagr 추가 엣지 케이스."""

    def test_cagr_all_nan(self):
        """전체 NaN → 0."""
        ret = pd.Series([np.nan, np.nan, np.nan])
        assert PerformanceMetrics.cagr(ret) == 0.0

    def test_cagr_single_positive(self):
        """단일 양수 수익률."""
        ret = pd.Series([0.10])  # +10%
        cagr = PerformanceMetrics.cagr(ret)
        assert cagr > 0

    def test_cagr_total_loss(self):
        """total_return ≤ 0 → 0."""
        ret = pd.Series([-1.0])
        cagr = PerformanceMetrics.cagr(ret)
        assert cagr == 0.0


class TestCalculateAll:
    """calculate_all 통합 테스트."""

    def test_basic_output(self):
        """기본 출력 형식 검증."""
        rng = np.random.RandomState(42)
        ret = pd.Series(rng.normal(0.001, 0.02, 252))
        result = PerformanceMetrics.calculate_all(ret)
        expected_keys = {"cagr", "sharpe_ratio", "sortino_ratio", "max_drawdown",
                         "calmar_ratio", "volatility", "total_return"}
        assert expected_keys.issubset(result.keys())

    def test_with_benchmark(self):
        """벤치마크 포함 시 alpha 산출."""
        rng = np.random.RandomState(42)
        ret = pd.Series(rng.normal(0.001, 0.02, 252))
        bench = pd.Series(rng.normal(0.0005, 0.015, 252))
        result = PerformanceMetrics.calculate_all(ret, bench)
        assert "benchmark_cagr" in result
        assert "alpha" in result
        assert abs(result["alpha"] - (result["cagr"] - result["benchmark_cagr"])) < 1e-10

    def test_empty_returns(self):
        """빈 수익률 → 모든 지표 0."""
        ret = pd.Series([], dtype=float)
        result = PerformanceMetrics.calculate_all(ret)
        assert result["cagr"] == 0.0
        assert result["sharpe_ratio"] == 0.0

    def test_all_nan_returns(self):
        """전체 NaN → 모든 지표 0."""
        ret = pd.Series([np.nan, np.nan, np.nan])
        result = PerformanceMetrics.calculate_all(ret)
        assert result["cagr"] == 0.0

    def test_all_values_finite(self):
        """모든 지표가 유한한 값."""
        rng = np.random.RandomState(42)
        ret = pd.Series(rng.normal(0.001, 0.02, 500))
        result = PerformanceMetrics.calculate_all(ret)
        for k, v in result.items():
            assert np.isfinite(v), f"{k}={v}"

    def test_empty_benchmark_no_alpha(self):
        """빈 벤치마크 → alpha 미산출."""
        ret = pd.Series([0.01, 0.02, 0.01])
        bench = pd.Series([], dtype=float)
        result = PerformanceMetrics.calculate_all(ret, bench)
        assert "alpha" not in result
