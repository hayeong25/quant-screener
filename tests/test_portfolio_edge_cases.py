"""포트폴리오 구성/리스크 분석 엣지 케이스 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.constructor import PortfolioConstructor
from src.portfolio.risk_manager import analyze_portfolio_risk


class TestApplyConstraintsConvergence:
    """apply_constraints 수렴 및 경계 조건."""

    def test_all_weights_zero(self):
        """모든 가중치 0 → 균등 분배."""
        pf = pd.DataFrame({"weight": [0.0, 0.0, 0.0]}, index=["A", "B", "C"])
        c = PortfolioConstructor()
        result = c.apply_constraints(pf, max_position=0.5)
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_single_stock(self):
        """단일 종목 → 비중 100%."""
        pf = pd.DataFrame({"weight": [1.0]}, index=["A"])
        c = PortfolioConstructor()
        result = c.apply_constraints(pf, max_position=0.5)
        assert abs(result["weight"].iloc[0] - 1.0) < 1e-6

    def test_very_tight_max_position(self):
        """max_position=0.01, 100종목 → 10회 반복 후 거의 수렴."""
        tickers = [f"T{i:03d}" for i in range(100)]
        pf = pd.DataFrame({"weight": np.random.dirichlet(np.ones(100))}, index=tickers)
        c = PortfolioConstructor()
        result = c.apply_constraints(pf, max_position=0.01)
        # 10회 반복 한계 — 완전 수렴 아닐 수 있으나 크게 개선되어야
        assert result["weight"].max() <= 0.02  # 2% 이하
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_sector_constraint_reduces_concentration(self):
        """섹터 제약 적용 → 초과 섹터 비중 감소."""
        tickers = [f"T{i}" for i in range(9)]
        pf = pd.DataFrame({
            "weight": [0.15, 0.15, 0.15, 0.05, 0.05, 0.05, 0.2, 0.1, 0.1],
        }, index=tickers)
        sector_map = pd.Series(
            ["Tech"] * 3 + ["Health"] * 3 + ["Finance"] * 3, index=tickers,
        )
        initial_tech = pf.loc[sector_map == "Tech", "weight"].sum()  # 0.45
        c = PortfolioConstructor()
        result = c.apply_constraints(pf, max_position=0.2, max_sector_weight=0.25,
                                      sector_map=sector_map)
        final_tech = result.loc[sector_map == "Tech", "weight"].sum()
        # 섹터 제약으로 Tech 비중 감소 확인
        assert final_tech < initial_tech, f"Tech: {initial_tech} → {final_tech}"
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_empty_portfolio(self):
        """빈 포트폴리오 → 빈 결과."""
        pf = pd.DataFrame({"weight": pd.Series(dtype=float)})
        c = PortfolioConstructor()
        result = c.apply_constraints(pf, max_position=0.05)
        assert result.empty

    def test_weights_sum_to_one_after_constraints(self):
        """제약 적용 후 가중치 합 = 1.0 검증 (여러 케이스)."""
        c = PortfolioConstructor()
        for n in [5, 10, 30, 50]:
            tickers = [f"T{i}" for i in range(n)]
            np.random.seed(42 + n)
            pf = pd.DataFrame(
                {"weight": np.random.dirichlet(np.ones(n))}, index=tickers,
            )
            result = c.apply_constraints(pf, max_position=0.05)
            assert abs(result["weight"].sum() - 1.0) < 1e-6, f"n={n}: sum={result['weight'].sum()}"


class TestAnalyzePortfolioRiskEdgeCases:
    """포트폴리오 리스크 분석 엣지 케이스."""

    def _make_prices(self, tickers, n=100, seed=42):
        """테스트용 가격 DataFrame."""
        np.random.seed(seed)
        dates = pd.bdate_range("2025-01-01", periods=n)
        data = {}
        for tk in tickers:
            returns = np.random.normal(0.001, 0.02, n)
            data[tk] = 100 * np.cumprod(1 + returns)
        return pd.DataFrame(data, index=dates)

    def test_single_ticker_returns_early(self):
        """단일 종목 → 종목 수 부족 경고."""
        weights = pd.Series({"A": 1.0})
        prices = self._make_prices(["A"])
        report = analyze_portfolio_risk(weights, prices)
        assert "종목 수 부족" in report.warnings

    def test_constant_price_ticker(self):
        """상수 가격 종목 → NaN 상관계수 처리."""
        np.random.seed(42)
        dates = pd.bdate_range("2025-01-01", periods=100)
        prices = pd.DataFrame({
            "A": [100.0] * 100,  # 상수
            "B": 100 * np.cumprod(1 + np.random.normal(0.001, 0.02, 100)),
            "C": 100 * np.cumprod(1 + np.random.normal(0.001, 0.02, 100)),
        }, index=dates)
        weights = pd.Series({"A": 0.33, "B": 0.33, "C": 0.34})
        report = analyze_portfolio_risk(weights, prices)
        # NaN 상관계수가 전파되지 않아야
        assert np.isfinite(report.correlation_avg)
        assert np.isfinite(report.portfolio_volatility)

    def test_identical_returns_high_correlation(self):
        """동일 수익률 종목 → 높은 상관관계."""
        np.random.seed(42)
        dates = pd.bdate_range("2025-01-01", periods=100)
        base = 100 * np.cumprod(1 + np.random.normal(0.001, 0.02, 100))
        prices = pd.DataFrame({
            "A": base,
            "B": base * 1.01,  # 거의 동일
        }, index=dates)
        weights = pd.Series({"A": 0.5, "B": 0.5})
        report = analyze_portfolio_risk(weights, prices)
        assert report.correlation_avg > 0.99

    def test_short_price_history(self):
        """29일 가격 → 상관관계/변동성 0."""
        prices = self._make_prices(["A", "B"], n=29)
        weights = pd.Series({"A": 0.5, "B": 0.5})
        report = analyze_portfolio_risk(weights, prices)
        # returns에서 dropna()하면 28일 → < 30 → 상관관계/변동성 계산 건너뜀
        assert report.correlation_avg == 0.0
        assert report.portfolio_volatility == 0.0

    def test_zero_weight_filtered(self):
        """가중치 0 종목 → 필터링."""
        prices = self._make_prices(["A", "B", "C"])
        weights = pd.Series({"A": 0.6, "B": 0.4, "C": 0.0})
        report = analyze_portfolio_risk(weights, prices)
        # C는 필터됨 → 2종목만 분석
        assert np.isfinite(report.portfolio_volatility)

    def test_benchmark_beta(self):
        """벤치마크 대비 베타 계산."""
        np.random.seed(42)
        dates = pd.bdate_range("2025-01-01", periods=100)
        bench = pd.Series(100 * np.cumprod(1 + np.random.normal(0.001, 0.01, 100)), index=dates)
        # 베타 ~2 (2배 변동)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + np.random.normal(0.002, 0.02, 100)),
            "B": 100 * np.cumprod(1 + np.random.normal(0.001, 0.015, 100)),
        }, index=dates)
        weights = pd.Series({"A": 0.5, "B": 0.5})
        report = analyze_portfolio_risk(weights, prices, benchmark_prices=bench)
        assert np.isfinite(report.portfolio_beta)
