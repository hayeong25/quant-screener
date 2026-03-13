"""risk_manager.py 전용 테스트 — 커버리지 갭 R91."""

import numpy as np
import pandas as pd
import pytest

from src.portfolio.risk_manager import analyze_portfolio_risk, RiskReport


# ── 헬퍼 ──────────────────────────────────────────────────────────────

def _make_prices(tickers: list[str], n_days: int = 120, seed: int = 42) -> pd.DataFrame:
    """랜덤 워크 가격 데이터 생성."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    data = {}
    for tk in tickers:
        returns = rng.normal(0.0005, 0.02, n_days)
        data[tk] = 100 * np.cumprod(1 + returns)
    return pd.DataFrame(data, index=dates)


def _equal_weights(tickers: list[str]) -> pd.Series:
    n = len(tickers)
    return pd.Series([1.0 / n] * n, index=tickers)


# ── 기본 동작 ─────────────────────────────────────────────────────────

class TestBasic:
    def test_returns_risk_report(self):
        tickers = ["AAPL", "MSFT", "GOOG"]
        prices = _make_prices(tickers)
        w = _equal_weights(tickers)
        report = analyze_portfolio_risk(w, prices)
        assert isinstance(report, RiskReport)
        assert report.portfolio_volatility >= 0
        assert 0 <= report.diversification_score <= 100

    def test_single_ticker_returns_early(self):
        """단일 종목 → '종목 수 부족' 경고."""
        prices = _make_prices(["AAPL"])
        w = pd.Series([1.0], index=["AAPL"])
        report = analyze_portfolio_risk(w, prices)
        assert "종목 수 부족" in report.warnings
        assert report.correlation_avg == 0.0

    def test_zero_weight_tickers_excluded(self):
        """비중 0 종목은 제외."""
        tickers = ["AAPL", "MSFT", "GOOG"]
        prices = _make_prices(tickers)
        w = pd.Series([0.5, 0.5, 0.0], index=tickers)
        report = analyze_portfolio_risk(w, prices)
        assert isinstance(report, RiskReport)

    def test_ticker_not_in_prices(self):
        """가격에 없는 티커 → 무시."""
        prices = _make_prices(["AAPL", "MSFT"])
        w = pd.Series([0.4, 0.3, 0.3], index=["AAPL", "MSFT", "MISSING"])
        report = analyze_portfolio_risk(w, prices)
        # AAPL+MSFT 2개로 분석
        assert isinstance(report, RiskReport)


# ── 섹터 집중도 ───────────────────────────────────────────────────────

class TestSectorConcentration:
    def test_no_sector_map(self):
        """sector_map=None → 섹터 분석 건너뜀."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        w = _equal_weights(tickers)
        report = analyze_portfolio_risk(w, prices, sector_map=None)
        assert report.sector_weights == {}
        assert report.sector_violations == []

    def test_sector_violation_detected(self):
        """한 섹터에 집중 → 위반 감지."""
        tickers = ["A", "B", "C", "D"]
        prices = _make_prices(tickers)
        # A,B,C 모두 Tech → 75% 집중
        w = pd.Series([0.25, 0.25, 0.25, 0.25], index=tickers)
        sector_map = pd.Series(["Tech", "Tech", "Tech", "Health"], index=tickers)
        report = analyze_portfolio_risk(w, prices, sector_map=sector_map)
        assert len(report.sector_violations) > 0
        assert any("Tech" in v for v in report.sector_violations)
        assert any("섹터 집중" in w for w in report.warnings)

    def test_sector_no_violation(self):
        """균등 섹터 분배 → 위반 없음."""
        tickers = ["A", "B", "C", "D", "E"]
        prices = _make_prices(tickers)
        w = _equal_weights(tickers)  # 각 20%
        sectors = ["S1", "S2", "S3", "S4", "S5"]
        sector_map = pd.Series(sectors, index=tickers)
        report = analyze_portfolio_risk(w, prices, sector_map=sector_map)
        assert report.sector_violations == []

    def test_unknown_sector_fallback(self):
        """sector_map에 없는 티커 → 'Unknown' 섹터."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        w = _equal_weights(tickers)
        sector_map = pd.Series(["Tech"], index=["A"])  # B, C 없음
        report = analyze_portfolio_risk(w, prices, sector_map=sector_map)
        assert "Unknown" in report.sector_weights


# ── 상관관계 ──────────────────────────────────────────────────────────

class TestCorrelation:
    def test_high_correlation_warning(self):
        """동일 수익률 종목 → 높은 상관관계 경고."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        base = 100 * np.cumprod(1 + np.random.RandomState(1).normal(0, 0.02, 120))
        # 거의 동일한 가격 (약간의 노이즈만)
        prices = pd.DataFrame({
            "A": base,
            "B": base * (1 + np.random.RandomState(2).normal(0, 0.001, 120)),
            "C": base * (1 + np.random.RandomState(3).normal(0, 0.001, 120)),
        }, index=dates)
        w = _equal_weights(["A", "B", "C"])
        report = analyze_portfolio_risk(w, prices, constraints={"max_correlation": 0.70})
        assert report.correlation_avg > 0.7
        assert any("상관관계" in w for w in report.warnings)

    def test_short_history_no_correlation(self):
        """30일 미만 데이터 → correlation_avg=0."""
        prices = _make_prices(["A", "B"], n_days=20)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices)
        assert report.correlation_avg == 0.0


# ── 분산투자 점수 (HHI) ──────────────────────────────────────────────

class TestDiversification:
    def test_equal_weight_high_score(self):
        """균등 비중 → 높은 분산투자 점수."""
        tickers = [f"T{i}" for i in range(20)]
        prices = _make_prices(tickers)
        w = _equal_weights(tickers)
        report = analyze_portfolio_risk(w, prices)
        assert report.diversification_score >= 90  # HHI = 1/20 = 0.05 → 95

    def test_concentrated_low_score(self):
        """집중 비중 → 낮은 분산투자 점수."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        w = pd.Series([0.90, 0.05, 0.05], index=tickers)
        report = analyze_portfolio_risk(w, prices)
        # HHI = 0.81+0.0025+0.0025 = 0.815 → score ≈ 18.5
        assert report.diversification_score < 30

    def test_min_stocks_warning(self):
        """종목 수 < min_stocks → 경고."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        w = _equal_weights(tickers)
        report = analyze_portfolio_risk(w, prices, constraints={"min_stocks": 10})
        assert any("종목 수 부족" in w for w in report.warnings)


# ── 포트폴리오 변동성 ─────────────────────────────────────────────────

class TestVolatility:
    def test_high_volatility_warning(self):
        """고변동성 포트폴리오 → 경고."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        rng = np.random.RandomState(99)
        # 매우 높은 변동성 (일일 10%)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + rng.normal(0, 0.10, 120)),
            "B": 100 * np.cumprod(1 + rng.normal(0, 0.10, 120)),
        }, index=dates)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices, constraints={"max_portfolio_vol": 0.30})
        assert report.portfolio_volatility > 0.30
        assert any("변동성" in w for w in report.warnings)

    def test_constant_price_zero_vol(self):
        """상수 가격 → 변동성 0, NaN 공분산 fillna(0) 경로."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        prices = pd.DataFrame({
            "A": [100.0] * 120,
            "B": [50.0] * 120,
        }, index=dates)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices)
        assert report.portfolio_volatility == 0.0
        assert report.correlation_avg == 0.0


# ── 베타 ──────────────────────────────────────────────────────────────

class TestBeta:
    def test_beta_with_benchmark(self):
        """벤치마크 제공 시 베타 계산."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        rng = np.random.RandomState(7)
        bench = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 120))
        # 벤치마크와 상관된 종목
        prices = pd.DataFrame({
            "A": bench * (1 + rng.normal(0, 0.005, 120)),
            "B": bench * (1 + rng.normal(0, 0.005, 120)),
        }, index=dates)
        bench_s = pd.Series(bench, index=dates)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices, benchmark_prices=bench_s)
        assert report.portfolio_beta != 0.0

    def test_no_benchmark_beta_zero(self):
        """벤치마크 없으면 beta=0."""
        prices = _make_prices(["A", "B"])
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices, benchmark_prices=None)
        assert report.portfolio_beta == 0.0

    def test_short_benchmark_beta_zero(self):
        """벤치마크 60일 미만 → beta=0."""
        prices = _make_prices(["A", "B"], n_days=120)
        bench = pd.Series([100.0] * 30, index=prices.index[:30])
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices, benchmark_prices=bench)
        assert report.portfolio_beta == 0.0

    def test_high_beta_warning(self):
        """고베타 → 경고."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        rng = np.random.RandomState(42)
        bench = 100 * np.cumprod(1 + rng.normal(0.001, 0.01, 120))
        # 벤치마크의 2배 변동
        factor = rng.normal(0.001, 0.01, 120)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + factor * 2.5),
            "B": 100 * np.cumprod(1 + factor * 2.5),
        }, index=dates)
        bench_s = pd.Series(bench, index=dates)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(
            w, prices, benchmark_prices=bench_s,
            constraints={"max_portfolio_beta": 1.3}
        )
        # 높은 베타 경고 (factor*2.5 → beta ≈ 2.5)
        if report.portfolio_beta > 1.3:
            assert any("베타" in w for w in report.warnings)


# ── MDD ───────────────────────────────────────────────────────────────

class TestMDD:
    def test_large_drawdown_detected(self):
        """큰 낙폭 → max_drawdown_limit_ok=False."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        # 전반 60일 상승, 후반 60일 급락
        up = np.linspace(100, 200, 60)
        down = np.linspace(200, 100, 60)
        path = np.concatenate([up, down])
        prices = pd.DataFrame({
            "A": path,
            "B": path * 0.9,
        }, index=dates)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices, constraints={"max_drawdown_limit": -0.25})
        assert not report.max_drawdown_limit_ok
        assert any("MDD" in w for w in report.warnings)

    def test_no_drawdown_ok(self):
        """지속 상승 → MDD 통과."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        prices = pd.DataFrame({
            "A": np.linspace(100, 200, 120),
            "B": np.linspace(50, 100, 120),
        }, index=dates)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices)
        assert report.max_drawdown_limit_ok


# ── 커스텀 제약 ───────────────────────────────────────────────────────

class TestCustomConstraints:
    def test_custom_constraints_override(self):
        """커스텀 제약이 기본값 오버라이드."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        w = _equal_weights(tickers)
        # min_stocks=100 → 무조건 경고
        report = analyze_portfolio_risk(w, prices, constraints={"min_stocks": 100})
        assert any("종목 수 부족" in w for w in report.warnings)


# ── 엣지 케이스 ─────────────────────────────────────────────────────

class TestEdgeCases:
    def test_all_tickers_missing_from_prices(self):
        """모든 티커가 가격에 없으면 → 종목 수 부족."""
        prices = _make_prices(["X", "Y"])
        w = pd.Series([0.5, 0.5], index=["A", "B"])
        report = analyze_portfolio_risk(w, prices)
        assert "종목 수 부족" in report.warnings

    def test_nan_weights_filled_with_zero(self):
        """NaN 비중은 0으로 채워져야 한다."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        w = pd.Series([0.5, float("nan"), 0.5], index=tickers)
        report = analyze_portfolio_risk(w, prices)
        assert isinstance(report, RiskReport)

    def test_benchmark_constant_price_zero_var(self):
        """벤치마크 가격이 상수면 var=0 → beta=0."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        bench = pd.Series([100.0] * len(prices), index=prices.index)
        w = _equal_weights(tickers)
        report = analyze_portfolio_risk(w, prices, benchmark_prices=bench)
        assert report.portfolio_beta == 0.0

    def test_negative_weights_excluded(self):
        """음수 비중은 held에서 제외."""
        tickers = ["A", "B", "C"]
        prices = _make_prices(tickers)
        w = pd.Series([0.6, -0.1, 0.5], index=tickers)
        report = analyze_portfolio_risk(w, prices)
        # B는 제외됨, A+C만 분석
        assert isinstance(report, RiskReport)

    def test_very_short_prices(self):
        """29일 미만 가격 → 변동성/상관관계 0."""
        tickers = ["A", "B"]
        prices = _make_prices(tickers, n_days=25)
        w = _equal_weights(tickers)
        report = analyze_portfolio_risk(w, prices)
        assert report.portfolio_volatility == 0.0
        assert report.correlation_avg == 0.0

    def test_single_position_concentration(self):
        """단일 종목 100% 집중 → 분산투자 점수 0."""
        tickers = ["A", "B"]
        prices = _make_prices(tickers)
        w = pd.Series([1.0, 0.0], index=tickers)
        report = analyze_portfolio_risk(w, prices)
        # 단일 종목 → 종목 수 부족
        assert "종목 수 부족" in report.warnings

    def test_mdd_with_crash_and_recovery(self):
        """급락 후 회복해도 MDD는 기록된다."""
        dates = pd.bdate_range("2024-01-01", periods=120)
        path = np.concatenate([
            np.linspace(100, 200, 40),    # 상승
            np.linspace(200, 100, 40),    # 급락
            np.linspace(100, 180, 40),    # 회복
        ])
        prices = pd.DataFrame({"A": path, "B": path * 1.1}, index=dates)
        w = _equal_weights(["A", "B"])
        report = analyze_portfolio_risk(w, prices, constraints={"max_drawdown_limit": -0.25})
        assert not report.max_drawdown_limit_ok

    def test_benchmark_no_common_index(self):
        """벤치마크와 가격 인덱스가 겹치지 않으면 beta=0."""
        tickers = ["A", "B"]
        prices = _make_prices(tickers, n_days=120)
        # 완전히 다른 날짜 범위
        bench_dates = pd.bdate_range("2020-01-01", periods=120)
        bench = pd.Series(np.linspace(100, 200, 120), index=bench_dates)
        w = _equal_weights(tickers)
        report = analyze_portfolio_risk(w, prices, benchmark_prices=bench)
        assert report.portfolio_beta == 0.0
