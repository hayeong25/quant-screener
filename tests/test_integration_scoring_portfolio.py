"""통합 테스트 — CompositeScorer → PortfolioConstructor → RiskManager 데이터 흐름."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import yaml

from src.scoring.composite import CompositeScorer
from src.scoring.normalizer import Normalizer
from src.factors.registry import FactorRegistry
from src.portfolio.risk_manager import analyze_portfolio_risk, RiskReport


# ── 헬퍼 ──────────────────────────────────────────────────────────────


def _make_registry_yaml(categories: dict | None = None, normalization: dict | None = None) -> str:
    """임시 YAML 파일을 생성하여 경로를 반환한다."""
    if categories is None:
        categories = {
            "value": {
                "weight": 0.4,
                "factors": [{"name": "pe_ratio", "weight": 1.0, "direction": "asc"}],
            },
            "quality": {
                "weight": 0.3,
                "factors": [{"name": "roe", "weight": 1.0, "direction": "desc"}],
            },
            "momentum": {
                "weight": 0.3,
                "factors": [{"name": "momentum_12m", "weight": 1.0, "direction": "desc"}],
            },
        }
    if normalization is None:
        normalization = {"method": "percentile", "winsorize": {"enabled": False}}
    raw = {"categories": categories, "normalization": normalization}
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.dump(raw, f, allow_unicode=True)
    return path


def _make_registry(categories: dict | None = None, normalization: dict | None = None) -> FactorRegistry:
    """최소 FactorRegistry를 생성한다."""
    path = _make_registry_yaml(categories, normalization)
    try:
        return FactorRegistry(config_path=path)
    finally:
        os.unlink(path)


def _make_factor_df(n: int = 30, seed: int = 42) -> pd.DataFrame:
    """합성 팩터 DataFrame을 생성한다."""
    rng = np.random.RandomState(seed)
    tickers = [f"T{i:03d}" for i in range(n)]
    return pd.DataFrame({
        "pe_ratio": rng.uniform(5, 40, n),
        "roe": rng.uniform(-0.1, 0.5, n),
        "momentum_12m": rng.uniform(-0.3, 0.6, n),
        "sector": rng.choice(["Tech", "Health", "Finance", "Energy", "Consumer"], n),
    }, index=tickers)


def _make_prices(tickers: list[str], days: int = 120, seed: int = 42) -> pd.DataFrame:
    """합성 일별 가격 DataFrame을 생성한다."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2025-06-01", periods=days)
    data = {}
    for tk in tickers:
        returns = rng.normal(0.0005, 0.02, days)
        data[tk] = 100 * np.cumprod(1 + returns)
    return pd.DataFrame(data, index=dates)


# ── CompositeScorer → 포트폴리오 흐름 ──────────────────────────────────


class TestScorerToPortfolio:
    """CompositeScorer 출력이 PortfolioConstructor 입력 요건을 충족하는지 검증."""

    def test_scorer_output_has_required_columns(self):
        """score() 출력에 composite_score, rank 컬럼이 있다."""
        reg = _make_registry()
        scorer = CompositeScorer(reg)
        df = _make_factor_df()
        result = scorer.score(df)
        assert "composite_score" in result.columns
        assert "rank" in result.columns

    def test_scorer_output_ranks_unique(self):
        """rank는 1부터 N까지 고유 값이다."""
        reg = _make_registry()
        scorer = CompositeScorer(reg)
        df = _make_factor_df(30)
        result = scorer.score(df)
        assert result["rank"].nunique() == len(result)
        assert result["rank"].min() == 1
        assert result["rank"].max() == len(result)

    def test_scorer_with_nan_factors(self):
        """일부 팩터가 NaN이어도 composite_score가 유효하다."""
        reg = _make_registry()
        scorer = CompositeScorer(reg)
        df = _make_factor_df(20)
        df.loc[df.index[:5], "pe_ratio"] = np.nan
        df.loc[df.index[10:15], "roe"] = np.nan
        result = scorer.score(df)
        # NaN 팩터가 있어도 다른 카테고리로 점수 계산
        assert result["composite_score"].notna().sum() >= 15

    def test_all_nan_single_category(self):
        """한 카테고리 전체가 NaN이어도 나머지 카테고리로 점수 계산."""
        reg = _make_registry()
        scorer = CompositeScorer(reg)
        df = _make_factor_df(10)
        df["pe_ratio"] = np.nan  # value 카테고리 전체 NaN
        result = scorer.score(df)
        # quality + momentum으로 점수 계산 가능
        assert result["composite_score"].notna().any()

    def test_scorer_sector_neutral_mode(self):
        """sector_neutral=True 모드에서 정상 동작."""
        categories = {
            "value": {
                "weight": 0.5,
                "factors": [{"name": "pe_ratio", "weight": 1.0, "direction": "asc"}],
            },
            "quality": {
                "weight": 0.5,
                "factors": [{"name": "roe", "weight": 1.0, "direction": "desc"}],
            },
        }
        norm = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": True}
        reg = _make_registry(categories, norm)
        scorer = CompositeScorer(reg)
        df = _make_factor_df(30)
        result = scorer.score(df)
        assert len(result) == 30
        assert result["rank"].max() == 30

    def test_sector_neutral_small_sector_fallback(self):
        """소규모 섹터(<5종목)는 전체 기준 정규화로 fallback."""
        categories = {
            "value": {
                "weight": 1.0,
                "factors": [{"name": "pe_ratio", "weight": 1.0, "direction": "asc"}],
            },
        }
        norm = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": True}
        reg = _make_registry(categories, norm)
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "pe_ratio": [10, 15, 20, 25, 30, 35, 40, 45, 50, 55],
            "sector": ["Tech"] * 7 + ["Rare"] * 3,  # Rare 섹터 < 5
        }, index=[f"T{i}" for i in range(10)])
        result = scorer.score(df)
        # 크래시 없이 모든 종목에 점수 할당
        assert len(result) == 10
        assert result["composite_score"].notna().all()

    def test_missing_factor_column_skipped(self):
        """factors.yaml에 정의되었으나 DataFrame에 없는 팩터는 건너뜀."""
        categories = {
            "value": {
                "weight": 0.5,
                "factors": [
                    {"name": "pe_ratio", "weight": 0.5, "direction": "asc"},
                    {"name": "pb_ratio", "weight": 0.5, "direction": "asc"},  # 없는 컬럼
                ],
            },
            "quality": {
                "weight": 0.5,
                "factors": [{"name": "roe", "weight": 1.0, "direction": "desc"}],
            },
        }
        reg = _make_registry(categories)
        scorer = CompositeScorer(reg)
        df = _make_factor_df(20)
        # pb_ratio 컬럼 없음 → 경고 후 건너뜀
        result = scorer.score(df)
        assert "composite_score" in result.columns
        assert result["composite_score"].notna().any()

    def test_rsi_nonlinear_transform(self):
        """RSI 비선형 변환이 정상 작동한다."""
        categories = {
            "momentum": {
                "weight": 1.0,
                "factors": [{"name": "rsi_14", "weight": 1.0, "direction": "desc"}],
            },
        }
        reg = _make_registry(categories)
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "rsi_14": [30, 50, 55, 60, 65, 70, 80],
        }, index=[f"T{i}" for i in range(7)])
        result = scorer.score(df)
        # 60 근처가 가장 높은 점수
        assert result["composite_score"].notna().all()


# ── PortfolioConstructor (직접 DataFrame 테스트) ────────────────────────


class TestPortfolioConstructorIntegration:
    """포트폴리오 구성 함수를 scored_df로 직접 테스트."""

    def _scored_df(self, n: int = 30) -> pd.DataFrame:
        rng = np.random.RandomState(42)
        tickers = [f"T{i:03d}" for i in range(n)]
        scores = rng.uniform(40, 80, n)
        df = pd.DataFrame({
            "composite_score": scores,
            "rank": range(1, n + 1),
        }, index=tickers)
        return df.sort_values("rank")

    def test_equal_weight_sum_to_one(self):
        """동일 비중 포트폴리오 가중치 합 = 1.0."""
        from src.portfolio.constructor import PortfolioConstructor
        import tempfile, yaml, os
        # 임시 config 생성
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.dump({"top_n": 10}, f)
            cfg_path = f.name
        try:
            pc = PortfolioConstructor(cfg_path)
            scored = self._scored_df(30)
            result = pc.equal_weight(scored)
            assert abs(result["weight"].sum() - 1.0) < 1e-10
            assert len(result) == 10
        finally:
            os.unlink(cfg_path)

    def test_score_weight_nan_scores(self):
        """NaN composite_score → 0으로 대체 후 가중치 합 = 1.0."""
        from src.portfolio.constructor import PortfolioConstructor
        import tempfile, yaml, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.dump({"top_n": 5}, f)
            cfg_path = f.name
        try:
            pc = PortfolioConstructor(cfg_path)
            scored = self._scored_df(10)
            scored.loc[scored.index[0], "composite_score"] = np.nan
            result = pc.score_weight(scored)
            assert abs(result["weight"].sum() - 1.0) < 1e-10
        finally:
            os.unlink(cfg_path)

    def test_conviction_weight_with_prices(self):
        """확신도 가중 포트폴리오 — 변동성 역수 반영."""
        from src.portfolio.constructor import PortfolioConstructor
        import tempfile, yaml, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.dump({"top_n": 5}, f)
            cfg_path = f.name
        try:
            pc = PortfolioConstructor(cfg_path)
            scored = self._scored_df(10)
            prices = _make_prices(scored.index.tolist(), days=60)
            result = pc.conviction_weight(scored, prices)
            assert abs(result["weight"].sum() - 1.0) < 1e-10
        finally:
            os.unlink(cfg_path)

    def test_apply_constraints_max_position(self):
        """개별 종목 비중 제한이 적용된다."""
        from src.portfolio.constructor import PortfolioConstructor
        import tempfile, yaml, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.dump({"top_n": 5}, f)
            cfg_path = f.name
        try:
            pc = PortfolioConstructor(cfg_path)
            portfolio = pd.DataFrame({
                "weight": [0.5, 0.2, 0.15, 0.1, 0.05],
                "composite_score": [80, 70, 60, 50, 40],
            }, index=["A", "B", "C", "D", "E"])
            result = pc.apply_constraints(portfolio, max_position=0.25)
            assert result["weight"].max() <= 0.25 + 1e-3  # 반복 수렴 정밀도 고려
            assert abs(result["weight"].sum() - 1.0) < 1e-3
        finally:
            os.unlink(cfg_path)

    def test_apply_constraints_sector_limit(self):
        """섹터 비중 제한이 적용된다."""
        from src.portfolio.constructor import PortfolioConstructor
        import tempfile, yaml, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.dump({"top_n": 10}, f)
            cfg_path = f.name
        try:
            pc = PortfolioConstructor(cfg_path)
            tickers = [f"T{i}" for i in range(10)]
            portfolio = pd.DataFrame({
                "weight": [0.1] * 10,
                "composite_score": range(10),
            }, index=tickers)
            # Tech이 60%→ 5개 섹터로 분산 (제약 가능한 구성)
            sectors = pd.Series(
                ["Tech"] * 6 + ["Health"] * 1 + ["Finance"] * 1 + ["Energy"] * 1 + ["Consumer"] * 1,
                index=tickers,
            )
            result = pc.apply_constraints(portfolio, max_position=1.0, max_sector_weight=0.40, sector_map=sectors)
            # Tech 섹터 비중이 40% 이하로 제한
            tech_weight = result.loc[sectors == "Tech", "weight"].sum()
            assert tech_weight <= 0.40 + 1e-3
            # 전체 비중 합 = 1.0
            assert abs(result["weight"].sum() - 1.0) < 1e-3
        finally:
            os.unlink(cfg_path)


# ── RiskManager 통합 ──────────────────────────────────────────────────


class TestRiskManagerIntegration:
    """analyze_portfolio_risk가 정상 RiskReport를 반환하는지 검증."""

    def test_basic_risk_report(self):
        """기본 리스크 분석 — 유효한 RiskReport 반환."""
        tickers = [f"T{i}" for i in range(10)]
        weights = pd.Series([0.1] * 10, index=tickers)
        prices = _make_prices(tickers, days=120)
        report = analyze_portfolio_risk(weights, prices)
        assert isinstance(report, RiskReport)
        assert report.portfolio_volatility >= 0
        assert 0 <= report.diversification_score <= 100

    def test_risk_report_with_sectors(self):
        """섹터 매핑 포함 리스크 분석."""
        tickers = [f"T{i}" for i in range(10)]
        weights = pd.Series([0.1] * 10, index=tickers)
        prices = _make_prices(tickers, days=120)
        sectors = pd.Series(["Tech"] * 6 + ["Health"] * 4, index=tickers)
        report = analyze_portfolio_risk(weights, prices, sector_map=sectors)
        # Tech이 60% → 25% 한도 위반
        assert len(report.sector_violations) > 0
        assert "Tech" in report.sector_violations[0]

    def test_risk_report_with_benchmark(self):
        """벤치마크 포함 시 베타 계산."""
        tickers = [f"T{i}" for i in range(10)]
        weights = pd.Series([0.1] * 10, index=tickers)
        prices = _make_prices(tickers, days=120)
        bench = prices.iloc[:, 0]  # 첫 종목을 벤치마크로
        report = analyze_portfolio_risk(weights, prices, benchmark_prices=bench)
        assert isinstance(report.portfolio_beta, float)

    def test_risk_report_single_ticker(self):
        """종목 1개 → 종목 수 부족 경고."""
        weights = pd.Series([1.0], index=["AAPL"])
        prices = _make_prices(["AAPL"], days=60)
        report = analyze_portfolio_risk(weights, prices)
        assert "종목 수 부족" in report.warnings

    def test_risk_report_empty_weights(self):
        """빈 가중치 → 부족 경고."""
        weights = pd.Series(dtype=float)
        prices = pd.DataFrame()
        report = analyze_portfolio_risk(weights, prices)
        assert "종목 수 부족" in report.warnings

    def test_risk_report_constant_price(self):
        """일정 가격 종목 → vol=0, 크래시 없음."""
        tickers = ["A", "B", "C"]
        weights = pd.Series([0.33, 0.33, 0.34], index=tickers)
        dates = pd.bdate_range("2025-01-01", periods=60)
        prices = pd.DataFrame({
            "A": [100.0] * 60,
            "B": [200.0] * 60,
            "C": np.linspace(100, 110, 60),
        }, index=dates)
        report = analyze_portfolio_risk(weights, prices)
        assert isinstance(report, RiskReport)

    def test_high_correlation_warning(self):
        """높은 상관관계 → 경고 발생."""
        tickers = ["A", "B", "C"]
        weights = pd.Series([0.33, 0.33, 0.34], index=tickers)
        dates = pd.bdate_range("2025-01-01", periods=120)
        rng = np.random.RandomState(42)
        base = rng.normal(0, 0.01, 120).cumsum() + 100
        # 거의 동일한 가격 움직임
        prices = pd.DataFrame({
            "A": base,
            "B": base + rng.normal(0, 0.001, 120),
            "C": base + rng.normal(0, 0.001, 120),
        }, index=dates)
        report = analyze_portfolio_risk(weights, prices, constraints={"max_correlation": 0.5})
        has_corr_warning = any("상관관계" in w for w in report.warnings)
        assert has_corr_warning


# ── 전체 파이프라인 흐름 ──────────────────────────────────────────────


class TestEndToEndScoringPipeline:
    """CompositeScorer → scored_df → RiskManager 전체 흐름."""

    def test_full_pipeline_no_crash(self):
        """30종목 합성 데이터로 전체 흐름이 크래시 없이 완료된다."""
        reg = _make_registry()
        scorer = CompositeScorer(reg)
        df = _make_factor_df(30)
        scored = scorer.score(df)

        tickers = scored.index.tolist()
        prices = _make_prices(tickers, days=120)

        # 상위 10종목 동일 비중
        top10 = scored.nsmallest(10, "rank")
        weights = pd.Series(0.1, index=top10.index)

        sectors = df.loc[top10.index, "sector"]
        report = analyze_portfolio_risk(weights, prices, sector_map=sectors)
        assert isinstance(report, RiskReport)
        assert report.portfolio_volatility > 0

    def test_pipeline_with_nan_heavy_data(self):
        """NaN이 많은 데이터에서도 파이프라인이 정상 동작."""
        reg = _make_registry()
        scorer = CompositeScorer(reg)
        df = _make_factor_df(20)
        # 50% NaN 주입
        rng = np.random.RandomState(99)
        mask = rng.random(df.shape) < 0.5
        for i, col in enumerate(["pe_ratio", "roe", "momentum_12m"]):
            df.loc[mask[:, i], col] = np.nan

        scored = scorer.score(df)
        assert "composite_score" in scored.columns
        # 일부는 NaN이 될 수 있지만 크래시는 없어야 함
        assert len(scored) == 20
