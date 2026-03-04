"""R150 불변량 테스트 — 핵심 비즈니스 로직의 수학적 보장."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── 1) Composite score-rank 완전 일관성 ──────────────────────────

class TestCompositeScoreRankConsistency:
    """score 내림차순과 rank 오름차순의 완전 일치."""

    def _make_registry(self, factors):
        from src.factors.registry import FactorRegistry, FactorDef, CategoryDef

        cats: dict[str, list] = {}
        for name, cat, weight, direction in factors:
            fd = FactorDef(name=name, category=cat, weight=weight, direction=direction)
            cats.setdefault(cat, []).append(fd)
        reg = object.__new__(FactorRegistry)
        reg.normalization = {
            "method": "percentile",
            "winsorize": {"enabled": False},
            "sector_neutral": False,
        }
        reg.categories = [
            CategoryDef(name=cn, weight=1.0 / len(cats), factors=fds)
            for cn, fds in cats.items()
        ]
        return reg

    @pytest.mark.parametrize("seed", [42, 123, 999])
    def test_rank_order_matches_score_order(self, seed):
        """rank[i] < rank[j] → score[i] >= score[j] (NaN 제외)."""
        from src.scoring.composite import CompositeScorer

        rng = np.random.default_rng(seed)
        reg = self._make_registry([
            ("f1", "cat1", 0.5, "desc"),
            ("f2", "cat1", 0.5, "asc"),
        ])
        scorer = CompositeScorer(reg)

        n = 20
        df = pd.DataFrame(
            {"f1": rng.uniform(0, 100, n), "f2": rng.uniform(0, 100, n)},
            index=[f"T{i}" for i in range(n)],
        )
        result = scorer.score(df)
        valid = result.dropna(subset=["composite_score", "rank"])

        # rank 오름차순으로 정렬 → score는 내림차순이어야 함
        sorted_by_rank = valid.sort_values("rank")
        scores = sorted_by_rank["composite_score"].values
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], (
                f"rank={sorted_by_rank['rank'].iloc[i]} score={scores[i]} > "
                f"rank={sorted_by_rank['rank'].iloc[i+1]} score={scores[i+1]}"
            )


# ── 2) Normalizer 결정론 + 순서 보존 ─────────────────────────────

class TestNormalizerInvariants:
    """정규화의 결정론과 순서 보존."""

    def test_percentile_deterministic(self):
        """동일 입력 → 동일 출력."""
        from src.scoring.normalizer import Normalizer

        norm = Normalizer()
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        r1 = norm.normalize(s, method="percentile", winsorize=False)
        r2 = norm.normalize(s, method="percentile", winsorize=False)
        pd.testing.assert_series_equal(r1, r2)

    def test_zscore_deterministic(self):
        from src.scoring.normalizer import Normalizer

        norm = Normalizer()
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        r1 = norm.normalize(s, method="zscore", winsorize=False)
        r2 = norm.normalize(s, method="zscore", winsorize=False)
        pd.testing.assert_series_equal(r1, r2)

    @pytest.mark.parametrize("method", ["percentile", "minmax", "zscore"])
    def test_order_preservation(self, method):
        """a > b → normalized(a) >= normalized(b)."""
        from src.scoring.normalizer import Normalizer

        norm = Normalizer()
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = norm.normalize(s, method=method, winsorize=False)

        for i in range(len(result) - 1):
            assert result.iloc[i] <= result.iloc[i + 1], (
                f"{method}: order not preserved at index {i}"
            )


# ── 3) Regime 범위 불변량 ─────────────────────────────────────────

class TestRegimeInvariants:
    """레짐 결과의 범위 보장."""

    VALID_REGIMES = {"bull", "bear", "sideways"}
    REQUIRED_ADJ_KEYS = {
        "momentum_boost", "risk_weight", "cash_ratio",
        "top_n_multiplier", "stop_loss_pct",
    }

    @pytest.mark.parametrize("seed", [42, 123, 999])
    def test_regime_in_valid_set(self, seed):
        from src.scoring.regime import detect_regime

        rng = np.random.default_rng(seed)
        prices = 100 + np.cumsum(rng.normal(0.05, 1.5, 260))
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=260))
        result = detect_regime(ts)

        assert result.regime in self.VALID_REGIMES
        assert 0.0 <= result.confidence <= 1.0
        assert self.REQUIRED_ADJ_KEYS <= set(result.adjustments.keys())

    def test_short_series_sideways(self):
        """50 미만 데이터 → sideways."""
        from src.scoring.regime import detect_regime

        ts = pd.Series(
            np.linspace(100, 120, 30),
            index=pd.bdate_range("2024-01-01", periods=30),
        )
        result = detect_regime(ts)
        assert result.regime == "sideways"
        assert result.confidence >= 0


# ── 4) Rebalancer turnover 범위 + 0-sum ───────────────────────────

class TestRebalancerInvariants:
    """리밸런서 회전율 및 비중 변화 보존."""

    @pytest.mark.parametrize("seed", [42, 123])
    def test_turnover_in_0_1(self, seed):
        from src.portfolio.rebalancer import Rebalancer

        rng = np.random.default_rng(seed)
        reb = Rebalancer()

        n = 10
        tickers = [f"T{i}" for i in range(n)]
        w1 = rng.dirichlet(np.ones(n))
        w2 = rng.dirichlet(np.ones(n))
        current = pd.DataFrame({"weight": w1}, index=tickers)
        target = pd.DataFrame({"weight": w2}, index=tickers)

        turnover = reb.estimate_turnover(current, target)
        assert 0.0 <= turnover <= 1.0

    def test_buy_sell_weight_balance(self):
        """BUY 비중 합 == SELL 비중 합 (threshold=0)."""
        from src.portfolio.rebalancer import Rebalancer

        reb = Rebalancer()
        current = pd.DataFrame({"weight": [0.3, 0.3, 0.4]}, index=["A", "B", "C"])
        target = pd.DataFrame({"weight": [0.5, 0.2, 0.3]}, index=["B", "C", "D"])

        orders = reb.compute_orders(current, target, min_trade_threshold=0.0)
        buy_total = sum(o.weight_change for o in orders if o.action == "BUY")
        sell_total = sum(o.weight_change for o in orders if o.action == "SELL")
        assert buy_total == pytest.approx(sell_total, abs=1e-10)


# ── 5) Growth CAGR 부호 일관성 ────────────────────────────────────

class TestGrowthCAGRInvariants:
    """CAGR 부호와 입력의 관계."""

    def test_positive_growth_positive_cagr(self):
        from src.factors.growth import GrowthFactors

        start = pd.Series([100.0, 200.0, 50.0])
        end = pd.Series([200.0, 400.0, 100.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert (result.dropna() > 0).all()

    def test_negative_growth_negative_cagr(self):
        from src.factors.growth import GrowthFactors

        start = pd.Series([200.0, 400.0, 100.0])
        end = pd.Series([100.0, 200.0, 50.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert (result.dropna() < 0).all()

    def test_zero_years_returns_nan(self):
        from src.factors.growth import GrowthFactors

        start = pd.Series([100.0])
        end = pd.Series([200.0])
        result = GrowthFactors.cagr(start, end, years=0)
        assert result.isna().all()

    def test_negative_start_returns_nan(self):
        from src.factors.growth import GrowthFactors

        start = pd.Series([-100.0, 0.0])
        end = pd.Series([200.0, 200.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert result.isna().all()
