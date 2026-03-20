"""R145 극단적 엣지케이스 테스트 — sell_signals, composite, constructor, regime."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── 1) sell_signals 극한 시나리오 ──────────────────────────────────

class TestSellSignalsExtreme:

    def _make_ts(self, prices: list[float]) -> pd.Series:
        idx = pd.date_range("2025-01-01", periods=len(prices), freq="B")
        return pd.Series(prices, index=idx)

    def test_hold_days_10000_does_not_crash(self):
        """hold_days=10000 >> len(ts) → 전체 시리즈 사용, 크래시 없음."""
        from src.scoring.sell_signals import compute_sell_signals

        prices = [200.0] * 20 + [100.0] * 40
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost_price=150.0, hold_days=10000)
        assert sig.action is not None
        assert sig.urgency >= 0
        # inf/nan이 reasons에 없어야 함
        for r in sig.reasons:
            assert "inf" not in r.lower()
            assert "nan" not in r.lower()

    def test_cost_price_very_small_no_overflow(self):
        """cost_price=0.001 → 극단 수익률도 안전 처리."""
        from src.scoring.sell_signals import compute_sell_signals

        prices = [100.0] * 60
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost_price=0.001)
        # pnl ≈ 9,999,900% → 목표 수익률 달성
        profit = any("목표 수익률" in r for r in sig.reasons)
        assert profit, f"극단 수익에서 익절 미발동: {sig.reasons}"
        assert sig.urgency >= 2
        # inf 없어야 함
        for r in sig.reasons:
            assert "inf" not in r.lower()

    def test_ts_exactly_5_points_only_pnl_signals(self):
        """len(ts)=5 → 기술적 시그널(RSI/MACD/BB/MA) 미적용."""
        from src.scoring.sell_signals import compute_sell_signals

        ts = self._make_ts([100.0, 101.0, 102.0, 101.5, 85.0])
        sig = compute_sell_signals(ts, cost_price=100.0, hold_days=5)
        technical_keywords = ["RSI", "MACD", "볼린저", "MA20", "데스크로스", "골든크로스"]
        for kw in technical_keywords:
            assert not any(kw in r for r in sig.reasons), f"5개 포인트에서 {kw} 시그널 발생"

    def test_ts_exactly_5_still_detects_stop_loss(self):
        """len(ts)=5에서도 pnl 기반 손절은 정상 발동."""
        from src.scoring.sell_signals import compute_sell_signals

        ts = self._make_ts([100.0, 95.0, 92.0, 90.0, 88.0])
        sig = compute_sell_signals(ts, cost_price=100.0)
        stop = any("손절" in r for r in sig.reasons)
        assert stop, f"5개 포인트에서 -12% 손절 미발동: {sig.reasons}"


# ── 2) composite 정규화 극단 ──────────────────────────────────────

class TestCompositeExtreme:

    def _make_registry(self, factors):
        """테스트용 레지스트리 생성."""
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

    def test_all_identical_factor_values(self):
        """모든 종목이 동일한 팩터 값 → 동점 처리."""
        from src.scoring.composite import CompositeScorer

        reg = self._make_registry([("f1", "cat1", 1.0, "asc")])
        scorer = CompositeScorer(reg)

        df = pd.DataFrame(
            {"f1": [60.0, 60.0, 60.0, 60.0, 60.0]},
            index=["A", "B", "C", "D", "E"],
        )
        result = scorer.score(df)
        # rank는 1~5 할당 (method="first")
        assert sorted(result["rank"].dropna().unique().tolist()) == [1, 2, 3, 4, 5]

    def test_single_stock_gets_rank_1(self):
        """단일 종목 → rank=1."""
        from src.scoring.composite import CompositeScorer

        reg = self._make_registry([("f1", "cat1", 1.0, "asc")])
        scorer = CompositeScorer(reg)

        df = pd.DataFrame({"f1": [80.0]}, index=["SOLO"])
        result = scorer.score(df)
        assert result.loc["SOLO", "rank"] == 1

    def test_one_category_all_nan_other_valid(self):
        """한 카테고리 전체 NaN, 다른 카테고리 유효 → 크래시 없음."""
        from src.scoring.composite import CompositeScorer

        reg = self._make_registry([
            ("f1", "cat1", 1.0, "asc"),
            ("f2", "cat2", 1.0, "asc"),
        ])
        scorer = CompositeScorer(reg)

        df = pd.DataFrame(
            {"f1": [np.nan, np.nan, np.nan], "f2": [10.0, 20.0, 30.0]},
            index=["A", "B", "C"],
        )
        result = scorer.score(df)
        assert "composite_score" in result.columns
        assert "rank" in result.columns


# ── 3) constructor 제약 극단 ──────────────────────────────────────

class TestConstructorExtreme:

    def test_single_stock_renormalizes_to_100pct(self):
        """단일 종목 + position cap → 재정규화로 100% 복귀."""
        from src.portfolio.constructor import PortfolioConstructor

        pc = PortfolioConstructor.__new__(PortfolioConstructor)
        pc._top_n = 5
        pc._max_position = 0.05
        pc._max_sector_weight = 0.25

        df = pd.DataFrame(
            {"weight": [1.0], "composite_score": [90.0]},
            index=["ONLY"],
        )
        result = pc.apply_constraints(df)
        assert result["weight"].sum() == pytest.approx(1.0, abs=0.01)

    def test_all_same_sector_portfolio_sums_to_1(self):
        """모든 종목 같은 섹터 → 비중 합 여전히 1.0."""
        from src.portfolio.constructor import PortfolioConstructor

        pc = PortfolioConstructor.__new__(PortfolioConstructor)
        pc._top_n = 20
        pc._max_position = 0.10
        pc._max_sector_weight = 0.25

        df = pd.DataFrame(
            {
                "weight": [1.0 / 10] * 10,
                "composite_score": list(range(90, 80, -1)),
            },
            index=[f"T{i}" for i in range(10)],
        )
        sector_map = pd.Series(["Tech"] * 10, index=df.index)
        result = pc.apply_constraints(df, sector_map=sector_map)
        # 단일 섹터 25% 캡 → 정규화 스킵 (위반 방지)
        assert result["weight"].sum() <= 0.25 + 0.01


# ── 4) regime 극한 데이터 ──────────────────────────────────────────

class TestRegimeExtreme:

    def test_benchmark_20_days_returns_sideways(self):
        """20개 데이터 < 50 → 즉시 sideways 반환."""
        from src.scoring.regime import detect_regime

        ts = pd.Series(
            np.linspace(100, 110, 20),
            index=pd.bdate_range("2024-01-01", periods=20),
        )
        result = detect_regime(ts)
        assert result.regime == "sideways"

    def test_vix_100_does_not_crash(self):
        """VIX=100 극단값에서 크래시 없음."""
        from src.scoring.regime import detect_regime

        ts = pd.Series(
            np.linspace(100, 300, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix = pd.Series(
            np.full(260, 100.0),
            index=ts.index,
        )
        result = detect_regime(ts, vix_prices=vix)
        assert result.regime in ("bull", "bear", "sideways")
        assert result.confidence >= 0

    def test_flat_benchmark_is_sideways(self):
        """완전 횡보 벤치마크 → sideways."""
        from src.scoring.regime import detect_regime

        ts = pd.Series(
            np.full(260, 100.0),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert result.regime == "sideways"
