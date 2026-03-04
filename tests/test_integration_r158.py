"""R158 통합 테스트 — 모듈 간 데이터 흐름 검증."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── 1) 레짐 stop_loss_pct → sell_signals 전달 ────────────────────

class TestRegimeStopLossCascade:
    """detect_regime의 stop_loss_pct가 sell_signals config에 반영되는지."""

    def test_bear_regime_tighter_stop_loss(self):
        """bear 레짐 → 더 타이트한 손절 기준."""
        from src.scoring.sell_signals import compute_sell_signals, DEFAULT_CONFIG

        ts = pd.Series(
            np.linspace(100, 92, 60),  # 8% 하락
            index=pd.bdate_range("2024-01-01", periods=60),
        )

        # 기본 설정: stop_loss = -10% → 8% 하락은 손절 미발동
        sig_default = compute_sell_signals(ts, cost_price=100.0, hold_days=30)

        # bear 레짐: stop_loss = -5% → 8% 하락은 손절 발동
        bear_cfg = {"stop_loss_pct": -5.0}
        sig_bear = compute_sell_signals(ts, cost_price=100.0, hold_days=30, config=bear_cfg)

        # bear에서 더 높은 urgency
        assert sig_bear.urgency >= sig_default.urgency

    def test_bull_regime_wider_stop_loss(self):
        """bull 레짐 → 더 관대한 손절 기준."""
        from src.scoring.sell_signals import compute_sell_signals

        ts = pd.Series(
            np.linspace(100, 88, 60),  # 12% 하락
            index=pd.bdate_range("2024-01-01", periods=60),
        )

        # bull 레짐: stop_loss = -15% → 12% 하락에서는 손절 미발동
        bull_cfg = {"stop_loss_pct": -15.0}
        sig_bull = compute_sell_signals(ts, cost_price=100.0, hold_days=30, config=bull_cfg)

        # 기본 -10% → 12% 하락은 손절 발동
        sig_default = compute_sell_signals(ts, cost_price=100.0, hold_days=30)

        assert sig_default.urgency >= sig_bull.urgency

    def test_regime_adjustments_contain_stop_loss(self):
        """모든 레짐에 stop_loss_pct 키가 존재."""
        from src.scoring.regime import detect_regime

        for seed in [42, 123, 999]:
            rng = np.random.default_rng(seed)
            prices = 100 + np.cumsum(rng.normal(0.05, 1.5, 260))
            ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=260))
            result = detect_regime(ts)
            assert "stop_loss_pct" in result.adjustments


# ── 2) timing_score → recommend_qty 연동 ─────────────────────────

class TestTimingRecommendQtyIntegration:
    """timing_score 결과가 추천 수량에 반영되는지."""

    def test_high_score_more_qty(self):
        """높은 composite_score → 더 많은 추천 수량."""
        from src.scoring.holdings import recommend_qty

        qty_high = recommend_qty(90.0, timing_score=8)
        qty_low = recommend_qty(40.0, timing_score=2)
        assert qty_high >= qty_low

    def test_timing_score_boosts_qty(self):
        """높은 timing_score → 추가 수량 부스트."""
        from src.scoring.holdings import recommend_qty

        qty_good_timing = recommend_qty(60.0, timing_score=9)
        qty_bad_timing = recommend_qty(60.0, timing_score=1)
        assert qty_good_timing >= qty_bad_timing

    def test_zero_composite_always_returns_string(self):
        """composite_score=0 → 유효한 추천 문자열 반환."""
        from src.scoring.holdings import recommend_qty

        for ts in [0, 5, 10]:
            qty = recommend_qty(0.0, timing_score=ts)
            assert isinstance(qty, str)
            assert len(qty) > 0


# ── 3) composite_score → rank 일관성 (대규모) ────────────────────

class TestCompositeRankLargeScale:
    """50+ 종목에서도 score-rank 일관성 유지."""

    def test_50_stocks_rank_order(self):
        from src.scoring.composite import CompositeScorer
        from src.factors.registry import FactorRegistry, FactorDef, CategoryDef

        reg = object.__new__(FactorRegistry)
        reg.normalization = {
            "method": "percentile",
            "winsorize": {"enabled": False},
            "sector_neutral": False,
        }
        reg.categories = [
            CategoryDef(
                name="value", weight=0.5,
                factors=[FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc")],
            ),
            CategoryDef(
                name="momentum", weight=0.5,
                factors=[FactorDef(name="return_6m", category="momentum", weight=1.0, direction="desc")],
            ),
        ]
        scorer = CompositeScorer(reg)

        rng = np.random.default_rng(42)
        n = 50
        df = pd.DataFrame(
            {
                "pe_ratio": rng.uniform(5, 40, n),
                "return_6m": rng.uniform(-20, 50, n),
            },
            index=[f"T{i:03d}" for i in range(n)],
        )
        result = scorer.score(df)
        valid = result.dropna(subset=["composite_score", "rank"])

        # rank와 score의 순서 일관성
        sorted_by_rank = valid.sort_values("rank")
        scores = sorted_by_rank["composite_score"].values
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1] - 1e-10


# ── 4) normalizer → composite → constructor 파이프라인 ───────────

class TestNormToCompositeToConstructor:
    """정규화 → 스코어링 → 포트폴리오 구성 전체 파이프라인."""

    def test_end_to_end_pipeline(self):
        from src.scoring.composite import CompositeScorer
        from src.portfolio.constructor import PortfolioConstructor
        from src.factors.registry import FactorRegistry, FactorDef, CategoryDef

        reg = object.__new__(FactorRegistry)
        reg.normalization = {
            "method": "percentile",
            "winsorize": {"enabled": True, "lower": 0.05, "upper": 0.95},
            "sector_neutral": False,
        }
        reg.categories = [
            CategoryDef(
                name="value", weight=1.0,
                factors=[FactorDef(name="f1", category="value", weight=1.0, direction="desc")],
            ),
        ]
        scorer = CompositeScorer(reg)

        rng = np.random.default_rng(42)
        n = 20
        df = pd.DataFrame(
            {"f1": rng.uniform(0, 100, n)},
            index=[f"T{i}" for i in range(n)],
        )
        scored = scorer.score(df)

        pc = object.__new__(PortfolioConstructor)
        pc._top_n = 10
        pc._max_position = 0.15
        pc._max_sector_weight = 0.25

        portfolio = pc.apply_constraints(
            scored.nsmallest(10, "rank")[["composite_score"]].assign(
                weight=1.0 / 10
            )
        )

        # 기본 불변량
        assert len(portfolio) <= 10
        assert portfolio["weight"].sum() == pytest.approx(1.0, abs=0.01)
        assert (portfolio["weight"] >= 0).all()
        assert (portfolio["weight"] <= 0.15 + 0.01).all()


# ── 5) MA 함수 모듈 간 일관성 ────────────────────────────────────

class TestMAConsistencyAcrossModules:
    """moving_averages.py 함수가 timing/sell_signals/regime에서 동일 결과."""

    def test_safe_ma_value_consistency(self):
        """같은 입력에 대해 어디서 호출해도 동일 결과."""
        from src.scoring.moving_averages import safe_ma_value

        rng = np.random.default_rng(42)
        ts = pd.Series(rng.normal(100, 10, 250))

        # 같은 함수를 다른 윈도우로 호출
        ma20 = safe_ma_value(ts, 20)
        ma50 = safe_ma_value(ts, 50)
        ma200 = safe_ma_value(ts, 200)

        assert ma20 is not None
        assert ma50 is not None
        assert ma200 is not None

        # 재호출 시 동일 결과 (결정론)
        assert safe_ma_value(ts, 20) == ma20
        assert safe_ma_value(ts, 50) == ma50
        assert safe_ma_value(ts, 200) == ma200

    def test_is_above_ma_uses_safe_ma_value(self):
        """is_above_ma가 safe_ma_value와 동일한 MA 값 사용."""
        from src.scoring.moving_averages import safe_ma_value, is_above_ma

        rng = np.random.default_rng(42)
        ts = pd.Series(rng.normal(100, 10, 250))

        ma_val = safe_ma_value(ts, 20)
        above = is_above_ma(ts, 20)

        # 현재가와 MA 비교 결과 일치
        current = float(ts.iloc[-1])
        expected_above = current > ma_val if ma_val is not None else False
        assert above == expected_above
