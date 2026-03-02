"""R79: 커버리지 갭 보강 — composite all-NaN, etf_qty, universe_cfg cache, risk edge."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ── composite.py: all-NaN category graceful handling ──
class TestCompositeAllNaNCategory:

    def _make_scorer(self, tmp_path, categories):
        cfg = {"categories": categories}
        p = tmp_path / "factors.yaml"
        p.write_text(yaml.dump(cfg), encoding="utf-8")
        from src.factors.registry import FactorRegistry
        from src.scoring.composite import CompositeScorer
        reg = FactorRegistry(str(p))
        return CompositeScorer(reg)

    def test_all_nan_single_category(self, tmp_path):
        """단일 카테고리 모든 팩터 NaN → rank bottom, 크래시 없음."""
        scorer = self._make_scorer(tmp_path, {
            "risk": {
                "weight": 1.0,
                "factors": [{"name": "beta", "weight": 1.0, "direction": "asc"}],
            },
        })
        df = pd.DataFrame({"beta": [np.nan, np.nan, np.nan]}, index=["A", "B", "C"])
        result = scorer.score(df)
        assert "composite_score" in result.columns
        assert "rank" in result.columns
        assert len(result) == 3

    def test_partial_nan_category_reweights(self, tmp_path):
        """2개 카테고리 중 1개 all-NaN → 나머지 카테고리만으로 점수 산출."""
        scorer = self._make_scorer(tmp_path, {
            "risk": {
                "weight": 0.5,
                "factors": [{"name": "beta", "weight": 1.0, "direction": "asc"}],
            },
            "quality": {
                "weight": 0.5,
                "factors": [{"name": "roe", "weight": 1.0, "direction": "desc"}],
            },
        })
        df = pd.DataFrame({
            "beta": [np.nan, np.nan, np.nan],
            "roe": [0.15, 0.20, 0.10],
        }, index=["A", "B", "C"])
        result = scorer.score(df)
        # quality만으로 랭킹 → 유효한 composite_score
        assert result["composite_score"].notna().all()
        # roe 높은 B가 1등
        assert result.loc["B", "rank"] == 1


# ── etf_scoring.py: compute_etf_qty 경계값 테스트 ──
class TestComputeEtfQty:

    def test_high_score_high_timing(self):
        from src.scoring.etf_scoring import compute_etf_qty
        assert compute_etf_qty(60, 3) == "5주"

    def test_medium_score_medium_timing(self):
        from src.scoring.etf_scoring import compute_etf_qty
        assert compute_etf_qty(40, 2) == "3주"

    def test_low_score_low_timing(self):
        from src.scoring.etf_scoring import compute_etf_qty
        assert compute_etf_qty(20, 1) == "-"

    def test_boundary_30_score(self):
        from src.scoring.etf_scoring import compute_etf_qty
        assert compute_etf_qty(30, 1) == "1주"

    def test_zero_everything(self):
        from src.scoring.etf_scoring import compute_etf_qty
        assert compute_etf_qty(0, 0) == "-"


# ── auto_screener.py: _load_universe_cfg 캐시 동작 ──
class TestUniverseCfgCache:

    def test_cache_returns_same_object(self, tmp_path):
        """동일 경로 2회 호출 시 캐시 적중 (같은 dict 반환)."""
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from auto_screener import _load_universe_cfg, _universe_cfg_cache
        _universe_cfg_cache.clear()

        p = tmp_path / "universe.yaml"
        p.write_text("scoring:\n  factor_weight: 0.5\n", encoding="utf-8")

        r1 = _load_universe_cfg(p)
        r2 = _load_universe_cfg(p)
        assert r1 is r2  # 같은 객체
        assert r1["scoring"]["factor_weight"] == 0.5
        _universe_cfg_cache.clear()

    def test_cache_fallback_on_missing_file(self, tmp_path):
        """존재하지 않는 파일 → 빈 dict 반환."""
        from auto_screener import _load_universe_cfg, _universe_cfg_cache
        _universe_cfg_cache.clear()

        result = _load_universe_cfg(tmp_path / "nonexistent.yaml")
        assert result == {}
        _universe_cfg_cache.clear()


# ── risk_manager.py: empty benchmark overlap ──
class TestRiskManagerBenchmarkEdge:

    def test_no_benchmark_overlap(self):
        """벤치마크 날짜가 포트폴리오와 전혀 겹치지 않으면 beta=0."""
        from src.portfolio.risk_manager import analyze_portfolio_risk

        dates_a = pd.bdate_range("2024-01-01", periods=60)
        dates_b = pd.bdate_range("2025-01-01", periods=60)

        prices = pd.DataFrame({
            "A": np.linspace(100, 110, 60),
            "B": np.linspace(80, 85, 60),
        }, index=dates_a)
        bench = pd.Series(np.linspace(400, 420, 60), index=dates_b)
        weights = pd.Series({"A": 0.6, "B": 0.4})

        report = analyze_portfolio_risk(weights, prices, benchmark_prices=bench)
        assert report.portfolio_beta == 0.0

    def test_empty_benchmark(self):
        """벤치마크 None이면 beta=0."""
        from src.portfolio.risk_manager import analyze_portfolio_risk

        dates = pd.bdate_range("2024-01-01", periods=60)
        prices = pd.DataFrame({
            "A": np.linspace(100, 110, 60),
            "B": np.linspace(80, 85, 60),
        }, index=dates)
        weights = pd.Series({"A": 0.6, "B": 0.4})

        report = analyze_portfolio_risk(weights, prices, benchmark_prices=None)
        assert report.portfolio_beta == 0.0


# ── sell_signals.py: 극단 시나리오 ──
class TestSellSignalsExtreme:

    def test_all_nan_except_last(self):
        """마지막 값만 유효하고 나머지 NaN → 데이터 부족으로 안전 반환."""
        from src.scoring.sell_signals import compute_sell_signals
        vals = [np.nan] * 49 + [100.0]
        ts = pd.Series(vals, index=pd.bdate_range("2024-01-01", periods=50))
        result = compute_sell_signals(ts, cost_price=90.0)
        assert result is not None
        assert result.action in ("보유", "주의 관찰", "일부 매도", "전량 매도")

    def test_massive_profit(self):
        """1000% 수익 → 목표 수익률 달성 시그널."""
        from src.scoring.sell_signals import compute_sell_signals
        ts = pd.Series(
            np.linspace(10, 100, 60),
            index=pd.bdate_range("2024-01-01", periods=60),
        )
        result = compute_sell_signals(ts, cost_price=10.0)
        assert "목표 수익률 달성" in " ".join(result.reasons)
        assert result.urgency >= 2
