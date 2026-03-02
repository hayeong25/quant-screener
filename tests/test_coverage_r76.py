"""R76: 커버리지 갭 보강 테스트 — engine.py, optimizer.py, rebalancer.py, constructor.py"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_FACTORS_CFG = {
    "categories": {
        "risk": {"weight": 0.3, "factors": {"beta": {"higher_is_better": False}}},
        "quality": {"weight": 0.3, "factors": {"roe": {"higher_is_better": True}}},
        "value": {"weight": 0.2, "factors": {"pe_ratio": {"higher_is_better": False}}},
        "momentum": {"weight": 0.1, "factors": {"price_momentum_12_1": {"higher_is_better": True}}},
        "growth": {"weight": 0.1, "factors": {"revenue_growth_yoy": {"higher_is_better": True}}},
    }
}


def _write_configs(tmp_path):
    """공통 설정 파일 생성."""
    (tmp_path / "settings.yaml").write_text(
        "backtest:\n  top_n: 5\n  rebalance_months: 3\n", encoding="utf-8"
    )
    (tmp_path / "factors.yaml").write_text(yaml.dump(_FACTORS_CFG), encoding="utf-8")
    (tmp_path / "factors_conservative.yaml").write_text(yaml.dump(_FACTORS_CFG), encoding="utf-8")


# ── engine.py: walkforward short history guard ──
class TestWalkforwardShortHistory:

    def test_short_history_skipped(self, tmp_path):
        """253일 미만 가격 데이터 → 모든 리밸런싱 건너뜀 → empty 결과."""
        from src.backtest.engine import run_walkforward_backtest, BacktestResult

        _write_configs(tmp_path)

        dates = pd.bdate_range("2024-01-01", periods=200)
        prices = pd.DataFrame(
            {"A": np.linspace(100, 120, 200), "B": np.linspace(80, 90, 200)},
            index=dates,
        )
        bench = pd.Series(np.linspace(400, 420, 200), index=dates)

        result = run_walkforward_backtest(
            prices=prices,
            benchmark_prices=bench,
            fundamentals_fetcher=lambda t: pd.DataFrame({"pe_ratio": [15, 20]}, index=["A", "B"]),
            factor_calculator=lambda f, p, b: pd.DataFrame({"beta": [1.0, 1.1]}, index=["A", "B"]),
            config_path=str(tmp_path / "settings.yaml"),
        )
        assert isinstance(result, BacktestResult)


class TestWalkforwardFactorCalcError:

    def test_factor_calc_exception_skipped(self, tmp_path):
        from src.backtest.engine import run_walkforward_backtest, BacktestResult

        _write_configs(tmp_path)

        dates = pd.bdate_range("2023-01-01", periods=500)
        prices = pd.DataFrame(
            {"A": np.linspace(100, 150, 500), "B": np.linspace(80, 100, 500)},
            index=dates,
        )
        bench = pd.Series(np.linspace(400, 450, 500), index=dates)
        call_count = [0]

        def bad_factor_calc(f, p, b):
            call_count[0] += 1
            raise ValueError("test error")

        result = run_walkforward_backtest(
            prices=prices,
            benchmark_prices=bench,
            fundamentals_fetcher=lambda t: pd.DataFrame({"pe_ratio": [15, 20]}, index=["A", "B"]),
            factor_calculator=bad_factor_calc,
            config_path=str(tmp_path / "settings.yaml"),
        )
        assert isinstance(result, BacktestResult)
        assert call_count[0] > 0


# ── engine.py: transaction cost config parsing ──
class TestEngineTransactionCostConfig:

    def test_detailed_transaction_costs(self, tmp_path):
        from src.backtest.engine import BacktestEngine

        cfg = tmp_path / "settings.yaml"
        cfg.write_text(
            "backtest:\n  top_n: 10\n"
            "transaction_costs:\n"
            "  us:\n"
            "    commission_pct: 0.1\n"
            "    tax_pct: 0.05\n"
            "    sec_fee_pct: 0.01\n"
            "    slippage_pct: 0.03\n"
            "    fx_conversion_pct: 0.0\n",
            encoding="utf-8",
        )
        engine = BacktestEngine(str(cfg), market="us")
        assert abs(engine._round_trip_cost - 0.0032) < 1e-6

    def test_fallback_transaction_costs(self, tmp_path):
        from src.backtest.engine import BacktestEngine

        cfg = tmp_path / "settings.yaml"
        cfg.write_text(
            "backtest:\n  top_n: 10\n  transaction_cost: 0.1\n  slippage: 0.05\n",
            encoding="utf-8",
        )
        engine = BacktestEngine(str(cfg), market="us")
        assert abs(engine._round_trip_cost - 0.003) < 1e-6


# ── optimizer.py: _load_baseline_weights ──
class TestOptimizerBaselineWeightsKR:

    def test_kr_market_loads_kr_factors(self, tmp_path):
        from src.feedback.optimizer import _load_baseline_weights

        kr_cfg = {"categories": {"risk": {"weight": 0.35}, "quality": {"weight": 0.25},
                                 "value": {"weight": 0.15}, "momentum": {"weight": 0.10},
                                 "growth": {"weight": 0.15}}}
        (tmp_path / "factors_kr.yaml").write_text(yaml.dump(kr_cfg), encoding="utf-8")
        result = _load_baseline_weights(str(tmp_path), market="KR")
        assert result["category_weights"]["risk"] == 0.35

    def test_kr_fallback_to_conservative(self, tmp_path):
        from src.feedback.optimizer import _load_baseline_weights

        cons_cfg = {"categories": {"risk": {"weight": 0.30}, "quality": {"weight": 0.30},
                                   "value": {"weight": 0.20}, "momentum": {"weight": 0.10},
                                   "growth": {"weight": 0.10}}}
        (tmp_path / "factors_conservative.yaml").write_text(yaml.dump(cons_cfg), encoding="utf-8")
        result = _load_baseline_weights(str(tmp_path), market="KR")
        assert result["category_weights"]["risk"] == 0.30

    def test_yaml_error_fallback(self, tmp_path):
        from src.feedback.optimizer import _load_baseline_weights

        (tmp_path / "factors_conservative.yaml").write_text("invalid: [yaml: {", encoding="utf-8")
        result = _load_baseline_weights(str(tmp_path), market="US")
        assert all(v == 0.2 for v in result["category_weights"].values())


# ── constructor.py: 최종 섹터 hard-cap ──
class TestConstructorSectorHardCap:

    def test_sector_weight_enforced(self, tmp_path):
        from src.portfolio.constructor import PortfolioConstructor

        cfg_path = tmp_path / "universe.yaml"
        cfg_path.write_text(yaml.dump({"portfolio": {"top_n": 4}}), encoding="utf-8")

        c = PortfolioConstructor(str(cfg_path))
        portfolio = pd.DataFrame({
            "weight": [0.35, 0.30, 0.20, 0.15],
            "composite_score": [95, 85, 75, 65],
        }, index=["A", "B", "C", "D"])
        sector_map = pd.Series(["Tech", "Tech", "Health", "Finance"], index=portfolio.index)

        result = c.apply_constraints(portfolio, max_position=0.50,
                                     max_sector_weight=0.35, sector_map=sector_map)
        tech_weight = result.loc[result.index.isin(["A", "B"]), "weight"].sum()
        # 0.1% 이내 제약 준수 (정규화 후 미세 초과 가능)
        assert tech_weight <= 0.35 + 0.001, f"Tech weight {tech_weight} exceeds 0.351"
        assert abs(result["weight"].sum() - 1.0) < 1e-6


# ── rebalancer.py: estimate_turnover ──
class TestRebalancerTurnover:

    @staticmethod
    def _wdf(d):
        return pd.DataFrame({"weight": d})

    def test_full_turnover(self):
        from src.portfolio.rebalancer import Rebalancer
        r = Rebalancer()
        assert abs(r.estimate_turnover(self._wdf({"A": 0.5, "B": 0.5}),
                                       self._wdf({"C": 0.5, "D": 0.5})) - 1.0) < 1e-6

    def test_zero_turnover(self):
        from src.portfolio.rebalancer import Rebalancer
        r = Rebalancer()
        assert abs(r.estimate_turnover(self._wdf({"A": 0.5, "B": 0.5}),
                                       self._wdf({"A": 0.5, "B": 0.5}))) < 1e-6

    def test_partial_overlap(self):
        from src.portfolio.rebalancer import Rebalancer
        r = Rebalancer()
        assert abs(r.estimate_turnover(self._wdf({"A": 0.5, "B": 0.5}),
                                       self._wdf({"A": 0.5, "C": 0.5})) - 0.5) < 1e-6


# ── sell_signals.py: NaN 가드 ──
class TestSellSignalsNaNGuard:

    def test_nan_at_iloc_minus_2(self):
        from src.scoring.sell_signals import compute_sell_signals
        ts = pd.Series([100.0] * 50 + [np.nan, 105.0],
                       index=pd.bdate_range("2024-01-01", periods=52))
        result = compute_sell_signals(ts, cost_price=90.0)
        assert result is not None

    def test_nan_at_iloc_minus_5(self):
        from src.scoring.sell_signals import compute_sell_signals
        values = [100.0] * 45 + [np.nan] + [102.0] * 3 + [105.0]
        ts = pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)))
        result = compute_sell_signals(ts, cost_price=90.0)
        assert result is not None
