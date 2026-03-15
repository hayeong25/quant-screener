"""apply_constraints 포트폴리오 제약 조건 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tempfile
import os
import yaml

from src.portfolio.constructor import PortfolioConstructor


def _make_constructor(top_n: int = 10) -> PortfolioConstructor:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.dump({"top_n": top_n}, f)
        path = f.name
    try:
        return PortfolioConstructor(config_path=path)
    finally:
        os.unlink(path)


def _make_portfolio(tickers: list[str], weights: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"weight": weights, "composite_score": 50.0}, index=tickers)


class TestPositionLimit:
    """개별 종목 비중 제한."""

    def test_clips_over_max(self):
        """max_position 초과 종목 비중이 잘림."""
        pc = _make_constructor()
        pf = _make_portfolio(["A", "B", "C"], [0.6, 0.3, 0.1])
        result = pc.apply_constraints(pf, max_position=0.5)
        assert result["weight"].max() <= 0.5 + 1e-3  # 반복 수렴 허용 오차

    def test_weights_sum_to_one(self):
        """제약 적용 후 비중 합 = 1."""
        pc = _make_constructor()
        pf = _make_portfolio(["A", "B", "C", "D"], [0.7, 0.1, 0.1, 0.1])
        result = pc.apply_constraints(pf, max_position=0.3)
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_no_change_when_within_limits(self):
        """이미 제한 내면 비중 변동 없음."""
        pc = _make_constructor()
        pf = _make_portfolio(["A", "B", "C", "D"], [0.25, 0.25, 0.25, 0.25])
        result = pc.apply_constraints(pf, max_position=0.3)
        for w in result["weight"]:
            assert abs(w - 0.25) < 1e-6


class TestSectorLimit:
    """섹터 비중 제한."""

    def test_sector_cap(self):
        """단일 섹터 비중이 max_sector_weight 이하로 제한됨."""
        pc = _make_constructor()
        tickers = ["T1", "T2", "T3", "T4"]
        pf = _make_portfolio(tickers, [0.4, 0.3, 0.2, 0.1])
        sectors = pd.Series(["Tech", "Tech", "Health", "Health"], index=tickers)
        result = pc.apply_constraints(pf, max_position=0.5, max_sector_weight=0.5, sector_map=sectors)
        tech_weight = result.loc[["T1", "T2"], "weight"].sum()
        assert tech_weight <= 0.5 + 1e-6

    def test_sector_redistribution(self):
        """초과 섹터에서 비중이 줄고 미달 섹터 비중이 늘어남."""
        pc = _make_constructor()
        tickers = ["A", "B", "C", "D", "E", "F"]
        pf = _make_portfolio(tickers, [0.3, 0.3, 0.15, 0.1, 0.1, 0.05])
        sectors = pd.Series(["Tech", "Tech", "Health", "Health", "Finance", "Finance"], index=tickers)
        original_tech = pf.loc[["A", "B"], "weight"].sum()  # 0.6
        result = pc.apply_constraints(pf, max_position=0.3, max_sector_weight=0.4, sector_map=sectors)
        # Tech 섹터 비중이 줄어들어야 함
        tech_w = result.loc[["A", "B"], "weight"].sum()
        assert tech_w < original_tech
        # 전체 합 1
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_no_sector_map(self):
        """sector_map=None이면 섹터 제한 건너뜀."""
        pc = _make_constructor()
        pf = _make_portfolio(["A", "B"], [0.7, 0.3])
        result = pc.apply_constraints(pf, max_position=0.5, sector_map=None)
        assert abs(result["weight"].sum() - 1.0) < 1e-6


class TestEdgeCases:
    """엣지 케이스."""

    def test_empty_portfolio(self):
        pc = _make_constructor()
        pf = pd.DataFrame({"weight": pd.Series(dtype=float), "composite_score": pd.Series(dtype=float)})
        result = pc.apply_constraints(pf)
        assert result.empty

    def test_single_stock(self):
        """종목 1개면 비중 100%."""
        pc = _make_constructor()
        pf = _make_portfolio(["ONLY"], [1.0])
        result = pc.apply_constraints(pf, max_position=0.05)
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_zero_weights(self):
        """모든 비중 0이면 equal weight."""
        pc = _make_constructor()
        pf = _make_portfolio(["A", "B", "C"], [0, 0, 0])
        result = pc.apply_constraints(pf)
        for w in result["weight"]:
            assert abs(w - 1/3) < 0.01
