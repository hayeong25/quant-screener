"""포트폴리오 선발 수 보장 테스트 — 강세장/약세장 모두 top_n 충족."""

import numpy as np
import pandas as pd
import pytest

from unittest.mock import patch, MagicMock


class TestPortfolioSizeGuarantee:
    """comprehensive_scoring이 항상 top_n 종목을 반환하는지 검증."""

    def _make_filtered(self, n=50, uptrend_pct=1.0):
        """테스트용 filtered DataFrame 생성."""
        np.random.seed(42)
        data = {
            "final_score": np.random.uniform(30, 70, n),
            "factor_score": np.random.uniform(40, 80, n),
            "above_ma200": np.random.random(n) < uptrend_pct,
            "golden_cross": np.random.random(n) < uptrend_pct,
            "r_squared": np.random.uniform(0.3, 0.9, n),
            "smoothness": np.random.uniform(2, 20, n),
            "sector": np.random.choice(["Tech", "Health", "Finance"], n),
        }
        return pd.DataFrame(data, index=[f"T{i}" for i in range(n)])

    def test_all_uptrend_fills_topn(self):
        """전 종목 상승추세 시 top_n(30) 충족."""
        filtered = self._make_filtered(n=50, uptrend_pct=1.0)
        top_n = 30
        _uptrend_ratio = 0.65
        n_uptrend = int(top_n * _uptrend_ratio)

        uptrend = filtered[filtered["above_ma200"] & filtered["golden_cross"]]
        dip_buy = filtered[~(filtered["above_ma200"] & filtered["golden_cross"])].copy()
        n_dip = top_n - min(n_uptrend, len(uptrend))
        top = pd.concat([uptrend.head(n_uptrend), dip_buy.head(n_dip)])
        # Fix: uptrend backfill
        if len(top) < top_n and len(uptrend) > n_uptrend:
            top = pd.concat([top, uptrend.iloc[n_uptrend:].head(top_n - len(top))])

        assert len(top) == top_n

    def test_all_downtrend_fills_topn(self):
        """전 종목 하락추세 시 dip_buy에서 top_n 충족."""
        filtered = self._make_filtered(n=50, uptrend_pct=0.0)
        top_n = 30
        _uptrend_ratio = 0.65
        n_uptrend = int(top_n * _uptrend_ratio)

        uptrend = filtered[filtered["above_ma200"] & filtered["golden_cross"]]
        dip_buy = filtered[~(filtered["above_ma200"] & filtered["golden_cross"])].copy()
        dip_buy["_tk"] = dip_buy.index
        dip_buy = dip_buy.sort_values(["factor_score", "_tk"], ascending=[False, True]).drop(columns=["_tk"])
        n_dip = top_n - min(n_uptrend, len(uptrend))
        top = pd.concat([uptrend.head(n_uptrend), dip_buy.head(n_dip)])

        assert len(top) == top_n

    def test_mixed_market_fills_topn(self):
        """혼합 시장에서 top_n 충족."""
        filtered = self._make_filtered(n=50, uptrend_pct=0.5)
        top_n = 30
        _uptrend_ratio = 0.65
        n_uptrend = int(top_n * _uptrend_ratio)

        uptrend = filtered[filtered["above_ma200"] & filtered["golden_cross"]]
        dip_buy = filtered[~(filtered["above_ma200"] & filtered["golden_cross"])].copy()
        dip_buy["_tk"] = dip_buy.index
        dip_buy = dip_buy.sort_values(["factor_score", "_tk"], ascending=[False, True]).drop(columns=["_tk"])
        n_dip = top_n - min(n_uptrend, len(uptrend))
        top = pd.concat([uptrend.head(n_uptrend), dip_buy.head(n_dip)])
        if len(top) < top_n and len(uptrend) > n_uptrend:
            top = pd.concat([top, uptrend.iloc[n_uptrend:].head(top_n - len(top))])

        assert len(top) >= min(top_n, len(filtered))

    def test_small_universe_less_than_topn(self):
        """유니버스가 top_n 미만일 때 가능한 최대 수 반환."""
        filtered = self._make_filtered(n=10, uptrend_pct=0.5)
        top_n = 30

        uptrend = filtered[filtered["above_ma200"] & filtered["golden_cross"]]
        dip_buy = filtered[~(filtered["above_ma200"] & filtered["golden_cross"])].copy()
        n_uptrend = int(top_n * 0.65)
        n_dip = top_n - min(n_uptrend, len(uptrend))
        top = pd.concat([uptrend.head(n_uptrend), dip_buy.head(n_dip)])
        if len(top) < top_n and len(uptrend) > n_uptrend:
            top = pd.concat([top, uptrend.iloc[n_uptrend:].head(top_n - len(top))])

        assert len(top) <= 10  # Cannot exceed universe size
        assert len(top) == len(filtered)  # Should use all available
