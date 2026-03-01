"""R58: fetcher_dart asset_turnover NaN 방어 + registry None 카테고리 방어."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_fund(tickers):
    """merge_dart_fundamentals 테스트용 fundamentals DataFrame."""
    cols = [
        "totalRevenue", "netIncomeToCommon", "returnOnEquity", "returnOnAssets",
        "grossMargins", "operatingMargins", "debtToEquity", "currentRatio",
        "fs_ebit", "fs_invested_capital", "fs_revenue_latest",
        "fs_revenue_3y_ago", "fs_cagr_years", "fs_asset_turnover",
        "fs_asset_turnover_prev", "sharesOutstanding", "fs_shares_prev",
    ]
    df = pd.DataFrame(np.nan, index=tickers, columns=cols)
    df.index.name = "ticker"
    return df


# ── fetcher_dart asset_turnover NaN 방어 ──────────────────────────────


class TestDartAssetTurnoverNaN:
    """revenue가 None/NaN이면 fs_asset_turnover가 NaN 유지되어야 한다."""

    def test_revenue_none_keeps_nan(self):
        """revenue=None일 때 fs_asset_turnover가 0이 아니라 NaN."""
        from src.data.fetcher_dart import merge_dart_fundamentals

        fund = _make_fund(["005930.KS"])
        dart_df = pd.DataFrame(
            {
                "total_assets": [100_000.0],
                "total_assets_prev": [90_000.0],
                "total_equity": [60_000.0],
                "net_income": [10_000.0],
                "revenue": [None],
                "revenue_prev": [None],
                "gross_profit": [None],
                "operating_income": [5_000.0],
                "operating_income_prev": [4_000.0],
            },
            index=pd.Index(["005930.KS"], name="ticker"),
        )

        result = merge_dart_fundamentals(fund, dart_df)
        assert pd.isna(result.loc["005930.KS", "fs_asset_turnover"]), \
            f"Expected NaN but got {result.loc['005930.KS', 'fs_asset_turnover']}"
        assert pd.isna(result.loc["005930.KS", "fs_asset_turnover_prev"]), \
            f"Expected NaN but got {result.loc['005930.KS', 'fs_asset_turnover_prev']}"

    def test_revenue_present_computes_turnover(self):
        """revenue 존재 시 정상 계산."""
        from src.data.fetcher_dart import merge_dart_fundamentals

        fund = _make_fund(["005930.KS"])
        dart_df = pd.DataFrame(
            {
                "total_assets": [100_000.0],
                "total_assets_prev": [90_000.0],
                "total_equity": [60_000.0],
                "net_income": [10_000.0],
                "revenue": [50_000.0],
                "revenue_prev": [45_000.0],
                "gross_profit": [20_000.0],
                "operating_income": [5_000.0],
                "operating_income_prev": [4_000.0],
            },
            index=pd.Index(["005930.KS"], name="ticker"),
        )

        result = merge_dart_fundamentals(fund, dart_df)
        assert abs(result.loc["005930.KS", "fs_asset_turnover"] - 0.5) < 1e-6
        assert abs(result.loc["005930.KS", "fs_asset_turnover_prev"] - 0.5) < 1e-6


# ── registry None 카테고리 방어 ────────────────────────────────────────


class TestRegistryNoneCategory:
    """factors.yaml에서 카테고리 값이 None인 경우 크래시하지 않아야 한다."""

    def test_none_category_value(self, tmp_path):
        """카테고리 값이 None이면 빈 카테고리로 처리."""
        from src.factors.registry import FactorRegistry

        yaml_content = """
normalization:
  method: percentile
categories:
  value:
    weight: 0.5
    factors:
      - name: pe_ratio
        weight: 1.0
        direction: asc
  empty_cat:
"""
        cfg = tmp_path / "factors_test.yaml"
        cfg.write_text(yaml_content, encoding="utf-8")

        registry = FactorRegistry(str(cfg))
        assert len(registry.categories) == 2
        empty_cat = registry.get_category("empty_cat")
        assert empty_cat is not None
        assert len(empty_cat.factors) == 0
