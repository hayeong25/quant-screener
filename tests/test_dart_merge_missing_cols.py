"""DART merge 함수에서 누락 컬럼 방어 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.fetcher_dart import merge_dart_fundamentals


class TestMergeDartMissingColumns:
    """fundamentals에 컬럼이 없어도 KeyError 없이 자동 생성."""

    def test_missing_roe_column_no_error(self):
        """returnOnEquity 컬럼 없어도 DART ROE 보완 성공."""
        fundamentals = pd.DataFrame(
            {"totalRevenue": [np.nan]},
            index=["005930.KS"],
        )
        dart_df = pd.DataFrame(
            {"net_income": [1e9], "total_equity": [1e10]},
            index=["005930.KS"],
        )
        result = merge_dart_fundamentals(fundamentals, dart_df)
        assert "returnOnEquity" in result.columns
        assert abs(result.loc["005930.KS", "returnOnEquity"] - 0.1) < 1e-6

    def test_all_columns_missing_no_error(self):
        """fundamentals에 최소 컬럼만 있어도 에러 없이 보완."""
        fundamentals = pd.DataFrame(
            {"dummy": [0]},
            index=["005930.KS"],
        )
        dart_df = pd.DataFrame({
            "revenue": [1e11],
            "net_income": [1e9],
            "total_equity": [5e10],
            "total_assets": [1e11],
            "operating_income": [2e9],
            "gross_profit": [3e10],
            "current_assets": [4e10],
            "current_liabilities": [2e10],
        }, index=["005930.KS"])
        result = merge_dart_fundamentals(fundamentals, dart_df)
        # 자동 생성된 컬럼 확인
        assert "totalRevenue" in result.columns
        assert "returnOnEquity" in result.columns
        assert "grossMargins" in result.columns
        assert "operatingMargins" in result.columns
        assert "currentRatio" in result.columns

    def test_empty_dart_returns_unchanged(self):
        """빈 DART → fundamentals 변경 없음."""
        fundamentals = pd.DataFrame({"totalRevenue": [100]}, index=["A"])
        result = merge_dart_fundamentals(fundamentals, pd.DataFrame())
        assert result.equals(fundamentals)

    def test_ticker_not_in_fundamentals_skipped(self):
        """DART에만 있는 티커 → 건너뜀."""
        fundamentals = pd.DataFrame({"totalRevenue": [100]}, index=["A"])
        dart_df = pd.DataFrame({"revenue": [200]}, index=["B"])
        result = merge_dart_fundamentals(fundamentals, dart_df)
        assert len(result) == 1
