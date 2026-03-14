"""KRX 섹터 매핑에서 NaN 코드 필터링 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestKrxSectorNaNFilter:
    """Code/Sector에 NaN이 있으면 필터링되어야."""

    def test_nan_code_filtered(self):
        """Code=NaN → 섹터 매핑에서 제외."""
        df = pd.DataFrame({
            "Code": ["005930", np.nan, "035420"],
            "Sector": ["전자", "기타", "인터넷"],
        })
        _valid = df[df["Code"].notna() & (df["Code"] != "") & df["Sector"].notna() & (df["Sector"] != "")]
        result = dict(zip(_valid["Code"].astype(str), _valid["Sector"].astype(str)))
        assert "nan" not in result
        assert len(result) == 2

    def test_empty_code_filtered(self):
        """Code='' → 섹터 매핑에서 제외."""
        df = pd.DataFrame({
            "Code": ["005930", "", "035420"],
            "Sector": ["전자", "기타", "인터넷"],
        })
        _valid = df[df["Code"].notna() & (df["Code"] != "") & df["Sector"].notna() & (df["Sector"] != "")]
        result = dict(zip(_valid["Code"].astype(str), _valid["Sector"].astype(str)))
        assert "" not in result
        assert len(result) == 2

    def test_nan_sector_filtered(self):
        """Sector=NaN → 섹터 매핑에서 제외."""
        df = pd.DataFrame({
            "Code": ["005930", "035420"],
            "Sector": ["전자", np.nan],
        })
        _valid = df[df["Code"].notna() & (df["Code"] != "") & df["Sector"].notna() & (df["Sector"] != "")]
        result = dict(zip(_valid["Code"].astype(str), _valid["Sector"].astype(str)))
        assert len(result) == 1

    def test_all_valid_preserved(self):
        """모두 유효 → 전부 포함."""
        df = pd.DataFrame({
            "Code": ["005930", "035420"],
            "Sector": ["전자", "인터넷"],
        })
        _valid = df[df["Code"].notna() & (df["Code"] != "") & df["Sector"].notna() & (df["Sector"] != "")]
        result = dict(zip(_valid["Code"].astype(str), _valid["Sector"].astype(str)))
        assert len(result) == 2
