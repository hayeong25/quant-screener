"""Normalizer 모듈 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.normalizer import Normalizer


class TestPercentileRankEdgeCases:
    """percentile_rank 엣지 케이스."""

    def test_all_identical_values(self):
        """동일 값 → 동일 퍼센타일."""
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        result = Normalizer.percentile_rank(s)
        # 모두 같은 순위
        assert result.nunique() == 1
        assert result.iloc[0] == pytest.approx(62.5)

    def test_all_nan(self):
        """전체 NaN → 전체 50.0 (일관성 있는 fallback)."""
        s = pd.Series([np.nan, np.nan, np.nan])
        result = Normalizer.percentile_rank(s)
        assert (result == 50.0).all()


class TestZscoreEdgeCases:
    """zscore 엣지 케이스."""

    def test_single_non_nan(self):
        """단일 유효값 → std=NaN → 전체 0.0."""
        s = pd.Series([np.nan, 5.0, np.nan])
        result = Normalizer.zscore(s)
        assert (result == 0.0).all()

    def test_all_identical(self):
        """동일 값 → std=0 → 전체 0.0."""
        s = pd.Series([3.0, 3.0, 3.0])
        result = Normalizer.zscore(s)
        assert (result == 0.0).all()


class TestNormalizeEdgeCases:
    """normalize 통합 엣지 케이스."""

    def test_all_nan_percentile(self):
        """전체 NaN + percentile → 전체 50.0."""
        norm = Normalizer()
        s = pd.Series([np.nan, np.nan, np.nan])
        result = norm.normalize(s, method="percentile")
        assert (result == 50.0).all()

    def test_all_nan_zscore(self):
        """전체 NaN + zscore → 전체 0.0."""
        norm = Normalizer()
        s = pd.Series([np.nan, np.nan, np.nan])
        result = norm.normalize(s, method="zscore")
        assert (result == 0.0).all()

    def test_all_nan_minmax(self):
        """전체 NaN + minmax → 전체 0.5."""
        norm = Normalizer()
        s = pd.Series([np.nan, np.nan])
        result = norm.normalize(s, method="minmax")
        assert (result == 0.5).all()

    def test_unknown_method_fallback(self):
        """잘못된 method → percentile fallback."""
        norm = Normalizer()
        s = pd.Series([10, 20, 30, 40, 50], dtype=float)
        result = norm.normalize(s, method="invalid_method")
        # percentile과 동일해야 함
        expected = norm.normalize(s, method="percentile")
        pd.testing.assert_series_equal(result, expected)

    def test_single_element(self):
        """단일 원소."""
        norm = Normalizer()
        s = pd.Series([42.0])
        # 크래시 없이 결과 반환
        result = norm.normalize(s, method="percentile")
        assert len(result) == 1
        assert pd.notna(result.iloc[0])


class TestAllNaNConsistency:
    """정규화 메서드 간 all-NaN 처리 일관성 검증."""

    def test_all_nan_returns_numeric_for_all_methods(self):
        """모든 정규화 방법이 all-NaN 입력에 대해 숫자 값을 반환해야 한다."""
        norm = Normalizer()
        s = pd.Series([np.nan, np.nan, np.nan])
        for method in ("zscore", "percentile", "minmax"):
            result = norm.normalize(s, method=method, winsorize=False)
            assert not result.isna().any(), f"{method}: all-NaN 입력에서 NaN 반환"

    def test_all_nan_fallback_values(self):
        """zscore→0.0, percentile→50.0, minmax→0.5."""
        s = pd.Series([np.nan, np.nan])
        assert (Normalizer.zscore(s) == 0.0).all()
        assert (Normalizer.percentile_rank(s) == 50.0).all()
        assert (Normalizer.minmax(s) == 0.5).all()
