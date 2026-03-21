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


class TestInfHandling:
    """R116: inf/-inf 입력 처리 — winsorize quantile 오작동 방어."""

    def test_winsorize_inf_becomes_nan(self):
        """inf가 포함되면 NaN으로 대체, 나머지 유효값은 정상 클리핑."""
        s = pd.Series([1.0, 2.0, 3.0, float("inf"), 5.0])
        result = Normalizer.winsorize(s)
        assert pd.isna(result.iloc[3])   # inf → NaN
        assert not result.isna().iloc[:3].any()  # 유효값 보존
        assert not result.isna().iloc[4]

    def test_winsorize_neg_inf_becomes_nan(self):
        """-inf도 NaN으로 대체."""
        s = pd.Series([float("-inf"), 2.0, 3.0, 4.0, 5.0])
        result = Normalizer.winsorize(s)
        assert pd.isna(result.iloc[0])

    def test_winsorize_inf_no_runtime_warning(self):
        """inf 포함 시 RuntimeWarning 미발생."""
        import warnings
        s = pd.Series([1.0, 2.0, 3.0, float("inf"), 5.0])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            Normalizer.winsorize(s)
        # numpy의 'invalid value encountered in subtract' 경고가 없어야 함
        runtime_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
        assert len(runtime_warns) == 0

    def test_percentile_rank_inf_becomes_nan_not_max(self):
        """inf가 rank 100(최고점)을 받지 않고 NaN이 되어야 한다."""
        s = pd.Series({"A": 1.0, "B": 2.0, "BAD": float("inf")})
        result = Normalizer.percentile_rank(s)
        assert pd.isna(result["BAD"])          # 데이터 오류 → NaN
        assert result["B"] > result["A"]       # 유효값 순서 보존

    def test_zscore_inf_does_not_collapse_series(self):
        """zscore에서 inf가 있어도 나머지 값이 0.0으로 붕괴하지 않아야 한다."""
        s = pd.Series([1.0, 2.0, 3.0, float("inf"), 5.0])
        result = Normalizer.zscore(s)
        assert pd.isna(result.iloc[3])          # inf → NaN
        # 유효한 값들은 서로 다른 zscore를 가져야 함 (붕괴 없음)
        valid = result.dropna()
        assert valid.nunique() > 1

    def test_minmax_inf_does_not_collapse_others_to_zero(self):
        """minmax에서 inf가 있어도 나머지 값이 0.0으로 붕괴하지 않아야 한다."""
        s = pd.Series([1.0, 2.0, 3.0, float("inf"), 5.0])
        result = Normalizer.minmax(s)
        assert pd.isna(result.iloc[3])          # inf → NaN
        # 유효한 값들은 [0, 1] 범위 내에서 의미 있는 분포를 가져야 함
        valid = result.dropna()
        assert valid.max() > valid.min()        # 단순 0 붕괴 아님
        assert valid.max() == pytest.approx(1.0)

    def test_normalize_with_inf_percentile_no_crash(self):
        """normalize() 통합: percentile 모드에서 inf 크래시 없음."""
        norm = Normalizer()
        s = pd.Series([10.0, 20.0, float("inf"), 30.0, 40.0])
        result = norm.normalize(s, method="percentile", winsorize=True)
        # inf 항목은 NaN, 나머지는 유효한 백분위
        assert pd.isna(result.iloc[2])
        assert result.dropna().between(0, 100).all()

    def test_normalize_with_inf_zscore_no_crash(self):
        """normalize() 통합: zscore 모드에서 inf가 있어도 나머지 데이터 보존."""
        norm = Normalizer()
        s = pd.Series([10.0, 20.0, float("inf"), 30.0, 40.0])
        result = norm.normalize(s, method="zscore", winsorize=False)
        assert pd.isna(result.iloc[2])         # inf → NaN
        assert result.dropna().nunique() > 1   # 나머지 데이터 다양성 보존

    def test_normalize_with_inf_minmax_no_crash(self):
        """normalize() 통합: minmax 모드에서 inf가 있어도 나머지 데이터 보존."""
        norm = Normalizer()
        s = pd.Series([10.0, 20.0, float("inf"), 30.0, 40.0])
        result = norm.normalize(s, method="minmax", winsorize=False)
        assert pd.isna(result.iloc[2])         # inf → NaN
        assert result.dropna().max() == pytest.approx(1.0)  # 정상 min-max 범위


class TestWinsorizeEdgeCases:
    """윈저라이제이션 엣지 케이스."""

    def test_all_same_values(self):
        """모든 값 동일 → clip은 no-op, 정규화 결과 안정."""
        norm = Normalizer()
        s = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0])
        result = norm.normalize(s, method="percentile", winsorize=True)
        # 모든 값 동일 → rank는 동일, 크래시 없음
        assert len(result) == 5
        assert result.notna().all()

    def test_single_value_with_winsorize(self):
        """단일 값 + 윈저라이즈 → 크래시 없음."""
        norm = Normalizer()
        s = pd.Series([42.0])
        result = norm.normalize(s, method="percentile", winsorize=True)
        assert len(result) == 1
        assert result.notna().all()

    def test_all_nan_with_winsorize(self):
        """전체 NaN + 윈저라이즈 → fallback 값 반환."""
        norm = Normalizer()
        s = pd.Series([float("nan")] * 5)
        result = norm.normalize(s, method="percentile", winsorize=True)
        assert len(result) == 5
        # percentile_rank: dropna() empty → 50.0 fallback
        assert all(v == pytest.approx(50.0) for v in result)

    def test_bounds_reversal_skips_winsorize(self):
        """lower >= upper → 윈저라이제이션 건너뜀, 정규화만 적용."""
        norm = Normalizer()
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = norm.normalize(s, method="percentile", winsorize=True, lower=0.9, upper=0.1)
        assert len(result) == 5
        assert result.notna().all()

    def test_extreme_bounds(self):
        """lower=0, upper=1 → 전체 범위 유지."""
        norm = Normalizer()
        s = pd.Series([1.0, 100.0, 50.0, 200.0, 5.0])
        result = norm.normalize(s, method="minmax", winsorize=True, lower=0.0, upper=1.0)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)

    def test_winsorize_with_outliers(self):
        """극단 이상치 클리핑 검증."""
        norm = Normalizer()
        s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 1000])
        clipped = norm.winsorize(s, lower=0.05, upper=0.95)
        # 1000은 95% 분위수로 클리핑
        assert clipped.max() < 1000

    def test_zscore_all_same(self):
        """모든 값 동일 → std ≈ 0 → 0.0 반환."""
        norm = Normalizer()
        s = pd.Series([7.0] * 10)
        result = norm.normalize(s, method="zscore", winsorize=False)
        assert (result == 0.0).all()

    def test_minmax_all_same(self):
        """모든 값 동일 → range ≈ 0 → 0.5 반환."""
        norm = Normalizer()
        s = pd.Series([3.0] * 10)
        result = norm.normalize(s, method="minmax", winsorize=False)
        assert all(abs(v - 0.5) < 1e-10 for v in result)


class TestNormalizerBoundaryEdgeCases:
    """정규화기 경계값 테스트."""

    def test_empty_series_zscore(self):
        """빈 Series → 빈 결과."""
        norm = Normalizer()
        s = pd.Series([], dtype=float)
        result = norm.normalize(s, method="zscore", winsorize=False)
        assert len(result) == 0

    def test_empty_series_percentile(self):
        norm = Normalizer()
        s = pd.Series([], dtype=float)
        result = norm.normalize(s, method="percentile_rank", winsorize=False)
        assert len(result) == 0

    def test_empty_series_minmax(self):
        norm = Normalizer()
        s = pd.Series([], dtype=float)
        result = norm.normalize(s, method="minmax", winsorize=False)
        assert len(result) == 0

    def test_zscore_std_near_epsilon(self):
        """std ≈ 1e-11 (< 1e-10 threshold) → 전부 0.0 반환."""
        norm = Normalizer()
        s = pd.Series([1.0, 1.0 + 1e-12, 1.0 - 1e-12])
        result = norm.normalize(s, method="zscore", winsorize=False)
        assert all(abs(v) < 1e-8 for v in result)

    def test_minmax_range_near_epsilon(self):
        """range ≈ 1e-11 (< 1e-10 threshold) → 전부 0.5 반환."""
        norm = Normalizer()
        s = pd.Series([5.0, 5.0 + 1e-12, 5.0 - 1e-12])
        result = norm.normalize(s, method="minmax", winsorize=False)
        assert all(abs(v - 0.5) < 1e-8 for v in result)

    def test_all_negative_values(self):
        """모든 값 음수 → 정상 정규화."""
        norm = Normalizer()
        s = pd.Series([-100.0, -50.0, -10.0])
        result_pct = norm.normalize(s, method="percentile_rank", winsorize=False)
        assert result_pct.dropna().between(0, 100).all()
        # -10이 가장 크므로 최고 percentile
        assert result_pct.iloc[2] > result_pct.iloc[0]

        result_mm = norm.normalize(s, method="minmax", winsorize=False)
        assert abs(result_mm.iloc[0]) < 1e-10  # -100 = min → 0.0
        assert abs(result_mm.iloc[2] - 1.0) < 1e-10  # -10 = max → 1.0

    def test_very_large_values(self):
        """매우 큰 값 (1e15) → 수치 안정성."""
        norm = Normalizer()
        s = pd.Series([1e15, 2e15, 3e15])
        result = norm.normalize(s, method="minmax", winsorize=False)
        assert result.dropna().between(0, 1).all()
        assert abs(result.iloc[0]) < 1e-10
        assert abs(result.iloc[2] - 1.0) < 1e-10

    def test_index_preservation(self):
        """커스텀 인덱스 보존."""
        norm = Normalizer()
        s = pd.Series([1.0, 2.0, 3.0], index=["A", "B", "C"])
        result = norm.normalize(s, method="percentile_rank", winsorize=False)
        assert list(result.index) == ["A", "B", "C"]

    def test_all_zeros_minmax(self):
        """전부 0 → 0.5 반환 (범위 0)."""
        norm = Normalizer()
        s = pd.Series([0.0, 0.0, 0.0])
        result = norm.normalize(s, method="minmax", winsorize=False)
        assert all(abs(v - 0.5) < 1e-10 for v in result)

    def test_zscore_mean_centered(self):
        """zscore 출력의 평균 ≈ 0."""
        norm = Normalizer()
        s = pd.Series([10, 20, 30, 40, 50])
        result = norm.normalize(s, method="zscore", winsorize=False)
        assert abs(result.mean()) < 1e-10
