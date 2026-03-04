"""정규화 모듈 — Z-score, 백분위 순위, 윈저라이제이션."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class Normalizer:
    """팩터 원시값을 비교 가능한 점수로 정규화한다."""

    @staticmethod
    def winsorize(series: pd.Series, lower: float = 0.025, upper: float = 0.975) -> pd.Series:
        """극단값을 지정 백분위로 클리핑한다.

        inf/-inf는 NaN으로 대체한다 — quantile()이 inf 포함 시 NaN을 반환하여
        clip()이 무력화되는 문제를 방지한다.

        Args:
            series: 원시 팩터 값
            lower: 하한 백분위 (기본 2.5%)
            upper: 상한 백분위 (기본 97.5%)
        """
        # inf/-inf → NaN (quantile/clip이 inf에 의해 오작동하는 것을 방지)
        series = series.replace([float("inf"), float("-inf")], float("nan"))
        low_val = series.quantile(lower)
        high_val = series.quantile(upper)
        return series.clip(lower=low_val, upper=high_val)

    @staticmethod
    def zscore(series: pd.Series) -> pd.Series:
        """Z-스코어 정규화 = (값 - 평균) / 표준편차."""
        # inf/-inf → NaN (mean이 inf가 되면 전체 시리즈가 0.0으로 붕괴하는 것을 방지)
        series = series.replace([float("inf"), float("-inf")], float("nan"))
        mean = series.mean()
        std = series.std()
        if pd.isna(std) or abs(std) < 1e-10:
            return pd.Series(0.0, index=series.index)
        return (series - mean) / std

    @staticmethod
    def percentile_rank(series: pd.Series) -> pd.Series:
        """백분위 순위 (0~100)."""
        # inf/-inf → NaN: inf가 남아있으면 rank()가 inf에 최고/최저 순위를 부여하여
        # 데이터 오류 종목이 최고점을 받는 문제를 방지한다
        series = series.replace([float("inf"), float("-inf")], float("nan"))
        if series.dropna().empty:
            return pd.Series(50.0, index=series.index)
        return series.rank(pct=True) * 100

    @staticmethod
    def minmax(series: pd.Series) -> pd.Series:
        """Min-Max 스케일링 (0~1)."""
        # inf/-inf → NaN (min/max가 inf이면 정규화 전체가 0으로 붕괴하는 것을 방지)
        series = series.replace([float("inf"), float("-inf")], float("nan"))
        min_val = series.min()
        max_val = series.max()
        if pd.isna(max_val) or pd.isna(min_val) or abs(max_val - min_val) < 1e-10:
            return pd.Series(0.5, index=series.index)
        return (series - min_val) / (max_val - min_val)

    def normalize(
        self,
        series: pd.Series,
        method: str = "percentile",
        winsorize: bool = True,
        lower: float = 0.025,
        upper: float = 0.975,
    ) -> pd.Series:
        """팩터 값을 정규화한다.

        Args:
            series: 원시 팩터 값
            method: 정규화 방법 ("zscore" | "percentile" | "minmax")
            winsorize: 윈저라이제이션 적용 여부
            lower: 윈저라이제이션 하한 백분위
            upper: 윈저라이제이션 상한 백분위
        """
        if winsorize:
            if lower >= upper:
                logger.warning(
                    "winsorize bounds 역전 (lower=%.3f >= upper=%.3f) — 윈저라이제이션 건너뜀",
                    lower, upper,
                )
                result = series
            else:
                result = self.winsorize(series, lower, upper)  # winsorize() returns new Series (clip)
        else:
            result = series

        normalizers = {
            "zscore": self.zscore,
            "percentile": self.percentile_rank,
            "minmax": self.minmax,
        }
        if method not in normalizers:
            logger.warning("정규화 방법 '%s' 미지원 — percentile로 대체", method)
            method = "percentile"
        return normalizers[method](result)
