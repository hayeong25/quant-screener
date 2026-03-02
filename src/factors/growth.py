"""성장 팩터 — 매출/EPS 성장률, CAGR 등."""

from __future__ import annotations

import numpy as np
import pandas as pd


class GrowthFactors:
    """재무 데이터로부터 성장 팩터를 계산한다."""

    @staticmethod
    def yoy_growth(current: pd.Series, previous: pd.Series) -> pd.Series:
        """전년 대비 성장률 (YoY %).

        Args:
            current: 현재 기간 값
            previous: 직전 동일 기간 값

        Returns:
            성장률 (%)
        """
        # 음수/극소 기반값은 의미 있는 성장률 산출 불가 (손실→흑자, 데이터 오류)
        safe_prev = previous.where(previous > 1e-10, float("nan"))
        return ((current / safe_prev) - 1) * 100

    @staticmethod
    def cagr(start_value: pd.Series, end_value: pd.Series, years: int) -> pd.Series:
        """연평균 복합 성장률 (CAGR %).

        Args:
            start_value: 시작 시점 값
            end_value: 종료 시점 값
            years: 기간 (년)
        """
        if years <= 0:
            return pd.Series(float("nan"), index=start_value.index)
        # 시작값이 양수인 경우만 의미 있는 CAGR 계산 가능
        safe_start = start_value.where(start_value > 0, float("nan"))
        ratio = end_value / safe_start
        # 종료값 음수 또는 극단적 비율(>1e6: 100만배)은 데이터 오류 → NaN
        ratio = ratio.where((ratio > 0) & (ratio <= 1e6), float("nan"))
        return (np.power(ratio, 1 / years) - 1) * 100
