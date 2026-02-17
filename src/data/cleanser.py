"""데이터 정제 모듈 — 결측값 처리, 이상치 제거, 기업 이벤트 조정."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataCleanser:
    """원시 데이터를 분석 가능한 상태로 정제한다."""

    def clean_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """가격 데이터를 정제한다.

        - 결측값이 있는 행 제거
        - 거래량 0인 날 제거 (거래 정지일)
        - 가격이 0 이하인 비정상 데이터 제거
        """
        before = len(df)
        df = df.dropna(subset=["close"])
        df = df[df["volume"] > 0]
        df = df[df["close"] > 0]
        after = len(df)
        if before != after:
            logger.info("가격 정제: %d -> %d rows (제거: %d)", before, after, before - after)
        return df

    def clean_fundamentals(self, df: pd.DataFrame) -> pd.DataFrame:
        """재무 데이터를 정제한다.

        - 무한대 값을 NaN으로 변환
        - 섹터 중앙값으로 결측값 대체 (선택적)
        """
        df = df.replace([np.inf, -np.inf], np.nan)
        return df

    def forward_fill_missing(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """시계열 데이터에서 지정된 컬럼의 결측값을 직전 값으로 채운다."""
        df[columns] = df[columns].ffill()
        return df
