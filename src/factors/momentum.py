"""모멘텀 팩터 — 가격 모멘텀, RSI 등."""

from __future__ import annotations

import pandas as pd


class MomentumFactors:
    """가격 데이터로부터 모멘텀 팩터를 계산한다."""

    @staticmethod
    def price_momentum(close: pd.Series, lookback: int = 252, skip: int = 21) -> pd.Series:
        """가격 모멘텀 (N-1개월).

        Args:
            close: 종가 시계열
            lookback: 전체 룩백 기간 (거래일 기준, 252 ≈ 12개월)
            skip: 최근 제외 기간 (거래일 기준, 21 ≈ 1개월)

        Returns:
            모멘텀 수익률 (%)
        """
        past_price = close.shift(lookback).replace(0, float("nan"))
        recent_price = close.shift(skip)
        return (recent_price / past_price - 1) * 100

    @staticmethod
    def rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """RSI (Relative Strength Index).

        Args:
            close: 종가 시계열
            period: RSI 계산 기간 (일)

        Returns:
            RSI 값 (0~100)
        """
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

        rs = avg_gain / avg_loss.where(avg_loss.abs() > 1e-10, float("nan"))
        rsi = 100 - (100 / (1 + rs))
        # avg_gain>0, avg_loss=0 (완벽한 상승 추세) → RSI=100
        # avg_gain=0, avg_loss=0 (완전 횡보)       → RSI=50
        both_zero = (avg_gain == 0) & (avg_loss == 0)
        rsi = rsi.fillna(100)
        rsi = rsi.where(~both_zero, 50.0)
        return rsi

    @staticmethod
    def high_52w_proximity(close: pd.Series) -> pd.Series:
        """52주 신고가 근접도 = 현재가 / 52주 최고가."""
        high_52w = close.rolling(window=252).max()
        return close / high_52w.replace(0, float("nan"))
