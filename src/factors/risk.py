"""리스크 팩터 — 변동성, 베타, 최대 낙폭 등."""

from __future__ import annotations

import numpy as np
import pandas as pd


class RiskFactors:
    """가격 데이터로부터 리스크 팩터를 계산한다."""

    @staticmethod
    def annualized_volatility(returns: pd.Series, window: int = 252) -> pd.Series:
        """연율화 변동성 = 일별 수익률 표준편차 × √252.

        Args:
            returns: 일별 수익률 시계열
            window: 롤링 윈도우 (거래일)
        """
        return returns.rolling(window=window).std() * np.sqrt(252)

    @staticmethod
    def beta(
        stock_returns: pd.Series,
        market_returns: pd.Series,
        window: int = 252,
    ) -> pd.Series:
        """롤링 베타 = Cov(주식, 시장) / Var(시장).

        Args:
            stock_returns: 종목 일별 수익률
            market_returns: 시장(벤치마크) 일별 수익률
            window: 롤링 윈도우 (거래일)
        """
        cov = stock_returns.rolling(window=window).cov(market_returns)
        var = market_returns.rolling(window=window).var()
        return cov / var.where(var.abs() > 1e-10, float("nan"))

    @staticmethod
    def max_drawdown(close: pd.Series, window: int = 252) -> pd.Series:
        """롤링 최대 낙폭 (MDD) — 지정 윈도우 내 고점 대비 최대 하락률.

        Args:
            close: 종가 시계열
            window: 롤링 윈도우 (거래일, 252 ≈ 1년)

        Returns:
            음수 값 (예: -0.30 = 30% 하락)
        """
        rolling_max = close.rolling(window=window, min_periods=1).max()
        drawdown = (close - rolling_max) / rolling_max.replace(0, np.nan)
        return drawdown.rolling(window=window, min_periods=1).min()

    @staticmethod
    def downside_volatility(returns: pd.Series, window: int = 252) -> pd.Series:
        """하방 변동성 — 음수 수익률만으로 계산한 연율화 변동성.

        총 변동성보다 실질적 손실 위험을 더 정확히 측정한다.

        Args:
            returns: 일별 수익률 시계열
            window: 롤링 윈도우 (거래일)
        """
        downside = returns.copy()
        downside[returns >= 0] = 0.0  # NaN 유지 (where와 달리 NaN >= 0은 False)
        return downside.rolling(window=window).std() * np.sqrt(252)
