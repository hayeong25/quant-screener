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
        return cov / var.replace(0, float("nan"))

    @staticmethod
    def max_drawdown(close: pd.Series) -> pd.Series:
        """최대 낙폭 (MDD) — 롤링 고점 대비 최대 하락률.

        Returns:
            음수 값 (예: -0.30 = 30% 하락)
        """
        cummax = close.cummax()
        drawdown = (close - cummax) / cummax
        return drawdown.cummin()
