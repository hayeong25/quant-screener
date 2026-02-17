"""백테스팅 엔진 — 과거 데이터로 전략 성과를 시뮬레이션한다."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from src.backtest.metrics import PerformanceMetrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """백테스트 결과를 담는 컨테이너."""

    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    metrics: dict[str, float]
    trades: pd.DataFrame


class BacktestEngine:
    """팩터 기반 전략의 과거 성과를 시뮬레이션한다."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["backtest"]
        self._transaction_cost = cfg.get("transaction_cost", 0.1) / 100
        self._slippage = cfg.get("slippage", 0.05) / 100
        self._benchmark = cfg.get("benchmark", "SPY")

    def run(
        self,
        signals: pd.DataFrame,
        prices: pd.DataFrame,
        rebalance_freq: str = "M",
        top_n: int = 30,
    ) -> BacktestResult:
        """백테스트를 실행한다.

        Args:
            signals: 인덱스=(date, ticker), 컬럼=composite_score
            prices: 인덱스=date, 컬럼=ticker의 종가 DataFrame
            rebalance_freq: 리밸런싱 빈도 ("M": 월간, "Q": 분기)
            top_n: 포트폴리오에 포함할 상위 종목 수

        Returns:
            BacktestResult 객체
        """
        logger.info(
            "백테스트 시작: rebalance=%s, top_n=%d, cost=%.2f%%",
            rebalance_freq, top_n, self._transaction_cost * 100,
        )

        returns = prices.pct_change().dropna(how="all")
        rebalance_dates = returns.resample(rebalance_freq).last().index

        portfolio_returns = []
        holdings: pd.Series | None = None

        for date in rebalance_dates:
            if date not in signals.index.get_level_values(0):
                continue

            # 해당 날짜의 상위 종목 선정 (동일 비중)
            day_signals = signals.loc[date].nlargest(top_n, "composite_score")
            new_holdings = pd.Series(
                1.0 / len(day_signals), index=day_signals.index
            )

            # 거래 비용 계산
            if holdings is not None:
                turnover = (new_holdings.reindex(holdings.index, fill_value=0) - holdings).abs().sum()
                cost = turnover * (self._transaction_cost + self._slippage)
            else:
                cost = self._transaction_cost + self._slippage

            holdings = new_holdings

        logger.info("백테스트 완료")

        # 실제 구현에서는 일별 수익률을 계산하여 반환
        portfolio_ret = pd.Series(dtype=float)
        benchmark_ret = pd.Series(dtype=float)

        metrics = PerformanceMetrics.calculate_all(portfolio_ret, benchmark_ret)

        return BacktestResult(
            portfolio_returns=portfolio_ret,
            benchmark_returns=benchmark_ret,
            metrics=metrics,
            trades=pd.DataFrame(),
        )
