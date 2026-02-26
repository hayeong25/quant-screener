"""리밸런싱 모듈 — 기존 포트폴리오를 새로운 목표 비중으로 조정한다."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RebalanceOrder:
    """리밸런싱에 필요한 개별 주문."""

    ticker: str
    action: str        # "BUY" | "SELL"
    weight_change: float


class Rebalancer:
    """현재 포트폴리오와 목표 포트폴리오 간 차이를 계산하여 리밸런싱 주문을 생성한다."""

    def compute_orders(
        self,
        current: pd.DataFrame,
        target: pd.DataFrame,
        min_trade_threshold: float = 0.005,
    ) -> list[RebalanceOrder]:
        """리밸런싱 주문 목록을 생성한다.

        Args:
            current: 현재 포트폴리오 (인덱스=ticker, 컬럼: weight)
            target: 목표 포트폴리오 (인덱스=ticker, 컬럼: weight)
            min_trade_threshold: 최소 거래 비중 변화 (이 이하면 무시)

        Returns:
            리밸런싱 주문 리스트
        """
        all_tickers = current.index.union(target.index)

        current_w = current["weight"].reindex(all_tickers, fill_value=0.0).fillna(0.0)
        target_w = target["weight"].reindex(all_tickers, fill_value=0.0).fillna(0.0)
        diff = target_w - current_w

        orders = []
        for ticker, change in diff.items():
            if abs(change) < min_trade_threshold:
                continue
            orders.append(RebalanceOrder(
                ticker=ticker,
                action="BUY" if change > 0 else "SELL",
                weight_change=abs(change),
            ))

        # 매도 먼저, 매수 나중 (현금 확보 순서)
        orders.sort(key=lambda o: (o.action == "BUY", -o.weight_change))

        logger.info("리밸런싱 주문: %d건 (매수 %d, 매도 %d)",
                     len(orders),
                     sum(1 for o in orders if o.action == "BUY"),
                     sum(1 for o in orders if o.action == "SELL"))
        return orders

    def estimate_turnover(self, current: pd.DataFrame, target: pd.DataFrame) -> float:
        """예상 회전율을 계산한다 (편도 %)."""
        all_tickers = current.index.union(target.index)
        current_w = current["weight"].reindex(all_tickers, fill_value=0.0).fillna(0.0)
        target_w = target["weight"].reindex(all_tickers, fill_value=0.0).fillna(0.0)
        return float((target_w - current_w).abs().sum() / 2)
