"""리밸런서 통합 테스트 — compute_orders, estimate_turnover."""

import pandas as pd
import pytest

from src.portfolio.rebalancer import Rebalancer, RebalanceOrder


class TestComputeOrders:
    """compute_orders 엣지 케이스 및 통합 테스트."""

    def _make_portfolio(self, weights: dict) -> pd.DataFrame:
        return pd.DataFrame({"weight": weights}, index=list(weights.keys()))

    def test_no_change(self):
        """동일 포트폴리오 → 주문 없음."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.5, "B": 0.5})
        orders = rb.compute_orders(curr, curr)
        assert len(orders) == 0

    def test_buy_new_ticker(self):
        """새 종목 추가 → BUY 주문."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.5, "B": 0.5})
        target = self._make_portfolio({"A": 0.4, "B": 0.4, "C": 0.2})
        orders = rb.compute_orders(curr, target)
        buy_tickers = [o.ticker for o in orders if o.action == "BUY"]
        assert "C" in buy_tickers

    def test_sell_dropped_ticker(self):
        """종목 제외 → SELL 주문."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.5, "B": 0.3, "C": 0.2})
        target = self._make_portfolio({"A": 0.6, "B": 0.4})
        orders = rb.compute_orders(curr, target)
        sell_tickers = [o.ticker for o in orders if o.action == "SELL"]
        assert "C" in sell_tickers

    def test_sell_before_buy_order(self):
        """매도가 매수보다 먼저 정렬된다."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.5, "B": 0.3, "C": 0.2})
        target = self._make_portfolio({"A": 0.2, "D": 0.5, "E": 0.3})
        orders = rb.compute_orders(curr, target)
        # 첫 번째 주문이 SELL이어야 함
        sell_orders = [o for o in orders if o.action == "SELL"]
        buy_orders = [o for o in orders if o.action == "BUY"]
        if sell_orders and buy_orders:
            first_sell_idx = orders.index(sell_orders[0])
            first_buy_idx = orders.index(buy_orders[0])
            assert first_sell_idx < first_buy_idx

    def test_min_trade_threshold(self):
        """최소 거래 기준 미만 변화는 무시."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.500, "B": 0.500})
        target = self._make_portfolio({"A": 0.502, "B": 0.498})
        orders = rb.compute_orders(curr, target, min_trade_threshold=0.005)
        assert len(orders) == 0

    def test_weight_change_sum_zero(self):
        """매수/매도 비중 변화 합 ≈ 0 (제로섬)."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.3, "B": 0.3, "C": 0.4})
        target = self._make_portfolio({"A": 0.5, "B": 0.1, "D": 0.4})
        orders = rb.compute_orders(curr, target, min_trade_threshold=0.001)
        buy_total = sum(o.weight_change for o in orders if o.action == "BUY")
        sell_total = sum(o.weight_change for o in orders if o.action == "SELL")
        assert abs(buy_total - sell_total) < 0.01

    def test_empty_current(self):
        """빈 현재 포트폴리오 → 전부 BUY."""
        rb = Rebalancer()
        curr = self._make_portfolio({})
        target = self._make_portfolio({"A": 0.5, "B": 0.5})
        orders = rb.compute_orders(curr, target)
        assert all(o.action == "BUY" for o in orders)

    def test_empty_target(self):
        """빈 목표 포트폴리오 → 전부 SELL."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.5, "B": 0.5})
        target = self._make_portfolio({})
        orders = rb.compute_orders(curr, target)
        assert all(o.action == "SELL" for o in orders)

    def test_rebalance_order_fields(self):
        """RebalanceOrder 필드가 올바른 타입이다."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.6, "B": 0.4})
        target = self._make_portfolio({"A": 0.3, "B": 0.7})
        orders = rb.compute_orders(curr, target)
        for o in orders:
            assert isinstance(o, RebalanceOrder)
            assert isinstance(o.ticker, str)
            assert o.action in ("BUY", "SELL")
            assert o.weight_change > 0


class TestEstimateTurnover:
    """estimate_turnover 검증."""

    def _make_portfolio(self, weights: dict) -> pd.DataFrame:
        return pd.DataFrame({"weight": weights}, index=list(weights.keys()))

    def test_no_change_zero_turnover(self):
        """동일 포트폴리오 → 회전율 0."""
        rb = Rebalancer()
        p = self._make_portfolio({"A": 0.5, "B": 0.5})
        assert rb.estimate_turnover(p, p) == pytest.approx(0.0)

    def test_full_turnover(self):
        """완전 교체 → 회전율 1.0."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.5, "B": 0.5})
        target = self._make_portfolio({"C": 0.5, "D": 0.5})
        turnover = rb.estimate_turnover(curr, target)
        assert turnover == pytest.approx(1.0)

    def test_partial_turnover(self):
        """부분 교체 → 0 < 회전율 < 1."""
        rb = Rebalancer()
        curr = self._make_portfolio({"A": 0.5, "B": 0.5})
        target = self._make_portfolio({"A": 0.7, "B": 0.3})
        turnover = rb.estimate_turnover(curr, target)
        assert 0 < turnover < 1.0

    def test_empty_portfolios(self):
        """빈 포트폴리오 → 회전율 0."""
        rb = Rebalancer()
        p = self._make_portfolio({})
        assert rb.estimate_turnover(p, p) == pytest.approx(0.0)
