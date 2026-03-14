"""매도 시그널 건전성 체크리스트 urgency 경로 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.scoring.sell_signals import compute_sell_signals


def _make_ts(length: int = 100, start: float = 100.0, trend: float = 0.0) -> pd.Series:
    """테스트용 가격 시계열 생성."""
    np.random.seed(42)
    noise = np.random.normal(0, 0.5, length)
    prices = start + np.cumsum(noise) + np.arange(length) * trend
    prices = np.maximum(prices, 1.0)  # 음수 방지
    return pd.Series(prices, dtype=float)


class TestChecklistSingleHit:
    """체크리스트 1개 항목 해당 → urgency +1 (주의 관찰)."""

    def test_one_hit_excluded_from_screening(self):
        """시스템 추천 제외 1건 → urgency += 1."""
        ts = _make_ts(100, start=100.0)
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={
                "ticker": "AAPL",
                "screening_tickers": ["MSFT", "GOOG"],  # AAPL 미포함
                "above_ma200": True,  # 이탈 아님
            },
        )
        # 1건 해당 → 매도 시그널이 아닌 주의 수준
        assert "시스템 추천 제외" in str(result.reasons)
        # urgency는 기존 + 1
        assert result.urgency >= 1

    def test_one_hit_ma200_breach(self):
        """200일선 이탈 1건 → urgency += 1."""
        ts = _make_ts(100, start=100.0)
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={
                "ticker": "AAPL",
                "above_ma200": False,
            },
        )
        assert "200일 이평선 이탈" in str(result.reasons)


class TestChecklistMultipleHits:
    """체크리스트 2개 이상 → urgency += 3×N (강한 매도 시그널)."""

    def test_two_hits_screening_plus_ma200(self):
        """추천 제외 + 200일선 이탈 → urgency += 6."""
        ts = _make_ts(100, start=100.0)
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={
                "ticker": "XYZ",
                "screening_tickers": ["MSFT"],  # XYZ 미포함
                "above_ma200": False,
            },
        )
        # 2건 → 항목당 +3 = +6
        assert "시스템 추천 제외" in str(result.reasons)
        assert "200일 이평선 이탈" in str(result.reasons)
        assert result.urgency >= 6

    def test_three_hits_screening_ma200_eps(self):
        """추천 제외 + 200일선 이탈 + EPS 악화 → urgency += 9."""
        ts = _make_ts(100, start=100.0)
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={
                "ticker": "BAD",
                "screening_tickers": ["GOOD"],
                "above_ma200": False,
                "eps_growth_yoy": -15.0,
            },
        )
        assert "실적 악화" in str(result.reasons)
        assert result.urgency >= 9

    def test_five_hits_maximum(self):
        """5개 항목 전부 해당 → urgency += 15."""
        # 단조 감소 시계열 (RSI 낮음 + 연속 하락)
        ts = pd.Series(np.linspace(100, 70, 100), dtype=float)
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={
                "ticker": "WORST",
                "screening_tickers": [],       # ① 추천 제외
                "above_ma200": False,          # ② 200일선 이탈
                "eps_growth_yoy": -30.0,       # ③ EPS 악화
                # ④ RSI 과매도 + 연속 하락은 시계열이 단조 감소라 자동 발동
            },
        )
        # 최소 3개 (①②③) + 가능하면 ④⑤
        assert result.urgency >= 9


class TestChecklistBlocksRebound:
    """체크리스트 발동 시 반등 대기 전환 금지."""

    def test_checklist_prevents_rebound_wait(self):
        """체크리스트 2건 + 반등 가능 → '반등 대기'가 아닌 매도 action."""
        # 하락 후 약간의 반등 패턴 (반등 가능 시그널)
        np.random.seed(42)
        prices = list(np.linspace(100, 85, 80))  # 하락
        prices += list(np.linspace(85, 88, 20))   # 약간 반등
        ts = pd.Series(prices, dtype=float)
        result = compute_sell_signals(
            ts, cost_price=100.0,
            checklist_data={
                "ticker": "BLOCK",
                "screening_tickers": [],
                "above_ma200": False,
                "eps_growth_yoy": -20.0,
            },
        )
        # 체크리스트 발동 → "보유 (반등 대기)"가 아닌 매도 action
        assert "반등 대기" not in result.action


class TestChecklistNone:
    """체크리스트 미전달 시 체크리스트 로직 비활성화."""

    def test_no_checklist_data(self):
        """checklist_data=None → 체크리스트 미발동."""
        ts = _make_ts(100, start=100.0)
        result = compute_sell_signals(ts, cost_price=100.0, checklist_data=None)
        assert "시스템 추천 제외" not in str(result.reasons)
        assert "200일 이평선 이탈" not in str(result.reasons)

    def test_empty_checklist(self):
        """빈 dict → 체크리스트 0건."""
        ts = _make_ts(100, start=100.0)
        result = compute_sell_signals(ts, cost_price=100.0, checklist_data={})
        # screening_tickers가 None이므로 체크 ① 건너뜀
        assert "시스템 추천 제외" not in str(result.reasons)
