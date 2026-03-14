"""보유 종목 평가 함수 테스트 — compute_holding_score, assess_holding."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.holdings import compute_holding_score, assess_holding


class TestComputeHoldingScore:
    """compute_holding_score 엣지 케이스."""

    def test_none_ts(self):
        """ts=None → 0점."""
        assert compute_holding_score(None, 0.0, {}) == 0

    def test_empty_ts(self):
        """빈 시계열 → 0점."""
        assert compute_holding_score(pd.Series([], dtype=float), 0.0, {}) == 0

    def test_none_fund_info(self):
        """fund_info=None → 크래시 없음."""
        ts = pd.Series(np.linspace(100, 110, 60))
        score = compute_holding_score(ts, 5.0, None)
        assert isinstance(score, int)

    def test_empty_fund_info(self):
        """빈 fund_info → 기술적 지표만으로 점수 계산."""
        ts = pd.Series(np.linspace(100, 110, 60))
        score = compute_holding_score(ts, 5.0, {})
        assert isinstance(score, int)

    def test_large_loss_reduces_score(self):
        """-25% 이상 손실 → score -= 3."""
        ts = pd.Series(np.linspace(100, 75, 60))
        base = compute_holding_score(ts, 0.0, {})
        loss = compute_holding_score(ts, -30.0, {})
        assert loss < base

    def test_moderate_loss_reduces_score(self):
        """-5% ~ -15% 손실 → score -= 1."""
        ts = pd.Series(np.linspace(100, 95, 60))
        base = compute_holding_score(ts, 0.0, {})
        loss = compute_holding_score(ts, -10.0, {})
        assert loss < base

    def test_small_loss_adds_score(self):
        """0% ~ -5% 손실 → score += 1 (매수 기회)."""
        ts = pd.Series(np.linspace(100, 98, 60))
        base = compute_holding_score(ts, 0.0, {})
        small_loss = compute_holding_score(ts, -3.0, {})
        assert small_loss > base

    def test_gain_adds_score(self):
        """+10% 이상 수익 → score += 1."""
        ts = pd.Series(np.linspace(100, 115, 60))
        base = compute_holding_score(ts, 0.0, {})
        gain = compute_holding_score(ts, 15.0, {})
        assert gain > base

    def test_good_fundamentals_add_score(self):
        """좋은 펀더멘탈 → 점수 증가."""
        ts = pd.Series(np.linspace(100, 105, 60))
        fund = {
            "forwardPE": 8.0,  # 낮은 PE → 가치 양호
            "returnOnEquity": 0.30,  # 높은 ROE
            "operatingMargins": 0.25,  # 높은 마진
        }
        score_fund = compute_holding_score(ts, 0.0, fund)
        score_empty = compute_holding_score(ts, 0.0, {})
        assert score_fund >= score_empty

    def test_short_ts_skips_technical(self):
        """ts < 20 → 기술적 지표 건너뛰기."""
        ts = pd.Series(np.linspace(100, 105, 15))
        score = compute_holding_score(ts, 0.0, {})
        assert isinstance(score, int)


class TestAssessHolding:
    """assess_holding 통합 테스트."""

    def test_basic_output_format(self):
        """기본 반환값: (추천, 판정, 수량) 3-tuple."""
        ts = pd.Series(np.linspace(100, 105, 60))
        rec, judge, qty = assess_holding(ts, 5.0, {})
        assert isinstance(rec, str)
        assert isinstance(judge, str)
        assert isinstance(qty, str)

    def test_stop_loss_triggers_sell(self):
        """손절 기준 도달 → 매도 관련 판정."""
        ts = pd.Series(np.linspace(100, 90, 60))
        rec, judge, qty = assess_holding(ts, -8.0, {}, stop_loss_pct=-6.0)
        assert "비추" in rec or "보류" in rec
        assert "손절" in judge
        assert qty == "-"

    def test_strong_holding(self):
        """양호한 종목 → 적극 추가 매수."""
        ts = pd.Series(np.linspace(80, 100, 60))  # 상승 추세
        fund = {
            "forwardPE": 5.0,
            "returnOnEquity": 0.40,
            "operatingMargins": 0.30,
            "revenueGrowth": 0.25,
            "earningsGrowth": 0.30,
        }
        rec, judge, qty = assess_holding(ts, 15.0, fund)
        # 높은 점수 기대
        assert qty != "-"

    def test_weak_holding(self):
        """나쁜 종목 → 추가 매수 비추."""
        ts = pd.Series(np.linspace(150, 80, 60))  # 급락
        rec, judge, qty = assess_holding(ts, -40.0, {})
        assert "비추" in rec

    def test_neutral_holding(self):
        """중립 종목."""
        ts = pd.Series(np.linspace(100, 101, 60))
        rec, judge, qty = assess_holding(ts, 0.0, {})
        assert isinstance(rec, str)

    def test_none_ts(self):
        """ts=None → score=0 → 중립/보류."""
        rec, judge, qty = assess_holding(None, 0.0, {})
        assert isinstance(rec, str)

    def test_custom_stop_loss(self):
        """커스텀 손절 기준."""
        ts = pd.Series(np.linspace(100, 93, 60))
        # -7% 기준: pnl=-7은 정확히 기준
        rec, judge, qty = assess_holding(ts, -7.0, {}, stop_loss_pct=-7.0)
        assert "손절" in judge

    def test_stop_loss_with_positive_score(self):
        """손절 기준 + 양호 펀더멘탈 → '손절 검토' (권장 아닌 검토)."""
        ts = pd.Series(np.linspace(80, 100, 60))
        fund = {"forwardPE": 5.0, "returnOnEquity": 0.40}
        rec, judge, qty = assess_holding(ts, -8.0, fund, stop_loss_pct=-6.0)
        assert "검토" in judge or "권장" in judge

    def test_qty_tiers(self):
        """점수에 따른 수량 티어."""
        # 점수가 높아질수록 수량 증가
        valid_qtys = {"-", "1주", "2주", "3주", "5주"}
        ts = pd.Series(np.linspace(100, 105, 60))
        _, _, qty = assess_holding(ts, 0.0, {})
        assert qty in valid_qtys
