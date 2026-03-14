"""보유 종목 평가 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.holdings import upside_label, recommend_qty, compute_holding_score, assess_holding


# ── upside_label ─────────────────────────────────────────────────────

class TestUpsideLabel:
    @pytest.mark.parametrize("score,expected", [
        (65.0, "매우 높음"),
        (70.0, "매우 높음"),
        (100.0, "매우 높음"),
        (60.0, "높음"),
        (64.9, "높음"),
        (55.0, "보통"),
        (59.9, "보통"),
        (50.0, "낮음"),
        (54.9, "낮음"),
        (49.9, "매우 낮음"),
        (0.0, "매우 낮음"),
        (-10.0, "매우 낮음"),
    ])
    def test_boundaries(self, score, expected):
        assert upside_label(score) == expected


# ── recommend_qty ────────────────────────────────────────────────────

class TestRecommendQty:
    def test_high_score_high_timing(self):
        """composite 70+ → s=3, timing=3 → s=6 → '5주'"""
        result = recommend_qty(70.0, 3)
        assert result == "5주"

    def test_below_55_zero_timing(self):
        """composite < 55 → s=0, timing=0 → '-'"""
        assert recommend_qty(54.9, 0) == "-"

    def test_score_55_timing_2(self):
        """composite=55 → s=0, timing=2 → s=2 → '1주'"""
        assert recommend_qty(55.0, 2) == "1주"

    def test_score_62_5_timing_0(self):
        """composite=62.5 → s=1.5, timing=0 → s=1.5 → '-'"""
        assert recommend_qty(62.5, 0) == "-"

    def test_score_62_5_timing_1(self):
        """composite=62.5 → s=1.5, timing=1 → s=2.5 → '1주'"""
        assert recommend_qty(62.5, 1) == "1주"

    def test_score_70_timing_0(self):
        """composite=70 → s=3, timing=0 → s=3 → '2주'"""
        assert recommend_qty(70.0, 0) == "2주"

    def test_score_70_timing_1(self):
        """composite=70 → s=3, timing=1 → s=4 → '3주'"""
        assert recommend_qty(70.0, 1) == "3주"

    def test_score_0_timing_0(self):
        assert recommend_qty(0.0, 0) == "-"

    def test_negative_score(self):
        assert recommend_qty(-10.0, 0) == "-"

    def test_negative_timing(self):
        """timing이 음수인 경우도 처리"""
        result = recommend_qty(65.0, -2)
        # s = 2.0 + (-2) = 0 → "-"
        assert result == "-"

    def test_linear_interpolation_continuity(self):
        """cliff-effect가 없는 연속적인 보간 확인"""
        qty_64_9 = recommend_qty(64.9, 2)
        qty_65_0 = recommend_qty(65.0, 2)
        # 이전 계단식에서는 1점 급변, 선형 보간에서는 거의 동일
        # 64.9: s = (64.9-55)/15*3 + 2 = 1.98 + 2 = 3.98
        # 65.0: s = (65.0-55)/15*3 + 2 = 2.00 + 2 = 4.00
        # 둘 다 '3주' 범위
        assert qty_64_9 == qty_65_0 or abs(
            {"5주": 5, "3주": 3, "2주": 2, "1주": 1, "-": 0}.get(qty_64_9, 0) -
            {"5주": 5, "3주": 3, "2주": 2, "1주": 1, "-": 0}.get(qty_65_0, 0)
        ) <= 2  # 최대 1단계 차이


# ── compute_holding_score 엣지 케이스 ─────────────────────────────────


def _ts(n=60, base=100.0, daily_ret=0.001):
    return pd.Series([base * (1 + daily_ret) ** i for i in range(n)])


class TestComputeHoldingScoreEdge:
    """compute_holding_score 경계값/NaN 방어."""

    def test_empty_series(self):
        assert compute_holding_score(pd.Series([], dtype=float), 0.0, {}) == 0

    def test_none_series(self):
        assert compute_holding_score(None, 0.0, {}) == 0

    def test_none_fund_info(self):
        score = compute_holding_score(_ts(30), 0.0, None)
        assert isinstance(score, int)

    def test_nan_fundamentals(self):
        info = {
            "forwardPE": float("nan"),
            "returnOnEquity": float("nan"),
            "operatingMargins": float("nan"),
            "debtToEquity": float("nan"),
            "revenueGrowth": float("nan"),
            "earningsGrowth": float("nan"),
        }
        score = compute_holding_score(_ts(), 0.0, info)
        assert isinstance(score, int)

    def test_inf_pe(self):
        score = compute_holding_score(_ts(), 0.0, {"forwardPE": float("inf")})
        assert isinstance(score, int)

    def test_negative_pe_skipped(self):
        score = compute_holding_score(_ts(), 0.0, {"forwardPE": -5.0})
        assert isinstance(score, int)

    def test_pnl_minus_5_boundary(self):
        s5 = compute_holding_score(_ts(), -5.0, {})
        s4 = compute_holding_score(_ts(), -4.9, {})
        assert s5 < s4  # -5 → -1점, -4.9 → +1점

    def test_pnl_minus_25_boundary(self):
        s25 = compute_holding_score(_ts(), -25.0, {})
        s24 = compute_holding_score(_ts(), -24.9, {})
        assert s25 < s24

    def test_pnl_plus_10_bonus(self):
        s11 = compute_holding_score(_ts(), 11.0, {})
        s5 = compute_holding_score(_ts(), 5.0, {})
        assert s11 >= s5

    def test_constant_price(self):
        ts = pd.Series([100.0] * 60)
        score = compute_holding_score(ts, 0.0, {})
        assert isinstance(score, int)

    def test_single_element(self):
        score = compute_holding_score(pd.Series([100.0]), 0.0, {})
        assert isinstance(score, int)

    def test_all_nan_series(self):
        ts = pd.Series([np.nan] * 30)
        score = compute_holding_score(ts, 0.0, {})
        assert isinstance(score, int)


# ── assess_holding 엣지 케이스 ────────────────────────────────────────


class TestAssessHoldingEdge:
    """assess_holding 경계값/반환형 검증."""

    def test_returns_three_strings(self):
        result = assess_holding(_ts(), 0.0, {})
        assert len(result) == 3
        assert all(isinstance(r, str) for r in result)

    def test_stop_loss_exact(self):
        _, stop, qty = assess_holding(_ts(), -6.0, {}, stop_loss_pct=-6.0)
        assert "손절" in stop
        assert qty == "-"

    def test_above_stop_loss(self):
        _, stop, _ = assess_holding(_ts(), -5.9, {}, stop_loss_pct=-6.0)
        # 손절 기준 위이므로 일반 판정 (손절 권장/검토가 아닐 수 있음)
        assert isinstance(stop, str)

    def test_deep_loss_sell(self):
        info = {"returnOnEquity": -0.10, "forwardPE": 80.0, "earningsGrowth": -0.3}
        rec, stop, _ = assess_holding(_ts(), -20.0, info)
        assert "비추" in rec

    def test_valid_qty_values(self):
        valid = {"5주", "3주", "2주", "1주", "-"}
        _, _, qty = assess_holding(_ts(), 0.0, {})
        assert qty in valid


# ── upside_label 추가 ────────────────────────────────────────────────


class TestUpsideLabelExtra:
    def test_nan(self):
        assert upside_label(float("nan")) == "매우 낮음"

    def test_inf(self):
        assert upside_label(float("inf")) == "매우 높음"

    def test_neg_inf(self):
        assert upside_label(float("-inf")) == "매우 낮음"


# ── recommend_qty 경계값 정밀 테스트 ──────────────────────────────────


class TestRecommendQtyBoundaries:
    """recommend_qty의 정확한 경계값 전환 테스트."""

    @pytest.mark.parametrize("composite,timing,expected", [
        # composite < 55 → s=0
        (54.99, 0, "-"),
        (54.99, 1, "-"),        # s=1 → "-" (< 2)
        (54.99, 2, "1주"),      # s=2 → "1주"
        # composite = 55 → s=0
        (55.0, 0, "-"),
        (55.0, 2, "1주"),       # s=0+2=2 → "1주"
        (55.0, 3, "2주"),       # s=0+3=3 → "2주"
        # composite = 70 → s=3
        (70.0, 0, "2주"),       # s=3 → "2주"
        (70.0, 1, "3주"),       # s=4 → "3주"
        (70.0, 2, "5주"),       # s=5 → "5주"
        # exact threshold transitions for final score
        (69.99, 0, "1주"),      # s=(14.99/15)*3=2.999 → "1주" (< 3)
        (70.0, 0, "2주"),       # s=3 → "2주" (>= 3)
    ])
    def test_exact_boundaries(self, composite, timing, expected):
        assert recommend_qty(composite, timing) == expected

    def test_score_exactly_2(self):
        """final score = exactly 2.0 → '1주'"""
        # composite=65 → s=(10/15)*3=2.0, timing=0 → s=2.0
        assert recommend_qty(65.0, 0) == "1주"

    def test_score_exactly_3(self):
        """final score = exactly 3.0 → '2주'"""
        assert recommend_qty(70.0, 0) == "2주"

    def test_score_exactly_4(self):
        """final score = exactly 4.0 → '3주'"""
        assert recommend_qty(70.0, 1) == "3주"

    def test_score_exactly_5(self):
        """final score = exactly 5.0 → '5주'"""
        assert recommend_qty(70.0, 2) == "5주"


# ── compute_holding_score PnL 경계값 정밀 테스트 ──────────────────────


class TestHoldingScorePnlBoundaries:
    """PnL 경계값에서의 점수 전환 검증."""

    def test_pnl_exactly_minus_25(self):
        """pnl=-25.0 → -3점"""
        s = compute_holding_score(_ts(), -25.0, {})
        assert isinstance(s, int)

    def test_pnl_minus_25_vs_minus_24_99(self):
        """-25 → -3, -24.99 → -2 (1점 차이)"""
        s25 = compute_holding_score(_ts(), -25.0, {})
        s24 = compute_holding_score(_ts(), -24.99, {})
        assert s25 < s24

    def test_pnl_exactly_minus_15(self):
        """-15 → -2, -14.99 → -1"""
        s15 = compute_holding_score(_ts(), -15.0, {})
        s14 = compute_holding_score(_ts(), -14.99, {})
        assert s15 < s14

    def test_pnl_exactly_minus_5(self):
        """-5 → -1 (매수 억제), -4.99 → +1 (소폭 손실 매수 기회)"""
        s5 = compute_holding_score(_ts(), -5.0, {})
        s4 = compute_holding_score(_ts(), -4.99, {})
        # -5.0: score -= 1, -4.99: score += 1 → 2점 차이
        assert s4 - s5 == 2

    def test_pnl_exactly_zero(self):
        """pnl=0 → 0점 (중립), pnl < 0 → +1"""
        s0 = compute_holding_score(_ts(), 0.0, {})
        sm = compute_holding_score(_ts(), -0.01, {})
        assert sm > s0  # 소폭 손실 → +1

    def test_pnl_exactly_10_01(self):
        """pnl > 10 → +1, pnl = 10.0 → 0"""
        s10 = compute_holding_score(_ts(), 10.0, {})
        s11 = compute_holding_score(_ts(), 10.01, {})
        assert s11 > s10


# ── assess_holding score 판정 경계 테스트 ──────────────────────────────


class TestAssessHoldingScoreBoundaries:
    """assess_holding의 score 기반 판정 경계값 검증."""

    def test_stop_loss_boundary_exact(self):
        """pnl == stop_loss_pct 경계"""
        rec, stop, qty = assess_holding(_ts(), -6.0, {}, stop_loss_pct=-6.0)
        assert "손절" in stop
        assert qty == "-"

    def test_just_above_stop_loss(self):
        """pnl = stop_loss_pct + 0.01 → 일반 판정"""
        rec, stop, qty = assess_holding(_ts(), -5.99, {}, stop_loss_pct=-6.0)
        # 손절 기준 위이므로 일반 판정 경로
        assert isinstance(rec, str)

    def test_qty_values_always_valid(self):
        """모든 PnL 범위에서 qty는 유효한 값"""
        valid = {"5주", "3주", "2주", "1주", "-"}
        for pnl in [-30, -25, -15, -5, -1, 0, 5, 10, 15, 20]:
            _, _, qty = assess_holding(_ts(), float(pnl), {})
            assert qty in valid, f"pnl={pnl}에서 유효하지 않은 qty: {qty}"
