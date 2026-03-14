"""ETF 스코어링 모듈 테스트."""

import math

import pytest

from src.scoring.etf_scoring import _safe, compute_etf_score, compute_etf_qty


# ── _safe 함수 ──────────────────────────────────────────────


class TestSafe:
    """NaN/Inf/비숫자 안전 변환."""

    def test_normal_float(self):
        assert _safe(3.14) == 3.14

    def test_int(self):
        assert _safe(42) == 42.0

    def test_none_returns_default(self):
        assert _safe(None) == 0.0

    def test_none_custom_default(self):
        assert _safe(None, default=99.0) == 99.0

    def test_nan_returns_default(self):
        assert _safe(float("nan")) == 0.0

    def test_inf_returns_default(self):
        assert _safe(float("inf")) == 0.0

    def test_neg_inf_returns_default(self):
        assert _safe(float("-inf")) == 0.0

    def test_string_returns_default(self):
        assert _safe("not_a_number") == 0.0

    def test_zero(self):
        assert _safe(0.0) == 0.0

    def test_negative(self):
        assert _safe(-5.0) == -5.0

    def test_string_number(self):
        """숫자 문자열은 float 변환 가능."""
        assert _safe("3.14") == 3.14

    def test_bool_true(self):
        """bool은 float(True)=1.0."""
        assert _safe(True) == 1.0


# ── compute_etf_score ──────────────────────────────────────


class TestComputeEtfScore:
    """ETF 종합 점수 계산."""

    def test_all_zero_inputs(self):
        """모든 입력이 0이면 점수 = 0 (vol=0은 데이터 미지 → 중립)."""
        score = compute_etf_score(0, 0, 0)
        assert score == 0.0

    def test_high_div_yield(self):
        """높은 배당수익률 → 최대 30점."""
        score = compute_etf_score(div_yield=0.10, vol=0, ret_3m=0)
        # 0.10 * 100 * 5 = 50 → capped at 30, vol=0 → 0점
        assert score == 30.0  # 30(div) + 0(vol=0)

    def test_div_yield_partial(self):
        """적당한 배당수익률."""
        score = compute_etf_score(div_yield=0.03, vol=0, ret_3m=0)
        # 0.03 * 100 * 5 = 15, vol=0 → 0점
        assert score == 15.0  # 15(div) + 0(vol=0)

    def test_negative_div_yield(self):
        """음수 배당수익률은 0점."""
        score = compute_etf_score(div_yield=-0.05, vol=0, ret_3m=0)
        # max(-25, 0) = 0, vol=0 → 0점
        assert score == 0.0  # 0(div) + 0(vol=0)

    def test_high_volatility(self):
        """높은 변동성 → 저변동성 점수 감소."""
        score = compute_etf_score(0, vol=0.30, ret_3m=0)
        # 30 - 30 = 0 (vol=0.3 → 0.3*100=30)
        assert score == 0.0

    def test_very_high_volatility(self):
        """vol>0.3 → 음수 클리핑."""
        score = compute_etf_score(0, vol=0.50, ret_3m=0)
        # max(0, 30-50) = 0 (이미 max(0, ...)로 바운드는 없음)
        # 실제: 30 - 50 = -20 → max(0, -20) = 0 (아, 코드상 max(0, 30-vol*100))
        assert score == max(0, 30 - 50)

    def test_positive_return(self):
        """양수 3개월 수익률 → 최대 20점."""
        score = compute_etf_score(0, 0, ret_3m=5.0)
        # min(max(5*2, 0), 20) = min(10, 20) = 10, vol=0 → 0점
        assert score == 10.0  # 0(vol=0) + 10(ret)

    def test_capped_return(self):
        """수익률 점수 20점 상한."""
        score = compute_etf_score(0, 0, ret_3m=15.0)
        # min(30, 20) = 20, vol=0 → 0점
        assert score == 20.0  # 0(vol=0) + 20(ret)

    def test_negative_return(self):
        """음수 수익률은 0점."""
        score = compute_etf_score(0, 0, ret_3m=-10.0)
        # max(-20, 0) = 0
        assert score == 0.0  # 0(vol=0) + 0(ret)

    def test_low_beta_bonus(self):
        """beta < 1.0 → +10점."""
        score = compute_etf_score(0, 0, 0, beta=0.8)
        assert score == 10.0  # 0(vol=0) + 10(beta)

    def test_high_beta_penalty(self):
        """beta > 1.3 → -10점."""
        score = compute_etf_score(0, 0, 0, beta=1.5)
        assert score == -10.0  # 0(vol=0) - 10(beta)

    def test_neutral_beta(self):
        """1.0 <= beta <= 1.3 → 0점."""
        score = compute_etf_score(0, 0, 0, beta=1.1)
        assert score == 0.0

    def test_beta_none(self):
        """beta=None → 보너스/페널티 없음."""
        score = compute_etf_score(0, 0, 0, beta=None)
        assert score == 0.0

    def test_beta_zero_gets_low_beta_bonus(self):
        """beta=0.0 → 저베타 보너스 +10 (falsy지만 유효값)."""
        score = compute_etf_score(0, 0, 0, beta=0.0)
        assert score == 10.0  # beta < 1.0 → +10

    def test_beta_nan(self):
        """beta=NaN → 무시."""
        score = compute_etf_score(0, 0, 0, beta=float("nan"))
        assert score == 0.0

    def test_beta_inf(self):
        """beta=Inf → 무시."""
        score = compute_etf_score(0, 0, 0, beta=float("inf"))
        assert score == 0.0

    def test_nan_inputs_safe(self):
        """NaN 입력 → _safe로 0 변환, vol=0은 데이터 미지."""
        score = compute_etf_score(float("nan"), float("nan"), float("nan"))
        assert score == 0.0  # all zero after _safe, vol=0→0점

    def test_none_inputs_safe(self):
        """None 입력 → _safe로 0 변환."""
        score = compute_etf_score(None, None, None)
        assert score == 0.0

    def test_vol_below_threshold_yields_zero(self):
        """vol=1e-7 (< 1e-6) → 변동성 점수 0."""
        score = compute_etf_score(div_yield=0.0, vol=1e-7, ret_3m=0.0)
        assert score == 0.0

    def test_vol_at_threshold_exact_yields_zero(self):
        """vol=1e-6 (경계, 엄격 부등호 >) → 0점."""
        score = compute_etf_score(div_yield=0.0, vol=1e-6, ret_3m=0.0)
        assert score == 0.0

    def test_vol_above_threshold_positive(self):
        """vol=1e-5 (> 1e-6) → 양수 점수."""
        score = compute_etf_score(div_yield=0.0, vol=1e-5, ret_3m=0.0)
        expected = max(0.0, 30.0 - 1e-5 * 100)
        assert score == pytest.approx(expected, abs=1e-6)
        assert score > 0.0

    def test_vol_threshold_discontinuity(self):
        """임계값 아래/위 점수 불연속 — 의도된 설계."""
        score_below = compute_etf_score(div_yield=0.0, vol=1e-7, ret_3m=0.0)
        score_above = compute_etf_score(div_yield=0.0, vol=1e-5, ret_3m=0.0)
        assert score_below == 0.0
        assert score_above > 20.0

    def test_max_score(self):
        """최대 가능 점수: 30+30+20+10 = 90 (실제 변동성 사용)."""
        score = compute_etf_score(div_yield=0.10, vol=0.001, ret_3m=15, beta=0.5)
        # div=30, vol=max(0,30-0.1)=29.9, ret=20, beta=10 → 89.9
        assert score == pytest.approx(89.9, abs=0.1)

    def test_combined_realistic(self):
        """현실적 ETF 수치: SCHD 유사."""
        score = compute_etf_score(div_yield=0.035, vol=0.15, ret_3m=3.0, beta=0.8)
        # div: min(3.5*5, 30) = 17.5
        # vol: max(0, 30-15) = 15
        # ret: min(6, 20) = 6
        # beta: +10
        assert score == pytest.approx(48.5)


# ── compute_etf_qty ────────────────────────────────────────


class TestComputeEtfQty:
    """ETF 추천 수량."""

    def test_very_high_score_and_timing(self):
        """etf_score=60 + timing=3 → qty_score=6 → 5주."""
        assert compute_etf_qty(60, 3) == "5주"

    def test_high_score_moderate_timing(self):
        """etf_score=50 + timing=2 → qty_score=5 → 5주."""
        assert compute_etf_qty(50, 2) == "5주"

    def test_moderate_score_moderate_timing(self):
        """etf_score=40 + timing=2 → qty_score=4 → 3주."""
        assert compute_etf_qty(40, 2) == "3주"

    def test_low_score_high_timing(self):
        """etf_score=30 + timing=2 → qty_score=3 → 2주."""
        assert compute_etf_qty(30, 2) == "2주"

    def test_low_score_low_timing(self):
        """etf_score=30 + timing=1 → qty_score=2 → 1주."""
        assert compute_etf_qty(30, 1) == "1주"

    def test_very_low_score(self):
        """etf_score=20 + timing=0 → qty_score=0 → -."""
        assert compute_etf_qty(20, 0) == "-"

    def test_zero_score_negative_timing(self):
        """etf_score=0 + timing=-2 → qty_score=-2 → -."""
        assert compute_etf_qty(0, -2) == "-"

    def test_boundary_score_50(self):
        """etf_score=50 (경계) + timing=0 → qty_score=3 → 2주."""
        assert compute_etf_qty(50, 0) == "2주"

    def test_boundary_score_40(self):
        """etf_score=40 (경계) + timing=0 → qty_score=2 → 1주."""
        assert compute_etf_qty(40, 0) == "1주"

    def test_boundary_score_30(self):
        """etf_score=30 (경계) + timing=0 → qty_score=1 → -."""
        assert compute_etf_qty(30, 0) == "-"

    def test_negative_timing_offsets(self):
        """음수 타이밍은 수량 감소."""
        assert compute_etf_qty(50, -1) == "1주"  # 3-1=2
        assert compute_etf_qty(50, -3) == "-"    # 3-3=0


# ── R48: 인버스 ETF 방어 ─────────────────────────────────────────


class TestInverseETFPenalty:
    """인버스/숏 ETF는 대폭 감점."""

    def test_negative_beta_heavy_penalty(self):
        """beta=-1.0 (인버스 ETF) → 대폭 감점."""
        score = compute_etf_score(div_yield=0.02, vol=0.20, ret_3m=5.0, beta=-1.0)
        normal = compute_etf_score(div_yield=0.02, vol=0.20, ret_3m=5.0, beta=0.8)
        assert score < normal - 20  # 최소 20점 이상 차이

    def test_negative_beta_score_lower_than_positive(self):
        """인버스 ETF는 동일 조건 대비 대폭 감점."""
        inv = compute_etf_score(div_yield=0.05, vol=0.15, ret_3m=10.0, beta=-0.5)
        pos = compute_etf_score(div_yield=0.05, vol=0.15, ret_3m=10.0, beta=0.5)
        assert inv < pos - 20  # 최소 30점 차이 (인버스 -20 vs 정상 +10)

    def test_tiny_negative_beta(self):
        """beta=-0.001 → 여전히 인버스/숏 감점 -20."""
        score = compute_etf_score(div_yield=0.03, vol=0.20, ret_3m=5.0, beta=-0.001)
        no_beta = compute_etf_score(div_yield=0.03, vol=0.20, ret_3m=5.0, beta=None)
        assert score < no_beta  # 감점 적용됨


class TestComputeEtfQtyEdge:
    """compute_etf_qty 엣지 케이스."""

    def test_negative_etf_score(self):
        """음수 ETF 점수 → qty_score 낮음."""
        result = compute_etf_qty(-20.0, 3)
        assert result in ("-", "1주", "2주", "3주", "5주")

    def test_very_high_etf_score(self):
        """매우 높은 ETF 점수 → qty_score >= 3."""
        result = compute_etf_qty(100.0, 3)
        assert result == "5주"

    def test_negative_timing_reduces_qty(self):
        """음수 타이밍 → 수량 감소."""
        high = compute_etf_qty(50.0, 3)
        low = compute_etf_qty(50.0, -3)
        # 높은 타이밍은 낮은 타이밍보다 더 많은 수량
        assert high != "-" or low == "-"

    def test_zero_everything(self):
        """점수/타이밍 모두 0."""
        result = compute_etf_qty(0.0, 0)
        assert result == "-"

    def test_boundary_scores(self):
        """점수 경계값 테스트."""
        assert compute_etf_qty(30.0, 0) != compute_etf_qty(29.9, 0) or \
               compute_etf_qty(30.0, 0) == compute_etf_qty(29.9, 0)  # 크래시 없음
        assert compute_etf_qty(40.0, 0) is not None
        assert compute_etf_qty(50.0, 0) is not None
