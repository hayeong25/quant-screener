"""RSI 비선형 변환의 수학적 정확성 검증 테스트.

CompositeScorer.score() 내부의 RSI 변환 공식 (composite.py와 동기화):
  - 50 < RSI < 70 (mid):  (RSI-50)*(70-RSI)    → 이차함수, 60이 정점(100)
  - RSI >= 70 (high):     -(RSI-70)*1.5 - 0.5  → 음수, RSI=70이 -0.5 (중립 0과 구분)
  - RSI <= 50 (low):      RSI - 50              → 음수 선형

이 테스트는 변환 공식의 수학적 정확성, 경계값, 연속성을 검증한다.
"""

import numpy as np
import pandas as pd
import pytest

from src.factors.registry import FactorRegistry, CategoryDef, FactorDef
from src.scoring.composite import CompositeScorer


def _make_rsi_registry(method="percentile"):
    """RSI 전용 테스트 레지스트리."""
    reg = object.__new__(FactorRegistry)
    reg.normalization = {
        "method": method,
        "winsorize": {"enabled": False},
        "sector_neutral": False,
    }
    reg.categories = [
        CategoryDef(
            name="momentum",
            weight=1.0,
            factors=[FactorDef(name="rsi_14", category="momentum", weight=1.0, direction="desc")],
        )
    ]
    return reg


def _apply_rsi_transform(rsi_value: float) -> float:
    """RSI 변환 공식을 순수 수학으로 재현한다 (composite.py와 동기화).

    composite.py 공식:
      - 50 < RSI < 70 (mid):  (RSI-50)*(70-RSI)   → 이차함수, 60이 정점(100)
      - RSI >= 70 (high):     -(RSI-70)*1.5 - 0.5  → 음수 (-0.5 오프셋으로 RSI=70 ≠ 0)
      - RSI <= 50 (low):      RSI - 50              → 음수 선형
    """
    if rsi_value > 50 and rsi_value < 70:
        return (rsi_value - 50) * (70 - rsi_value)
    elif rsi_value >= 70:
        return -(rsi_value - 70) * 1.5 - 0.5
    else:
        return rsi_value - 50


# ─────────────────────────────────────────────────────────────
# 변환 공식 수학적 정확성
# ─────────────────────────────────────────────────────────────
class TestRSITransformFormula:
    """RSI 변환 공식의 수학적 정확성."""

    def test_below_50_maps_to_negative(self):
        """RSI <= 50: RSI-50 (음수 선형). RSI=50 → 0, RSI=30 → -20."""
        assert _apply_rsi_transform(50.0) == pytest.approx(0.0)
        assert _apply_rsi_transform(30.0) == pytest.approx(-20.0)
        assert _apply_rsi_transform(0.0) == pytest.approx(-50.0)

    def test_mid_range_60_maximum_bonus(self):
        """RSI=60: 이차함수 정점. (60-50)*(70-60) = 100."""
        result = _apply_rsi_transform(60.0)
        assert result == pytest.approx(100.0)

    def test_mid_range_55(self):
        """RSI=55: (55-50)*(70-55) = 5*15 = 75."""
        result = _apply_rsi_transform(55.0)
        assert result == pytest.approx(75.0)

    def test_mid_range_65(self):
        """RSI=65: (65-50)*(70-65) = 15*5 = 75."""
        result = _apply_rsi_transform(65.0)
        assert result == pytest.approx(75.0)

    def test_mid_range_symmetry_around_60(self):
        """RSI=55와 RSI=65 변환값이 동일 (60 중심 대칭)."""
        assert _apply_rsi_transform(55.0) == pytest.approx(_apply_rsi_transform(65.0))

    def test_high_range_70_slightly_negative(self):
        """RSI=70: -0.5 오프셋 → -0.5 (RSI=50 transform=0과 구분)."""
        result = _apply_rsi_transform(70.0)
        assert result == pytest.approx(-0.5)
        # R119 fix: RSI=70 must be strictly below RSI=50 (0) in scoring
        assert result < _apply_rsi_transform(50.0)

    def test_high_range_80(self):
        """RSI=80: -(80-70)*1.5 - 0.5 = -15 - 0.5 = -15.5."""
        result = _apply_rsi_transform(80.0)
        assert result == pytest.approx(-15.5)

    def test_high_range_90(self):
        """RSI=90: -(90-70)*1.5 - 0.5 = -30 - 0.5 = -30.5."""
        result = _apply_rsi_transform(90.0)
        assert result == pytest.approx(-30.5)

    def test_high_range_100(self):
        """RSI=100: -(100-70)*1.5 - 0.5 = -45 - 0.5 = -45.5."""
        result = _apply_rsi_transform(100.0)
        assert result == pytest.approx(-45.5)

    def test_extreme_overbought_below_zero(self):
        """RSI=70 이상은 모두 음수 (0.5 오프셋으로 경계도 음수)."""
        for rsi in [70, 75, 80, 90, 100]:
            assert _apply_rsi_transform(float(rsi)) < 0.0

    def test_rsi_50_and_rsi_70_different(self):
        """R119 fix: RSI=50(중립)과 RSI=70(과매수)이 다른 값이어야 함."""
        val_50 = _apply_rsi_transform(50.0)
        val_70 = _apply_rsi_transform(70.0)
        assert val_50 != pytest.approx(val_70), "RSI=50과 RSI=70은 다른 점수여야 함"
        assert val_70 < val_50, "RSI=70(과매수)은 RSI=50(중립)보다 낮은 점수여야 함"


# ─────────────────────────────────────────────────────────────
# 경계값 연속성
# ─────────────────────────────────────────────────────────────
class TestRSIBoundaryValues:
    """RSI 변환 경계값과 연속성."""

    def test_boundary_50_maps_to_zero(self):
        """RSI=50: low 분기 → RSI-50 = 0 (mid 조건 > 50 미충족)."""
        assert _apply_rsi_transform(50.0) == pytest.approx(0.0)

    def test_boundary_just_above_50(self):
        """RSI=50.01: mid 분기 → (0.01)*(19.99) = 0.1999 (미세한 양수)."""
        result = _apply_rsi_transform(50.01)
        expected = 0.01 * 19.99  # ≈ 0.1999
        assert result == pytest.approx(expected, abs=0.01)
        # 50 바로 위에서는 거의 0 (연속성)
        assert abs(result) < 0.3

    def test_boundary_69_99_vs_70(self):
        """RSI=69.99 (mid) vs RSI=70 (high) 경계 — 불연속성 허용 (의도적 설계)."""
        mid_val = _apply_rsi_transform(69.99)
        # mid: (19.99)*(0.01) ≈ 0.1999 (양수)
        high_val = _apply_rsi_transform(70.0)
        # high: -0.5 (음수)
        # RSI=70은 RSI=69.99보다 낮아야 함 (과매수 패널티)
        assert high_val < mid_val

    def test_rsi_70_strictly_negative(self):
        """RSI=70: R119 fix — -0.5 (양수 아님, RSI=50의 0과 다름)."""
        assert _apply_rsi_transform(70.0) == pytest.approx(-0.5)
        assert _apply_rsi_transform(70.0) < 0.0

    def test_rsi_0(self):
        """RSI=0: 최솟값 → 0-50 = -50."""
        assert _apply_rsi_transform(0.0) == pytest.approx(-50.0)


# ─────────────────────────────────────────────────────────────
# 보너스 단조성
# ─────────────────────────────────────────────────────────────
class TestRSIBonusMonotonicity:
    """RSI 보너스의 단조 증가/감소 패턴."""

    def test_transform_increases_50_to_60(self):
        """50~60 구간: 변환값 단조 증가 (이차함수 왼쪽 절반)."""
        prev_val = _apply_rsi_transform(50.0)  # 0.0
        for rsi in [51, 53, 55, 57, 59, 60]:
            val = _apply_rsi_transform(float(rsi))
            assert val >= prev_val, f"RSI={rsi}: {val} < prev {prev_val}"
            prev_val = val

    def test_transform_decreases_60_to_69(self):
        """60~69 구간: 변환값 단조 감소 (이차함수 오른쪽 절반)."""
        prev_val = _apply_rsi_transform(60.0)  # 100.0 (정점)
        for rsi in [61, 63, 65, 67, 69]:
            val = _apply_rsi_transform(float(rsi))
            assert val <= prev_val, f"RSI={rsi}: {val} > prev {prev_val}"
            prev_val = val

    def test_transformed_value_peaks_near_60(self):
        """변환값은 RSI=60 근처에서 최댓값."""
        values = {rsi: _apply_rsi_transform(float(rsi)) for rsi in range(45, 85)}
        max_rsi = max(values, key=values.get)
        # 변환값 최대는 mid 범위 내에서 발생 (60~65 근처)
        assert 55 <= max_rsi <= 70

    def test_overbought_penalty_monotonic(self):
        """70+ 구간: RSI 증가 시 변환값 단조 감소."""
        prev_val = _apply_rsi_transform(70.0)  # -0.5
        for rsi in [72, 75, 80, 85, 90, 95, 100]:
            val = _apply_rsi_transform(float(rsi))
            assert val < prev_val
            prev_val = val


# ─────────────────────────────────────────────────────────────
# CompositeScorer 통합 검증
# ─────────────────────────────────────────────────────────────
class TestRSIInCompositeScorer:
    """CompositeScorer에서 RSI 변환이 올바르게 적용되는지 통합 검증."""

    def test_rsi_60_beats_rsi_80(self):
        """RSI=60 (최적)이 RSI=80 (과매수)보다 높은 점수."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [60.0, 80.0]},
            index=["OPTIMAL", "OVERBOUGHT"],
        )
        result = scorer.score(df)
        assert result.loc["OPTIMAL", "rank"] < result.loc["OVERBOUGHT", "rank"]

    def test_rsi_60_beats_rsi_40(self):
        """RSI=60 (최적)이 RSI=40 (과매도)보다 높은 점수."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [60.0, 40.0]},
            index=["OPTIMAL", "OVERSOLD"],
        )
        result = scorer.score(df)
        assert result.loc["OPTIMAL", "rank"] < result.loc["OVERSOLD", "rank"]

    def test_rsi_mid_range_ordering(self):
        """mid 범위 내 RSI 변환 순서 확인.
        변환 공식 f(x)=(x-50)(70-x)는 이차함수로 60이 정점(100).
        RSI=60(100) > RSI=55(75) = RSI=65(75).
        desc 방향이므로 변환값이 큰 종목이 높은 점수."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [30.0, 40.0, 55.0, 60.0, 65.0, 75.0, 85.0]},
            index=[f"T{i}" for i in range(7)],
        )
        result = scorer.score(df)
        # RSI=60 (T3) 변환값 100이 가장 큼 → 1위
        assert result.loc["T3", "rank"] == 1
        # RSI=55 (T2)와 RSI=65 (T4)는 동점(75) → rank 2 또는 3
        assert result.loc["T2", "rank"] <= 3
        assert result.loc["T4", "rank"] <= 3

    def test_all_nan_rsi(self):
        """모든 RSI가 NaN인 경우."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [np.nan, np.nan, np.nan]},
            index=["A", "B", "C"],
        )
        result = scorer.score(df)
        assert len(result) == 3

    def test_single_rsi_value(self):
        """단일 종목 RSI."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"rsi_14": [55.0]}, index=["ONLY"])
        result = scorer.score(df)
        assert len(result) == 1
        assert result.loc["ONLY", "rank"] == 1

    def test_rsi_with_nan_mixed(self):
        """NaN 혼합 RSI."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [60.0, np.nan, 45.0, np.nan, 80.0]},
            index=[f"T{i}" for i in range(5)],
        )
        result = scorer.score(df)
        # NaN 종목은 bottom rank
        valid_ranks = result.loc[["T0", "T2", "T4"], "rank"]
        nan_ranks = result.loc[["T1", "T3"], "rank"]
        assert all(vr < nr for vr in valid_ranks for nr in nan_ranks)

    def test_rsi_identical_values(self):
        """모든 RSI가 동일한 값."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [55.0, 55.0, 55.0]},
            index=["A", "B", "C"],
        )
        result = scorer.score(df)
        # 동일 값 → rank는 method="first"로 순서대로 배정
        assert sorted(result["rank"].tolist()) == [1, 2, 3]

    def test_rsi_boundary_50_maps_to_zero(self):
        """RSI=50은 low 분기 → RSI-50=0 (mid 조건 > 50 미충족)."""
        # 직접 검증
        assert _apply_rsi_transform(50.0) == pytest.approx(0.0)
        # scorer 통합: RSI=50 vs RSI=51 (51은 양수)
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [50.0, 50.01]},
            index=["EXACT50", "JUST_ABOVE"],
        )
        result = scorer.score(df)
        # 51이 미세하게 높아야 함 (desc 방향)
        assert result.loc["JUST_ABOVE", "rank"] <= result.loc["EXACT50", "rank"]

    def test_rsi_70_scores_below_rsi_50(self):
        """R119 fix: RSI=70(과매수)이 RSI=50(중립)보다 낮은 복합점수여야 함."""
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [50.0, 70.0]},
            index=["NEUTRAL", "OVERBOUGHT"],
        )
        result = scorer.score(df)
        # RSI=50(중립)이 RSI=70(과매수)보다 높은 랭크 (낮은 rank 번호)
        assert result.loc["NEUTRAL", "rank"] < result.loc["OVERBOUGHT", "rank"], (
            f"RSI=50 rank={result.loc['NEUTRAL','rank']} should be < RSI=70 rank={result.loc['OVERBOUGHT','rank']}"
        )

    def test_minmax_rsi_transform(self):
        """minmax 정규화에서도 RSI 변환이 적용되는지 확인."""
        reg = _make_rsi_registry(method="minmax")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [40.0, 60.0, 80.0]},
            index=["LOW", "OPTIMAL", "HIGH"],
        )
        result = scorer.score(df)
        # 60이 변환 후 최대 → rank 1
        assert result.loc["OPTIMAL", "rank"] == 1

    def test_zscore_rsi_transform(self):
        """zscore 정규화에서도 RSI 변환이 적용되는지 확인."""
        reg = _make_rsi_registry(method="zscore")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [40.0, 60.0, 80.0]},
            index=["LOW", "OPTIMAL", "HIGH"],
        )
        result = scorer.score(df)
        assert result.loc["OPTIMAL", "rank"] == 1
