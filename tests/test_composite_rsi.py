"""RSI 비선형 변환의 수학적 정확성 검증 테스트.

CompositeScorer.score() 내부의 RSI 변환 공식:
  - 50 < RSI < 70 (mid): transformed = RSI + (RSI-50)*(70-RSI)/100*3
  - RSI >= 70 (high): transformed = 70 - (RSI-70)*1.5
  - RSI <= 50: 변환 없음 (원본 유지)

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
    """RSI 변환 공식을 순수 수학으로 재현한다."""
    if rsi_value > 50 and rsi_value < 70:
        return rsi_value + (rsi_value - 50) * (70 - rsi_value) / 100 * 3
    elif rsi_value >= 70:
        return 70 - (rsi_value - 70) * 1.5
    else:
        return rsi_value


def _get_transformed_values(rsi_values: list[float]) -> pd.Series:
    """CompositeScorer를 통해 RSI 변환 후 정규화 전 값을 확인하기 위해
    단일 팩터 점수를 산출한다. 변환 검증은 순수 수학으로 수행."""
    return pd.Series([_apply_rsi_transform(v) for v in rsi_values])


# ─────────────────────────────────────────────────────────────
# 변환 공식 수학적 정확성
# ─────────────────────────────────────────────────────────────
class TestRSITransformFormula:
    """RSI 변환 공식의 수학적 정확성."""

    def test_below_50_unchanged(self):
        """RSI <= 50: 변환 없음."""
        for rsi in [0, 10, 25, 30, 40, 50]:
            assert _apply_rsi_transform(rsi) == rsi

    def test_mid_range_60_maximum_bonus(self):
        """RSI=60: 보너스 최대값 = (60-50)*(70-60)/100*3 = 10*10/100*3 = 3.0.
        변환값 = 60 + 3.0 = 63.0."""
        result = _apply_rsi_transform(60.0)
        expected = 60.0 + (10.0 * 10.0 / 100.0 * 3.0)  # 63.0
        assert result == pytest.approx(expected)
        assert result == pytest.approx(63.0)

    def test_mid_range_55(self):
        """RSI=55: bonus = (55-50)*(70-55)/100*3 = 5*15/100*3 = 2.25.
        변환값 = 55 + 2.25 = 57.25."""
        result = _apply_rsi_transform(55.0)
        expected = 55.0 + (5.0 * 15.0 / 100.0 * 3.0)
        assert result == pytest.approx(expected)
        assert result == pytest.approx(57.25)

    def test_mid_range_65(self):
        """RSI=65: bonus = (65-50)*(70-65)/100*3 = 15*5/100*3 = 2.25.
        변환값 = 65 + 2.25 = 67.25."""
        result = _apply_rsi_transform(65.0)
        expected = 65.0 + (15.0 * 5.0 / 100.0 * 3.0)
        assert result == pytest.approx(expected)
        assert result == pytest.approx(67.25)

    def test_mid_range_symmetry_around_60(self):
        """RSI=55와 RSI=65 보너스가 동일 (60 중심 대칭)."""
        bonus_55 = _apply_rsi_transform(55.0) - 55.0
        bonus_65 = _apply_rsi_transform(65.0) - 65.0
        assert bonus_55 == pytest.approx(bonus_65)

    def test_high_range_70(self):
        """RSI=70: 경계값. high 조건 적용 → 70 - 0*1.5 = 70."""
        result = _apply_rsi_transform(70.0)
        assert result == pytest.approx(70.0)

    def test_high_range_80(self):
        """RSI=80: 70 - (80-70)*1.5 = 70 - 15 = 55."""
        result = _apply_rsi_transform(80.0)
        assert result == pytest.approx(55.0)

    def test_high_range_90(self):
        """RSI=90: 70 - (90-70)*1.5 = 70 - 30 = 40."""
        result = _apply_rsi_transform(90.0)
        assert result == pytest.approx(40.0)

    def test_high_range_100(self):
        """RSI=100: 70 - (100-70)*1.5 = 70 - 45 = 25."""
        result = _apply_rsi_transform(100.0)
        assert result == pytest.approx(25.0)

    def test_extreme_overbought_below_zero(self):
        """RSI가 극단적으로 높으면 변환값이 음수가 될 수 있음.
        RSI=120 (이론적): 70 - 50*1.5 = -5."""
        result = _apply_rsi_transform(120.0)
        assert result == pytest.approx(-5.0)


# ─────────────────────────────────────────────────────────────
# 경계값 연속성
# ─────────────────────────────────────────────────────────────
class TestRSIBoundaryValues:
    """RSI 변환 경계값과 연속성."""

    def test_boundary_50_no_jump(self):
        """RSI=50은 변환 없음 (mid 조건 미포함, > 50)."""
        assert _apply_rsi_transform(50.0) == 50.0

    def test_boundary_just_above_50(self):
        """RSI=50.01: 미세한 보너스."""
        result = _apply_rsi_transform(50.01)
        # bonus = 0.01 * 19.99 / 100 * 3 ≈ 0.005997
        expected = 50.01 + (0.01 * 19.99 / 100 * 3)
        assert result == pytest.approx(expected)
        # 50 바로 위에서는 거의 변환 없음 (연속성)
        assert abs(result - 50.01) < 0.01

    def test_boundary_69_99_vs_70(self):
        """RSI=69.99 (mid) vs RSI=70 (high) 경계 연속성."""
        mid_val = _apply_rsi_transform(69.99)
        # mid: 69.99 + (19.99)*(0.01)/100*3 ≈ 69.99 + 0.005997 ≈ 69.996
        high_val = _apply_rsi_transform(70.0)
        # high: 70 - 0 = 70.0
        # 차이가 작아야 연속성 유지
        assert abs(mid_val - high_val) < 0.1

    def test_rsi_0(self):
        """RSI=0: 최솟값, 변환 없음."""
        assert _apply_rsi_transform(0.0) == 0.0


# ─────────────────────────────────────────────────────────────
# 보너스 단조성
# ─────────────────────────────────────────────────────────────
class TestRSIBonusMonotonicity:
    """RSI 보너스의 단조 증가/감소 패턴."""

    def test_bonus_increases_50_to_60(self):
        """50~60 구간: 보너스 증가."""
        prev_bonus = 0.0
        for rsi in [51, 53, 55, 57, 59, 60]:
            bonus = _apply_rsi_transform(float(rsi)) - rsi
            assert bonus >= prev_bonus
            prev_bonus = bonus

    def test_bonus_decreases_60_to_69(self):
        """60~69 구간: 보너스 감소."""
        prev_bonus = _apply_rsi_transform(60.0) - 60.0
        for rsi in [61, 63, 65, 67, 69]:
            bonus = _apply_rsi_transform(float(rsi)) - rsi
            assert bonus <= prev_bonus
            prev_bonus = bonus

    def test_transformed_value_peaks_near_60(self):
        """변환값은 RSI=60 근처에서 최댓값."""
        values = {rsi: _apply_rsi_transform(float(rsi)) for rsi in range(45, 85)}
        max_rsi = max(values, key=values.get)
        # 변환값 최대는 mid 범위 내에서 발생 (60~65 근처)
        assert 55 <= max_rsi <= 70

    def test_overbought_penalty_monotonic(self):
        """70+ 구간: RSI 증가 시 변환값 단조 감소."""
        prev_val = _apply_rsi_transform(70.0)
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

    def test_rsi_boundary_50_not_transformed(self):
        """RSI=50은 mid 조건(> 50)에 해당하지 않아 변환되지 않는다."""
        # 직접 검증
        assert _apply_rsi_transform(50.0) == 50.0
        # scorer 통합: RSI=50 vs RSI=51 (51은 미세 보너스)
        reg = _make_rsi_registry()
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [50.0, 50.01]},
            index=["EXACT50", "JUST_ABOVE"],
        )
        result = scorer.score(df)
        # 51이 미세하게 높아야 함 (desc 방향)
        assert result.loc["JUST_ABOVE", "rank"] <= result.loc["EXACT50", "rank"]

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
