"""R154 Property-Based 테스트 — hypothesis 기반 자동 경계값 탐색."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hypothesis import given, settings, assume
from hypothesis import strategies as st


# ── 1) Normalizer 수학적 속성 ─────────────────────────────────────

class TestNormalizerProperties:
    """Normalizer의 수학적 불변량을 property-based로 검증."""

    finite_floats = st.floats(
        min_value=-1e12, max_value=1e12,
        allow_nan=False, allow_infinity=False,
    )

    @given(data=st.lists(finite_floats, min_size=2, max_size=100))
    @settings(max_examples=200)
    def test_percentile_rank_in_0_100(self, data):
        """percentile_rank 출력은 항상 (0, 100] 범위."""
        from src.scoring.normalizer import Normalizer

        s = pd.Series(data)
        result = Normalizer.percentile_rank(s)
        valid = result.dropna()
        if not valid.empty:
            assert valid.min() >= 0, f"min={valid.min()}"
            assert valid.max() <= 100 + 1e-10, f"max={valid.max()}"

    @given(data=st.lists(finite_floats, min_size=2, max_size=100))
    @settings(max_examples=200)
    def test_minmax_in_0_1(self, data):
        """minmax 출력은 항상 [0, 1] 범위."""
        from src.scoring.normalizer import Normalizer

        s = pd.Series(data)
        result = Normalizer.minmax(s)
        valid = result.dropna()
        if not valid.empty:
            assert valid.min() >= -1e-10, f"min={valid.min()}"
            assert valid.max() <= 1.0 + 1e-10, f"max={valid.max()}"

    @given(data=st.lists(finite_floats, min_size=3, max_size=100))
    @settings(max_examples=200)
    def test_zscore_mean_near_zero(self, data):
        """zscore 출력의 평균은 0에 수렴."""
        from src.scoring.normalizer import Normalizer

        s = pd.Series(data)
        assume(len(set(data)) >= 2)  # 동일값 제외
        result = Normalizer.zscore(s)
        valid = result.dropna()
        if not valid.empty:
            assert abs(valid.mean()) < 1e-3, f"mean={valid.mean()}"  # 극대값(~1e12)에서 부동소수점 정밀도 허용

    @given(data=st.lists(finite_floats, min_size=2, max_size=50))
    @settings(max_examples=200)
    def test_percentile_rank_monotone(self, data):
        """a > b → percentile_rank(a) >= percentile_rank(b)."""
        from src.scoring.normalizer import Normalizer

        s = pd.Series(data)
        result = Normalizer.percentile_rank(s)
        # 정렬된 인덱스에서 확인
        sorted_idx = s.argsort()
        sorted_result = result.iloc[sorted_idx].values
        for i in range(len(sorted_result) - 1):
            if not (np.isnan(sorted_result[i]) or np.isnan(sorted_result[i + 1])):
                assert sorted_result[i] <= sorted_result[i + 1] + 1e-10

    @given(data=st.lists(finite_floats, min_size=2, max_size=50))
    @settings(max_examples=100)
    def test_winsorize_preserves_length(self, data):
        """winsorize 후 길이가 동일."""
        from src.scoring.normalizer import Normalizer

        s = pd.Series(data)
        result = Normalizer.winsorize(s)
        assert len(result) == len(s)


# ── 2) RSI 범위 보장 ─────────────────────────────────────────────

class TestRSIProperties:
    """RSI [0, 100] 범위 및 극한 동작."""

    positive_floats = st.floats(
        min_value=0.01, max_value=1e6,
        allow_nan=False, allow_infinity=False,
    )

    @given(
        prices=st.lists(positive_floats, min_size=20, max_size=300),
        period=st.integers(min_value=2, max_value=30),
    )
    @settings(max_examples=300)
    def test_rsi_always_in_0_100(self, prices, period):
        """RSI는 항상 [0, 100] 범위."""
        from src.factors.momentum import MomentumFactors

        s = pd.Series(prices)
        result = MomentumFactors.rsi(s, period=period)
        valid = result.dropna()
        if not valid.empty:
            assert valid.min() >= -1e-10, f"RSI<0: {valid.min()}"
            assert valid.max() <= 100 + 1e-10, f"RSI>100: {valid.max()}"

    @given(n=st.integers(min_value=30, max_value=200))
    @settings(max_examples=50)
    def test_rsi_monotone_up_high(self, n):
        """엄격 단조증가 → RSI ≈ 100."""
        from src.factors.momentum import MomentumFactors

        prices = pd.Series(range(1, n + 1), dtype=float)
        result = MomentumFactors.rsi(prices, period=14)
        valid = result.dropna()
        if not valid.empty:
            assert valid.iloc[-1] >= 99.0

    @given(n=st.integers(min_value=30, max_value=200))
    @settings(max_examples=50)
    def test_rsi_constant_is_50(self, n):
        """상수 시계열 → RSI = 50."""
        from src.factors.momentum import MomentumFactors

        prices = pd.Series([100.0] * n)
        result = MomentumFactors.rsi(prices, period=14)
        valid = result.dropna()
        if not valid.empty:
            assert valid.iloc[-1] == pytest.approx(50.0, abs=0.1)

    @given(
        prices=st.lists(positive_floats, min_size=20, max_size=100),
    )
    @settings(max_examples=100)
    def test_rsi_no_inf_or_nan_in_valid_range(self, prices):
        """유효 입력 (양수, 충분한 길이)에서 inf/nan 없음."""
        from src.factors.momentum import MomentumFactors

        s = pd.Series(prices)
        result = MomentumFactors.rsi(s, period=14)
        # min_periods=14 이후로는 유효값이어야 함
        if len(prices) > 14:
            tail = result.iloc[14:]
            assert not tail.isna().any(), "NaN in valid range"
            assert np.isfinite(tail).all(), "inf in valid range"


# ── 3) apply_constraints 불변량 ───────────────────────────────────

class TestConstraintsProperties:
    """포트폴리오 제약조건의 수학적 불변량."""

    @given(
        n=st.integers(min_value=1, max_value=30),
        max_pos=st.floats(min_value=0.03, max_value=0.5),
        seed=st.integers(min_value=0, max_value=2**31),
    )
    @settings(max_examples=200)
    def test_weights_sum_to_1(self, n, max_pos, seed):
        """apply_constraints 후 비중 합 = 1.0."""
        from src.portfolio.constructor import PortfolioConstructor

        rng = np.random.default_rng(seed)
        pc = PortfolioConstructor.__new__(PortfolioConstructor)
        pc._top_n = max(n, 1)
        pc._max_position = max_pos
        pc._max_sector_weight = 0.25

        raw_w = rng.dirichlet(np.ones(n))
        df = pd.DataFrame(
            {"weight": raw_w, "composite_score": rng.uniform(0, 100, n)},
            index=[f"T{i}" for i in range(n)],
        )
        result = pc.apply_constraints(df)
        assert result["weight"].sum() == pytest.approx(1.0, abs=0.01)

    @given(
        n=st.integers(min_value=2, max_value=20),
        max_pos=st.floats(min_value=0.03, max_value=0.5),
        seed=st.integers(min_value=0, max_value=2**31),
    )
    @settings(max_examples=200)
    def test_weights_non_negative(self, n, max_pos, seed):
        """apply_constraints 후 모든 비중 >= 0."""
        from src.portfolio.constructor import PortfolioConstructor

        rng = np.random.default_rng(seed)
        pc = PortfolioConstructor.__new__(PortfolioConstructor)
        pc._top_n = max(n, 1)
        pc._max_position = max_pos
        pc._max_sector_weight = 0.25

        raw_w = rng.dirichlet(np.ones(n))
        df = pd.DataFrame(
            {"weight": raw_w, "composite_score": rng.uniform(0, 100, n)},
            index=[f"T{i}" for i in range(n)],
        )
        result = pc.apply_constraints(df)
        assert (result["weight"] >= -1e-12).all()

    @given(
        n=st.integers(min_value=2, max_value=20),
        seed=st.integers(min_value=0, max_value=2**31),
    )
    @settings(max_examples=100)
    def test_weights_no_nan(self, n, seed):
        """apply_constraints 후 NaN 없음."""
        from src.portfolio.constructor import PortfolioConstructor

        rng = np.random.default_rng(seed)
        pc = PortfolioConstructor.__new__(PortfolioConstructor)
        pc._top_n = max(n, 1)
        pc._max_position = 0.10
        pc._max_sector_weight = 0.25

        raw_w = rng.dirichlet(np.ones(n))
        df = pd.DataFrame(
            {"weight": raw_w, "composite_score": rng.uniform(0, 100, n)},
            index=[f"T{i}" for i in range(n)],
        )
        result = pc.apply_constraints(df)
        assert not result["weight"].isna().any()
