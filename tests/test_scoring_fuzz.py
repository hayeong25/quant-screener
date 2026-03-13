"""스코어링 함수 퍼즈 테스트 — 다양한 엣지 케이스 입력에서 크래시 방지 검증."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.scoring.timing import (
    compute_rsi,
    compute_macd_crossover,
    compute_bollinger,
    compute_adx,
    compute_timing_score,
    compute_target_price,
)
from src.scoring.sell_signals import compute_sell_signals, _compute_dynamic_profit_targets
from src.scoring.etf_scoring import compute_etf_score


class TestTimingFuzz:
    """타이밍 함수들에 다양한 엣지 입력."""

    @pytest.mark.parametrize("n", [0, 1, 5, 14, 20, 50])
    def test_compute_rsi_various_lengths(self, n):
        """다양한 길이의 시계열에서 RSI가 0~100 범위."""
        np.random.seed(42)
        if n == 0:
            ts = pd.Series(dtype=float)
            try:
                rsi = compute_rsi(ts)
                assert 0 <= rsi <= 100 or rsi == 50.0
            except (IndexError, ValueError):
                pass  # 빈 시계열 예외 허용
        else:
            ts = pd.Series(np.random.uniform(90, 110, n).cumsum())
            rsi = compute_rsi(ts)
            assert 0 <= rsi <= 100

    def test_rsi_constant_series(self):
        """상수 시계열 → RSI=50 (diff=0, gain=loss=0)."""
        ts = pd.Series([100.0] * 30)
        rsi = compute_rsi(ts)
        assert rsi == 50.0

    def test_rsi_monotonic_increase(self):
        """단조 증가 → RSI 높음."""
        ts = pd.Series(range(100, 130))
        rsi = compute_rsi(ts.astype(float))
        assert rsi > 80

    def test_rsi_monotonic_decrease(self):
        """단조 감소 → RSI 낮음."""
        ts = pd.Series(range(130, 100, -1))
        rsi = compute_rsi(ts.astype(float))
        assert rsi < 20

    @pytest.mark.parametrize("n", [0, 1, 10, 35, 50])
    def test_macd_various_lengths(self, n):
        """MACD 크로스오버 — 다양한 길이."""
        np.random.seed(42)
        ts = pd.Series(np.random.uniform(100, 110, n)) if n > 0 else pd.Series(dtype=float)
        h1, h2 = compute_macd_crossover(ts)
        assert isinstance(h1, float) and isinstance(h2, float)
        assert not math.isnan(h1) and not math.isnan(h2)

    @pytest.mark.parametrize("n", [0, 1, 10, 20, 50])
    def test_bollinger_various_lengths(self, n):
        """볼린저 밴드 — 다양한 길이."""
        np.random.seed(42)
        ts = pd.Series(np.random.uniform(100, 110, n)) if n > 0 else pd.Series(dtype=float)
        upper, middle, lower = compute_bollinger(ts)
        assert isinstance(upper, float)
        if n >= 20:
            assert upper >= middle >= lower

    def test_timing_score_with_nan(self):
        """NaN 포함 시계열에서 타이밍 점수."""
        np.random.seed(42)
        ts = pd.Series(np.random.uniform(90, 110, 100).cumsum())
        ts.iloc[10] = np.nan
        ts.iloc[50] = np.nan
        label, score, _, _ = compute_timing_score(ts)
        assert isinstance(score, int)
        assert isinstance(label, str) and len(label) > 0

    def test_timing_score_extreme_vol(self):
        """극단적 변동성 시계열."""
        np.random.seed(42)
        ts = pd.Series([100, 200, 50, 300, 10, 500, 20, 400, 30, 350] * 10, dtype=float)
        label, score, _, _ = compute_timing_score(ts)
        assert isinstance(score, int)

    def test_target_price_with_short_series(self):
        """짧은 시계열 → None."""
        ts = pd.Series([100.0] * 10)
        result = compute_target_price(ts, 3, 1400.0)
        assert result is None

    def test_target_price_normal(self):
        """정상 시계열 → 양수 목표가."""
        np.random.seed(42)
        ts = pd.Series(np.random.uniform(95, 105, 50).cumsum())
        result = compute_target_price(ts, 3, 1400.0)
        assert result is None or result > 0


class TestSellSignalsFuzz:
    """매도 시그널 퍼즈 테스트."""

    def test_sell_signals_constant(self):
        """상수 시계열 → 크래시 없음."""
        ts = pd.Series([100.0] * 100)
        result = compute_sell_signals(ts, cost_price=100.0)
        assert hasattr(result, "reasons")
        assert hasattr(result, "urgency")
        assert isinstance(result.urgency, int)

    def test_sell_signals_with_nan(self):
        """NaN 포함."""
        np.random.seed(42)
        ts = pd.Series(np.random.uniform(90, 110, 100))
        ts.iloc[5] = np.nan
        ts.iloc[30] = np.nan
        result = compute_sell_signals(ts, cost_price=100.0)
        assert hasattr(result, "reasons")
        assert isinstance(result.urgency, int)

    def test_dynamic_profit_target_short(self):
        """짧은 시계열 → 기본값."""
        ts = pd.Series([100.0] * 20)
        partial, target, trailing = _compute_dynamic_profit_targets(ts)
        assert partial > 0
        assert target > partial
        assert trailing > 0

    def test_dynamic_profit_target_high_vol(self):
        """고변동성 시계열 → 넓은 목표."""
        np.random.seed(42)
        ts = pd.Series(np.random.uniform(50, 150, 200))
        partial, target, trailing = _compute_dynamic_profit_targets(ts)
        assert partial > 0
        assert target > 0
        assert trailing > 0


class TestETFScoreFuzz:
    """ETF 스코어 엣지 케이스."""

    @pytest.mark.parametrize("div_yield,vol,ret_3m,beta,expected_min,expected_max", [
        (0.05, 0.15, 10.0, 0.8, 0, 100),       # 정상
        (0.0, 0.0, 0.0, None, -50, 100),         # 모두 0
        (1.0, 0.0, 100.0, 0.5, 0, 100),          # 극단 양수
        (0.0, 1.0, -50.0, 2.0, -50, 100),        # 극단 음수
        (float("nan"), 0.15, 10.0, 0.8, -50, 100),  # NaN 배당
        (0.05, float("nan"), 10.0, None, -50, 100),  # NaN 변동성
        (0.05, 0.15, float("nan"), 1.5, -50, 100),   # NaN 수익률
        (0.05, 0.15, 10.0, float("nan"), -50, 100),  # NaN 베타
        (0.05, 0.15, 10.0, -0.5, -50, 100),      # 인버스 ETF
        (0.05, 0.15, 10.0, "invalid", -50, 100),  # 문자열 베타
    ])
    def test_compute_etf_score_parametric(self, div_yield, vol, ret_3m, beta, expected_min, expected_max):
        """다양한 입력 조합에서 점수가 유한한 값."""
        score = compute_etf_score(div_yield, vol, ret_3m, beta)
        assert isinstance(score, float)
        assert math.isfinite(score)

    def test_inverse_etf_heavily_penalized(self):
        """인버스 ETF (beta<0) → 대폭 감점."""
        normal = compute_etf_score(0.05, 0.15, 10.0, 0.8)
        inverse = compute_etf_score(0.05, 0.15, 10.0, -0.5)
        assert inverse < normal - 15  # 20점 이상 차이
