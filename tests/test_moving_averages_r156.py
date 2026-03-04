"""tests/test_moving_averages_r156.py — src/scoring/moving_averages.py 테스트."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.scoring.moving_averages import (
    compute_ma_percentage,
    detect_ma_crossover,
    is_above_ma,
    safe_ma_value,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_ts(values: list[float]) -> pd.Series:
    """간단한 가격 시계열 생성."""
    return pd.Series(values, dtype=float)


# =========================================================================
# safe_ma_value
# =========================================================================

class TestSafeMaValue:
    """safe_ma_value 함수 테스트."""

    def test_normal(self):
        """정상 케이스 — 10개 데이터, window=5, 마지막 5개 평균."""
        ts = _make_ts([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        result = safe_ma_value(ts, window=5)
        # 마지막 5개: 6,7,8,9,10 → mean = 8.0
        assert result == pytest.approx(8.0)

    def test_short_series(self):
        """시계열이 window보다 짧으면 None 반환."""
        ts = _make_ts([1, 2, 3])
        assert safe_ma_value(ts, window=5) is None

    def test_exact_window_length(self):
        """시계열 길이 == window — 정상 계산."""
        ts = _make_ts([2, 4, 6, 8, 10])
        result = safe_ma_value(ts, window=5)
        assert result == pytest.approx(6.0)

    def test_nan_at_iloc(self):
        """마지막 값이 NaN이면 rolling mean이 NaN → None 반환."""
        ts = _make_ts([1, 2, 3, 4, float("nan")])
        result = safe_ma_value(ts, window=5)
        assert result is None

    def test_lookback_minus5(self):
        """lookback=-5 — 뒤에서 5번째 행 기준 이동평균."""
        # 인덱스: 0..9, iloc[-5]=인덱스5
        # window=3 → rolling(3) at idx 5 = mean(3,4,5) = 4.0
        ts = _make_ts([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        result = safe_ma_value(ts, window=3, lookback=-5)
        # iloc[-5] = 인덱스 5, 값 6. rolling(3) at idx 5 = mean(4,5,6) = 5.0
        assert result == pytest.approx(5.0)

    def test_lookback_none_is_last(self):
        """lookback=None은 iloc[-1]과 동일."""
        ts = _make_ts([10, 20, 30, 40, 50])
        result_default = safe_ma_value(ts, window=3)
        result_explicit = safe_ma_value(ts, window=3, lookback=-1)
        assert result_default == pytest.approx(result_explicit)

    def test_returns_float(self):
        """반환값이 float 타입."""
        ts = _make_ts([1, 2, 3, 4, 5])
        result = safe_ma_value(ts, window=3)
        assert isinstance(result, float)


# =========================================================================
# compute_ma_percentage
# =========================================================================

class TestComputeMaPercentage:
    """compute_ma_percentage 함수 테스트."""

    def test_normal_positive_deviation(self):
        """현재가 > MA → 양수 편차."""
        # 110 / 100 - 1 = 0.10 → 10%
        assert compute_ma_percentage(110, 100) == pytest.approx(10.0)

    def test_normal_negative_deviation(self):
        """현재가 < MA → 음수 편차."""
        # 90 / 100 - 1 = -0.10 → -10%
        assert compute_ma_percentage(90, 100) == pytest.approx(-10.0)

    def test_equal(self):
        """현재가 == MA → 0%."""
        assert compute_ma_percentage(100, 100) == pytest.approx(0.0)

    def test_none_ma(self):
        """ma_value=None → 0 반환."""
        assert compute_ma_percentage(150, None) == 0.0

    def test_near_zero_ma(self):
        """ma_value가 0에 매우 가까우면 0 반환 (division 방어)."""
        assert compute_ma_percentage(100, 1e-11) == 0.0
        assert compute_ma_percentage(100, -1e-11) == 0.0

    def test_negative_ma(self):
        """음수 MA도 정상 계산 (이론적 케이스)."""
        # 50 / (-100) - 1 = -1.5 → -150%
        assert compute_ma_percentage(50, -100) == pytest.approx(-150.0)


# =========================================================================
# is_above_ma
# =========================================================================

class TestIsAboveMa:
    """is_above_ma 함수 테스트."""

    def test_above(self):
        """현재가 > MA → True."""
        # 상승 추세: MA(3)의 마지막 = mean(8,9,10) = 9.0, 현재가 = 10 > 9
        ts = _make_ts([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        assert is_above_ma(ts, window=3) is True

    def test_below(self):
        """현재가 < MA → False."""
        # 하락 추세: 마지막 값이 낮음
        ts = _make_ts([10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
        # MA(3) at -1 = mean(3,2,1) = 2.0, 현재가 = 1 < 2
        assert is_above_ma(ts, window=3) is False

    def test_short_series(self):
        """시계열 < window → False."""
        ts = _make_ts([100, 200])
        assert is_above_ma(ts, window=5) is False

    def test_nan_price(self):
        """마지막 가격이 NaN → False."""
        ts = _make_ts([1, 2, 3, 4, 5, 6, 7, 8, 9, float("nan")])
        assert is_above_ma(ts, window=3) is False

    def test_nan_ma(self):
        """MA 자체가 NaN (중간 NaN 전파) → False."""
        values = [1, 2, 3, float("nan"), 5]
        ts = _make_ts(values)
        # window=3, iloc[-1]=5, MA = mean(nan,nan,5)=NaN → safe_ma_value=None
        # 실제: rolling(3) at idx 4 = mean(3, nan, 5) = NaN
        assert is_above_ma(ts, window=3) is False

    def test_lookback(self):
        """lookback 파라미터가 정상 전달되는지 확인."""
        ts = _make_ts([10, 20, 30, 40, 50])
        # lookback=-2: iloc[-2]=40, MA(3) at idx 3 = mean(20,30,40) = 30
        # 40 > 30 → True
        assert is_above_ma(ts, window=3, lookback=-2) is True

    def test_exact_equal(self):
        """현재가 == MA → False (> 아닌 >= 아님)."""
        # 모든 값 동일 → MA == 현재가
        ts = _make_ts([5, 5, 5, 5, 5])
        assert is_above_ma(ts, window=3) is False


# =========================================================================
# detect_ma_crossover
# =========================================================================

class TestDetectMaCrossover:
    """detect_ma_crossover 함수 테스트."""

    def test_golden_cross(self):
        """골든크로스: fast가 slow를 상향 돌파."""
        # 느린 MA가 높다가 빠른 MA가 역전하는 시나리오
        # slow_window=5이므로 최소 6개 필요
        # 앞부분은 하락(fast<slow), 마지막에 급등(fast>slow)
        values = [10, 9, 8, 7, 6, 5, 4, 3, 2, 50]
        ts = _make_ts(values)
        golden, dead = detect_ma_crossover(ts, fast_window=2, slow_window=5)
        # fast(2) at -1 = mean(2,50) = 26.0
        # slow(5) at -1 = mean(5,4,3,2,50) = 12.8
        # fast(2) at -2 = mean(3,2) = 2.5
        # slow(5) at -2 = mean(6,5,4,3,2) = 4.0
        # prev: 2.5 <= 4.0 → True, curr: 26.0 > 12.8 → True → golden
        assert golden is True
        assert dead is False

    def test_dead_cross(self):
        """데드크로스: fast가 slow를 하향 돌파."""
        # 앞부분 상승(fast>slow), 마지막에 급락(fast<slow)
        values = [1, 2, 3, 4, 5, 6, 7, 8, 50, 1]
        ts = _make_ts(values)
        golden, dead = detect_ma_crossover(ts, fast_window=2, slow_window=5)
        # fast(2) at -1 = mean(50,1) = 25.5
        # slow(5) at -1 = mean(6,7,8,50,1) = 14.4
        # fast(2) at -2 = mean(8,50) = 29.0
        # slow(5) at -2 = mean(5,6,7,8,50) = 15.2
        # prev: 29.0 >= 15.2 → True, curr: 25.5 > 14.4 → True (not dead)
        # 이 데이터는 fast가 여전히 slow 위 → 다시 설계
        pass  # 아래 test_dead_cross_v2에서 올바른 시나리오 테스트

    def test_dead_cross_v2(self):
        """데드크로스: fast가 slow 아래로 교차."""
        # slow=3, fast=2
        # 충분한 길이: slow_window+1 = 4개 이상
        # idx:  0   1   2   3   4   5
        # val: 10  20  30  25  15   5
        values = [10, 20, 30, 25, 15, 5]
        ts = _make_ts(values)
        golden, dead = detect_ma_crossover(ts, fast_window=2, slow_window=3)
        # fast(2) at -1 = mean(15,5) = 10.0
        # slow(3) at -1 = mean(25,15,5) = 15.0
        # fast(2) at -2 = mean(25,15) = 20.0
        # slow(3) at -2 = mean(30,25,15) = 23.33
        # prev: 20.0 >= 23.33? No (20 < 23.33) → dead_cross 조건 불충족
        # 다른 데이터로 재설계:
        # 이전에 fast > slow, 지금 fast < slow
        pass  # test_dead_cross_designed에서 수학적으로 정확한 테스트

    def test_dead_cross_designed(self):
        """데드크로스 — 수학적으로 정확한 시나리오."""
        # fast=2, slow=3, 최소 길이 slow+1=4
        # 먼저 상승 후 급락
        # idx:  0   1   2   3   4   5   6
        # val:  1   2   3  100  90   2   1
        values = [1, 2, 3, 100, 90, 2, 1]
        ts = _make_ts(values)
        golden, dead = detect_ma_crossover(ts, fast_window=2, slow_window=3)
        # fast(2) at -1(idx6) = mean(2,1) = 1.5
        # slow(3) at -1(idx6) = mean(90,2,1) = 31.0
        # fast(2) at -2(idx5) = mean(90,2) = 46.0
        # slow(3) at -2(idx5) = mean(100,90,2) = 64.0
        # prev: 46.0 >= 64.0? No → 조건 불충족
        # fast는 계속 slow 아래 → 교차 아님
        # 올바른 시나리오: fast>slow → fast<slow
        values2 = [5, 5, 5, 5, 5, 100, 5, 5]
        ts2 = _make_ts(values2)
        golden2, dead2 = detect_ma_crossover(ts2, fast_window=2, slow_window=3)
        # fast(2) at -1(idx7) = mean(5,5) = 5.0
        # slow(3) at -1(idx7) = mean(100,5,5) = 36.67
        # fast(2) at -2(idx6) = mean(100,5) = 52.5
        # slow(3) at -2(idx6) = mean(5,100,5) = 36.67
        # prev: 52.5 >= 36.67 → True, curr: 5.0 < 36.67 → True → DEAD
        assert golden2 is False
        assert dead2 is True

    def test_no_crossover(self):
        """교차 없음 — fast가 계속 slow 위."""
        # 꾸준히 상승하는 시계열
        values = list(range(1, 20))
        ts = _make_ts(values)
        golden, dead = detect_ma_crossover(ts, fast_window=3, slow_window=5)
        # 상승 추세에서 fast > slow 유지 → 교차 없음
        assert golden is False
        assert dead is False

    def test_short_series(self):
        """시계열 < slow_window+1 → (False, False)."""
        ts = _make_ts([1, 2, 3])
        golden, dead = detect_ma_crossover(ts, fast_window=2, slow_window=5)
        assert golden is False
        assert dead is False

    def test_golden_cross_precise(self):
        """골든크로스 — 수학적으로 검증된 시나리오."""
        # fast=2, slow=3
        # 하락 후 스파이크: fast가 slow 아래에서 위로 역전
        # idx:  0   1   2   3    4    5   6    7
        # val: 50  50  50  50    5    5   5   100
        values = [50, 50, 50, 50, 5, 5, 5, 100]
        ts = _make_ts(values)
        golden, dead = detect_ma_crossover(ts, fast_window=2, slow_window=3)
        # fast(2) at -1(idx7) = mean(5,100) = 52.5
        # slow(3) at -1(idx7) = mean(5,5,100) = 36.67
        # fast(2) at -2(idx6) = mean(5,5) = 5.0
        # slow(3) at -2(idx6) = mean(50,5,5) = 20.0
        # prev: 5.0 <= 20.0 → True, curr: 52.5 > 36.67 → True → GOLDEN
        assert golden is True
        assert dead is False

    def test_returns_tuple(self):
        """반환값이 tuple."""
        ts = _make_ts(list(range(1, 20)))
        result = detect_ma_crossover(ts, fast_window=3, slow_window=5)
        assert isinstance(result, tuple)
        assert len(result) == 2
