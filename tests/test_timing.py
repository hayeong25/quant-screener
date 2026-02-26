"""타이밍 분석 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.timing import (
    compute_rsi,
    compute_macd_crossover,
    compute_bollinger,
    compute_timing_score,
    timing_score_to_label,
)


class TestComputeRSI:
    def test_rsi_range(self):
        np.random.seed(42)
        ts = pd.Series(np.cumsum(np.random.randn(100)) + 100)
        rsi = compute_rsi(ts)
        assert 0 <= rsi <= 100

    def test_rsi_strong_uptrend(self):
        ts = pd.Series(range(100, 130))  # 꾸준한 상승
        rsi = compute_rsi(ts)
        assert rsi > 70

    def test_rsi_strong_downtrend(self):
        ts = pd.Series(range(130, 100, -1))  # 꾸준한 하락
        rsi = compute_rsi(ts)
        assert rsi < 30


class TestComputeMACD:
    def test_macd_returns_two_floats(self):
        np.random.seed(42)
        ts = pd.Series(np.cumsum(np.random.randn(50)) + 100)
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert isinstance(hist_now, float)
        assert isinstance(hist_prev, float)

    def test_macd_short_series_returns_zeros(self):
        ts = pd.Series([100, 101, 102])
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert hist_now == 0.0
        assert hist_prev == 0.0


class TestComputeBollinger:
    def test_bollinger_valid_bands(self):
        np.random.seed(42)
        ts = pd.Series(np.cumsum(np.random.randn(30)) + 100)
        upper, middle, lower = compute_bollinger(ts)
        assert upper > middle > lower

    def test_bollinger_short_series_returns_zeros(self):
        ts = pd.Series([100, 101, 102])
        upper, middle, lower = compute_bollinger(ts)
        assert upper == 0.0 and middle == 0.0 and lower == 0.0


class TestComputeTimingScore:
    def test_short_series_returns_unknown(self):
        ts = pd.Series([100, 101, 102])
        label, score, rsi, ma20_dist = compute_timing_score(ts)
        assert label == "판단 불가"
        assert score == 0

    def test_valid_series_returns_valid_label(self):
        np.random.seed(42)
        ts = pd.Series(np.cumsum(np.random.randn(60)) + 100)
        label, score, rsi, ma20_dist = compute_timing_score(ts)
        assert label in ["지금 매수", "매수 괜찮음", "중립", "조금 대기", "대기 권장"]
        assert 0 <= rsi <= 100


class TestTimingScoreToLabel:
    def test_label_mapping(self):
        assert timing_score_to_label(3) == "지금 매수"
        assert timing_score_to_label(2) == "지금 매수"
        assert timing_score_to_label(1) == "매수 괜찮음"
        assert timing_score_to_label(0) == "중립"
        assert timing_score_to_label(-1) == "조금 대기"
        assert timing_score_to_label(-2) == "대기 권장"
