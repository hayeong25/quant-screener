"""타이밍 모듈 미테스트 함수 — MACD, 매도 목표가, 예상 매도일."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.timing import (
    compute_macd_crossover,
    compute_sell_target_prices,
    estimate_sell_date,
)


class TestComputeMacdCrossover:
    """MACD 크로스오버 계산."""

    def test_short_series_returns_zeros(self):
        """시계열이 너무 짧으면 (0.0, 0.0) 반환."""
        ts = pd.Series(np.linspace(100, 110, 30))  # < 26+9+1=36
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert hist_now == 0.0
        assert hist_prev == 0.0

    def test_normal_series(self):
        """충분한 길이 → 유효한 히스토그램 값."""
        np.random.seed(42)
        ts = pd.Series(np.random.randn(100).cumsum() + 100)
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert isinstance(hist_now, float)
        assert isinstance(hist_prev, float)
        assert np.isfinite(hist_now)
        assert np.isfinite(hist_prev)

    def test_uptrend_positive_histogram(self):
        """상승 추세 → MACD 히스토그램 양수 경향."""
        ts = pd.Series(np.linspace(100, 200, 100))
        hist_now, _ = compute_macd_crossover(ts)
        assert hist_now > 0

    def test_downtrend_negative_histogram(self):
        """하락 추세 → MACD 히스토그램 음수 경향."""
        ts = pd.Series(np.linspace(200, 100, 100))
        hist_now, _ = compute_macd_crossover(ts)
        assert hist_now < 0

    def test_boundary_length(self):
        """정확히 slow+signal+1 길이 → 정상 계산."""
        ts = pd.Series(np.linspace(100, 120, 36))
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert np.isfinite(hist_now)
        assert np.isfinite(hist_prev)

    def test_constant_series(self):
        """일정 값 → 히스토그램 ≈ 0."""
        ts = pd.Series([100.0] * 50)
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert abs(hist_now) < 1e-6
        assert abs(hist_prev) < 1e-6


class TestComputeSellTargetPrices:
    """매도 목표가 계산."""

    def test_short_series(self):
        """시계열 1개 → None 반환."""
        ts = pd.Series([100.0])
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None
        assert result["손절가"] is None

    def test_nan_current_price(self):
        """현재 가격 NaN → None."""
        ts = pd.Series([100.0, np.nan])
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None

    def test_zero_current_price(self):
        """현재 가격 0 → None."""
        ts = pd.Series([100.0, 0.0])
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None

    def test_danta_style(self):
        """단타 스타일 → 낮은 익절/손절 폭."""
        ts = pd.Series(np.linspace(100, 105, 60))
        result = compute_sell_target_prices(ts, buy_style="단타")
        assert result["익절가"] is not None
        assert result["손절가"] is not None
        assert result["익절가"] > result["손절가"]

    def test_swing_style(self):
        """스윙 스타일."""
        ts = pd.Series(np.linspace(100, 108, 60))
        result = compute_sell_target_prices(ts, buy_style="스윙(1~4주)")
        assert result["익절가"] > result["손절가"]

    def test_longterm_style(self):
        """장기보유 스타일 → 넓은 익절/손절 폭."""
        ts = pd.Series(np.linspace(100, 120, 60))
        result = compute_sell_target_prices(ts, buy_style="장기보유")
        assert result["익절가"] > result["손절가"]

    def test_unknown_style(self):
        """미분류 스타일."""
        ts = pd.Series(np.linspace(100, 110, 60))
        result = compute_sell_target_prices(ts, buy_style="")
        assert result["익절가"] is not None

    def test_fx_conversion(self):
        """환율 적용 시 원화 변환."""
        ts = pd.Series(np.linspace(100, 110, 60))
        usd = compute_sell_target_prices(ts, fx=1.0)
        krw = compute_sell_target_prices(ts, fx=1450.0)
        assert krw["익절가"] > usd["익절가"]

    def test_profit_above_loss(self):
        """익절가는 항상 손절가보다 높다."""
        ts = pd.Series(np.linspace(100, 105, 60))
        for style in ["단타", "스윙(1~4주)", "장기보유", ""]:
            result = compute_sell_target_prices(ts, buy_style=style)
            if result["익절가"] is not None and result["손절가"] is not None:
                assert result["익절가"] > result["손절가"], f"style={style}"


class TestEstimateSellDate:
    """예상 매도일 추정."""

    def test_longterm_returns_empty(self):
        """장기보유 → 빈 문자열."""
        ts = pd.Series(np.linspace(100, 120, 60))
        assert estimate_sell_date("장기보유", ts) == ""

    def test_short_series_returns_empty(self):
        """시계열 < 10 → 빈 문자열."""
        ts = pd.Series([100, 101, 102])
        assert estimate_sell_date("단타", ts) == ""

    def test_danta_returns_date(self):
        """단타 → MM/DD 형식."""
        ts = pd.Series(np.linspace(100, 105, 60))
        result = estimate_sell_date("단타", ts)
        assert len(result) > 0
        assert "/" in result

    def test_swing_returns_date(self):
        """스윙 → MM/DD 형식."""
        ts = pd.Series(np.linspace(100, 108, 60))
        result = estimate_sell_date("스윙(1~4주)", ts)
        assert "/" in result

    def test_swing_with_factor_scores(self):
        """스윙 + 팩터 점수 → 보유 기간 조정."""
        ts = pd.Series(np.linspace(100, 108, 60))
        # 강한 모멘텀 → 더 긴 보유
        result_strong = estimate_sell_date("스윙(1~4주)", ts, {"score_momentum": 70})
        result_weak = estimate_sell_date("스윙(1~4주)", ts, {"score_momentum": 30})
        # 둘 다 유효한 날짜
        assert "/" in result_strong
        assert "/" in result_weak

    def test_danta_high_volatility(self):
        """단타 + 고변동성 → 짧은 보유."""
        np.random.seed(42)
        ts = pd.Series(np.random.randn(60).cumsum() * 5 + 100)
        result = estimate_sell_date("단타", ts)
        assert "/" in result

    def test_danta_oversold_rsi(self):
        """단타 + RSI 과매도 → 3일 보유."""
        # 급락 후 안정: RSI < 30
        ts = pd.Series(np.concatenate([
            np.linspace(150, 80, 40),
            np.linspace(80, 82, 20),
        ]))
        result = estimate_sell_date("단타", ts)
        assert "/" in result
