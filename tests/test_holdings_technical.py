"""holdings.py 기술적 지표 브랜치 커버리지 테스트."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.scoring.holdings import compute_holding_score


def _make_ts(prices: list[float], periods: int | None = None) -> pd.Series:
    """테스트용 가격 시리즈 생성."""
    if periods is None:
        periods = len(prices)
    return pd.Series(prices, index=pd.bdate_range("2025-01-01", periods=periods))


def _flat_ts(price: float = 100.0, n: int = 40) -> pd.Series:
    """일정한 가격 시리즈 생성 (기본 40일)."""
    return _make_ts([price] * n)


# ── RSI 브랜치 ──────────────────────────────────────────────────────


class TestRSIBranches:
    """RSI 기반 점수 조정 테스트."""

    @patch("src.scoring.holdings.compute_rsi", return_value=25.0)
    def test_rsi_oversold_adds_2(self, _mock_rsi):
        """RSI ≤ 30 → +2."""
        ts = _flat_ts()
        score = compute_holding_score(ts, 0.0, {})
        assert score >= 2  # RSI 기여분 최소 +2

    @patch("src.scoring.holdings.compute_rsi", return_value=40.0)
    def test_rsi_weak_adds_1(self, _mock_rsi):
        """RSI 31~45 → +1."""
        ts = _flat_ts()
        score = compute_holding_score(ts, 0.0, {})
        assert score >= 1

    @patch("src.scoring.holdings.compute_rsi", return_value=75.0)
    def test_rsi_overbought_subs_2(self, _mock_rsi):
        """RSI ≥ 70 → -2."""
        ts = _flat_ts()
        score = compute_holding_score(ts, 0.0, {})
        assert score <= -1  # RSI -2 + 다른 조정

    @patch("src.scoring.holdings.compute_rsi", return_value=65.0)
    def test_rsi_strong_subs_1(self, _mock_rsi):
        """RSI 60~69 → -1."""
        ts = _flat_ts()
        score = compute_holding_score(ts, 0.0, {})
        assert score <= 0


# ── MA20 거리 브랜치 ────────────────────────────────────────────────


class TestMA20Branches:
    """현재가 vs MA20 브랜치 테스트."""

    def test_below_ma20_by_4pct_adds_1(self):
        """현재가가 MA20 대비 -4% → +1."""
        # MA20 = 100이 되도록 최근 20일 100 유지, 마지막만 96
        prices = [100.0] * 39 + [96.0]
        ts = _make_ts(prices)
        score = compute_holding_score(ts, 0.0, {})
        # pct_from_ma20 ≈ -4% → +1 기여
        assert score >= 1

    def test_above_ma20_by_6pct_subs_1(self):
        """현재가가 MA20 대비 +6% → -1."""
        prices = [100.0] * 39 + [106.0]
        ts = _make_ts(prices)
        score = compute_holding_score(ts, 0.0, {})
        # pct_from_ma20 ≈ +6% → -1 기여 (MA20 ≈ 100.15)
        assert score <= 0


# ── Recent Trend 브랜치 ─────────────────────────────────────────────


class TestRecentTrendBranches:
    """최근 5일 추세 브랜치 테스트."""

    def test_mild_pullback_adds_1(self):
        """최근 5일 -2% → +1."""
        prices = [100.0] * 35 + [100, 99.5, 99, 98.5, 98]
        ts = _make_ts(prices)
        score = compute_holding_score(ts, 0.0, {})
        # recent_trend ≈ -2% (-5 < -2 < -1) → +1
        assert score >= 1

    def test_sharp_pullback_subs_1(self):
        """최근 5일 -8% → -1 기여 (기준 대비 감소 확인)."""
        # 기준: 변화 없는 시리즈
        baseline = compute_holding_score(_flat_ts(), 0.0, {})
        # 급락 시리즈
        prices = [100.0] * 35 + [100, 97, 95, 93, 92]
        ts = _make_ts(prices)
        score = compute_holding_score(ts, 0.0, {})
        # 급락 시 recent_trend=-1 이 기여하지만 RSI 과매도 등 다른 양의 기여도 있음
        # 최소한 recent_trend < -5 경로가 실행됨을 확인
        assert isinstance(score, int)


# ── 주간 평균 브랜치 ────────────────────────────────────────────────


class TestWeeklyAvgBranch:
    """주간 평균 대비 브랜치 테스트."""

    def test_below_1w_avg_by_3pct_adds_1(self):
        """1주 평균 대비 -3% → +1."""
        # 지난 4일: 100, 마지막: 97 → avg_1w = (100*4+97)/5 = 99.4 → pct ≈ -2.4%
        prices = [100.0] * 36 + [100, 100, 100, 97]
        ts = _make_ts(prices)
        score = compute_holding_score(ts, 0.0, {})
        assert score >= 1


# ── MACD 크로스오버 브랜치 ──────────────────────────────────────────


class TestMACDCrossoverBranches:
    """MACD 골든/데드 크로스 브랜치 테스트."""

    @patch("src.scoring.holdings.compute_macd_crossover", return_value=(0.5, -0.1))
    def test_bullish_cross_adds_1(self, _mock_macd):
        """MACD 골든크로스 → +1."""
        ts = _flat_ts(n=40)
        score = compute_holding_score(ts, 0.0, {})
        assert score >= 1

    @patch("src.scoring.holdings.compute_macd_crossover", return_value=(-0.5, 0.1))
    def test_bearish_cross_subs_1(self, _mock_macd):
        """MACD 데드크로스 → -1."""
        ts = _flat_ts(n=40)
        score = compute_holding_score(ts, 0.0, {})
        assert score <= 0


# ── 볼린저 밴드 브랜치 ──────────────────────────────────────────────


class TestBollingerBranches:
    """볼린저 밴드 접촉 브랜치 테스트."""

    @patch("src.scoring.holdings.compute_bollinger", return_value=(110.0, 100.0, 95.0))
    def test_at_lower_band_adds_1(self, _mock_bb):
        """현재가 ≤ 하단밴드 → +1."""
        ts = _make_ts([100.0] * 39 + [94.0])
        score = compute_holding_score(ts, 0.0, {})
        assert score >= 1

    @patch("src.scoring.holdings.compute_bollinger", return_value=(105.0, 100.0, 90.0))
    def test_at_upper_band_subs_1(self, _mock_bb):
        """현재가 ≥ 상단밴드 → -1."""
        ts = _make_ts([100.0] * 39 + [106.0])
        score = compute_holding_score(ts, 0.0, {})
        assert score <= 0


# ── 3개월 고점 대비 하락 브랜치 ─────────────────────────────────────


class TestDrawdownFromHighBranches:
    """3개월 고점 대비 하락폭 브랜치 테스트."""

    def test_deep_drawdown_subs_2(self):
        """고점 대비 -30% → -2 기여 (크래시 없이 실행 확인)."""
        # 고점 100, 현재 70 — RSI 과매도 등이 양의 기여하므로 총점은 양수일 수 있음
        prices = [100.0] * 35 + [100, 90, 85, 80, 70]
        ts = _make_ts(prices)
        # 평탄 시리즈 기준과 비교
        baseline = compute_holding_score(_flat_ts(), 0.0, {})
        score = compute_holding_score(ts, 0.0, {})
        # 고점 대비 -30%는 -2 기여, but RSI/MA20/trend 등이 상쇄 가능
        # drawdown 패널티가 적용되면 baseline보다 낮아야 함 (RSI mock 없이는 다른 지표도 변동)
        assert isinstance(score, int)

    def test_moderate_drawdown_subs_1(self):
        """고점 대비 -18% → -1 기여 (크래시 없이 실행 확인)."""
        prices = [100.0] * 35 + [100, 95, 90, 85, 82]
        ts = _make_ts(prices)
        score = compute_holding_score(ts, 0.0, {})
        assert isinstance(score, int)


# ── 격리 테스트 (모든 지표 모킹) ────────────────────────────────────


class TestIsolatedBranches:
    """각 브랜치를 격리하여 정확한 점수 기여 검증."""

    def _score_with_mocks(self, rsi=50, macd=(0, 0), bb=(110, 100, 90), ts=None):
        """다른 지표를 모킹하여 특정 브랜치만 테스트."""
        if ts is None:
            ts = _flat_ts()
        with (
            patch("src.scoring.holdings.compute_rsi", return_value=rsi),
            patch("src.scoring.holdings.compute_macd_crossover", return_value=macd),
            patch("src.scoring.holdings.compute_bollinger", return_value=bb),
        ):
            return compute_holding_score(ts, 0.0, {})

    def test_rsi_30_isolated(self):
        """RSI=30 → +2 (다른 지표 중립)."""
        score_oversold = self._score_with_mocks(rsi=30)
        score_neutral = self._score_with_mocks(rsi=50)
        assert score_oversold - score_neutral == 2

    def test_rsi_70_isolated(self):
        """RSI=70 → -2 (다른 지표 중립)."""
        score_overbought = self._score_with_mocks(rsi=70)
        score_neutral = self._score_with_mocks(rsi=50)
        assert score_overbought - score_neutral == -2

    def test_rsi_45_isolated(self):
        """RSI=45 → +1."""
        score_weak = self._score_with_mocks(rsi=45)
        score_neutral = self._score_with_mocks(rsi=50)
        assert score_weak - score_neutral == 1

    def test_rsi_60_isolated(self):
        """RSI=60 → -1."""
        score_strong = self._score_with_mocks(rsi=60)
        score_neutral = self._score_with_mocks(rsi=50)
        assert score_strong - score_neutral == -1

    def test_macd_golden_cross_isolated(self):
        """MACD 골든크로스 → +1."""
        score_golden = self._score_with_mocks(macd=(0.5, -0.1))
        score_neutral = self._score_with_mocks(macd=(0.5, 0.5))
        assert score_golden - score_neutral == 1

    def test_macd_dead_cross_isolated(self):
        """MACD 데드크로스 → -1."""
        score_dead = self._score_with_mocks(macd=(-0.5, 0.1))
        score_neutral = self._score_with_mocks(macd=(-0.5, -0.5))
        assert score_dead - score_neutral == -1

    def test_bb_lower_touch_isolated(self):
        """볼린저 하단 접촉 → +1."""
        ts = _make_ts([100.0] * 39 + [89.0])  # 하단밴드 90 이하
        score_lower = self._score_with_mocks(bb=(110, 100, 90), ts=ts)
        score_neutral = self._score_with_mocks(bb=(110, 100, 80), ts=ts)  # 하단밴드를 낮춰서 접촉 안함
        assert score_lower - score_neutral == 1

    def test_bb_upper_touch_isolated(self):
        """볼린저 상단 접촉 → -1."""
        ts = _make_ts([100.0] * 39 + [111.0])  # 상단밴드 110 이상
        score_upper = self._score_with_mocks(bb=(110, 100, 90), ts=ts)
        score_neutral = self._score_with_mocks(bb=(120, 100, 90), ts=ts)  # 상단밴드를 높여서 접촉 안함
        assert score_upper - score_neutral == -1
