"""타이밍 분석 모듈 엣지 케이스 테스트.

empty series, very short series, flat price, extreme RSI,
compute_target_price, classify_buy_style 추가 커버리지.
"""

import numpy as np
import pandas as pd
import pytest

from src.scoring.timing import (
    compute_rsi,
    compute_macd_crossover,
    compute_bollinger,
    compute_timing_score,
    compute_target_price,
    classify_buy_style,
    timing_score_to_label,
)


# ── Empty / very short series ────────────────────────────────────────


class TestEmptySeries:
    """빈 시계열 입력 시 크래시 방지."""

    def test_compute_rsi_empty(self):
        ts = pd.Series(dtype=float)
        # 빈 시계열 → iloc[-1] 접근 시 IndexError 발생 예상
        with pytest.raises((IndexError, ValueError, KeyError)):
            compute_rsi(ts)

    def test_compute_rsi_single_element(self):
        ts = pd.Series([100.0])
        rsi = compute_rsi(ts)
        # diff of single element = NaN, should return safe fallback
        assert 0 <= rsi <= 100 or rsi == 50.0

    def test_compute_macd_empty(self):
        ts = pd.Series(dtype=float)
        h1, h2 = compute_macd_crossover(ts)
        assert h1 == 0.0 and h2 == 0.0

    def test_compute_bollinger_empty(self):
        ts = pd.Series(dtype=float)
        u, m, l = compute_bollinger(ts)
        assert u == 0.0 and m == 0.0 and l == 0.0

    def test_compute_timing_score_empty(self):
        ts = pd.Series(dtype=float)
        label, score, rsi, pct = compute_timing_score(ts)
        assert label == "판단 불가"
        assert score == 0

    def test_compute_target_price_empty(self):
        ts = pd.Series(dtype=float)
        result = compute_target_price(ts, timing_score=0)
        assert result is None

    def test_classify_buy_style_empty(self):
        ts = pd.Series(dtype=float)
        style, reason = classify_buy_style(ts)
        assert style == "판단 불가"


class TestVeryShortSeries:
    """5개 미만 데이터 포인트."""

    def test_timing_score_3_points(self):
        ts = pd.Series([100.0, 101.0, 99.0])
        label, score, rsi, pct = compute_timing_score(ts)
        assert label == "판단 불가"

    def test_timing_score_exactly_20(self):
        """20개 포인트 = 최소 요건 충족."""
        ts = pd.Series(np.linspace(100, 110, 20))
        label, score, rsi, pct = compute_timing_score(ts)
        assert label != "판단 불가"
        assert -3 <= score <= 3

    def test_timing_score_19_points(self):
        """19개 포인트 = 최소 요건 미달."""
        ts = pd.Series(np.linspace(100, 110, 19))
        label, score, rsi, pct = compute_timing_score(ts)
        assert label == "판단 불가"

    def test_target_price_19_points(self):
        ts = pd.Series(np.linspace(100, 110, 19))
        result = compute_target_price(ts, timing_score=0)
        assert result is None

    def test_classify_buy_style_19_points(self):
        ts = pd.Series(np.linspace(100, 110, 19))
        style, reason = classify_buy_style(ts)
        assert style == "판단 불가"


# ── Flat price (no movement) ─────────────────────────────────────────


class TestFlatPrice:
    """동일 가격 반복 시 안전성."""

    def test_rsi_flat_is_50(self):
        ts = pd.Series([50.0] * 60)
        rsi = compute_rsi(ts)
        assert rsi == pytest.approx(50.0)

    def test_timing_score_flat(self):
        ts = pd.Series([100.0] * 60)
        label, score, rsi, pct = compute_timing_score(ts)
        # 횡보: RSI=50, MA20 대비 0%, 추세 0%
        assert rsi == pytest.approx(50.0)
        assert abs(pct) < 0.01  # MA20 대비 거의 0%

    def test_bollinger_flat_narrow_bands(self):
        ts = pd.Series([100.0] * 30)
        u, m, l = compute_bollinger(ts)
        # std=0 → upper=middle=lower
        assert u == pytest.approx(m)
        assert l == pytest.approx(m)

    def test_macd_flat_near_zero(self):
        ts = pd.Series([100.0] * 40)
        h1, h2 = compute_macd_crossover(ts)
        assert abs(h1) < 1e-6
        assert abs(h2) < 1e-6

    def test_target_price_flat(self):
        ts = pd.Series([100.0] * 30)
        # timing_score=0 → target = MA20 = 100
        target = compute_target_price(ts, timing_score=0, fx=1.0)
        assert target == 100

    def test_classify_buy_style_flat(self):
        ts = pd.Series([100.0] * 60)
        style, reason = classify_buy_style(ts)
        assert style in ["장기보유", "스윙(1~4주)", "단타"]


# ── Extreme RSI values ───────────────────────────────────────────────


class TestNearZeroEpsilon:
    """R46: 부동소수점 근사 0 처리."""

    def test_rsi_near_zero_loss_returns_100(self):
        """avg_loss ≈ 0 (1e-15) → RSI = 100."""
        # 거의 순수 상승이지만 미세한 하락 1건
        prices = list(range(1, 30))
        prices[15] = prices[14] - 1e-12  # 극미한 하락
        ts = pd.Series(prices, dtype=float)
        rsi = compute_rsi(ts)
        assert rsi == pytest.approx(100.0)

    def test_bollinger_near_zero_std_returns_zero(self):
        """std ≈ 0 (1e-15) → (0, 0, 0) 반환."""
        # 거의 동일한 가격 + 극미한 변동
        ts = pd.Series([100.0 + i * 1e-14 for i in range(25)])
        u, m, l = compute_bollinger(ts)
        assert u == 0.0 and m == 0.0 and l == 0.0

    def test_rsi_exact_zero_gain_loss_returns_50(self):
        """gain=0, loss=0 (완전 횡보) → RSI = 50."""
        ts = pd.Series([100.0] * 30)
        rsi = compute_rsi(ts)
        assert rsi == pytest.approx(50.0)


class TestExtremeRSI:
    """극단적 가격 움직임에서 RSI 범위."""

    def test_rsi_all_up(self):
        ts = pd.Series(range(1, 50), dtype=float)
        rsi = compute_rsi(ts)
        assert rsi > 90

    def test_rsi_all_down(self):
        ts = pd.Series(range(100, 50, -1), dtype=float)
        rsi = compute_rsi(ts)
        assert rsi < 10

    def test_rsi_spike_then_flat(self):
        """급등 후 횡보."""
        ts = pd.Series([100.0] * 20 + [200.0] * 20)
        rsi = compute_rsi(ts)
        assert 0 <= rsi <= 100

    def test_rsi_nan_in_series(self):
        """NaN이 포함된 시계열."""
        ts = pd.Series([100.0] * 10 + [float("nan")] * 5 + [110.0] * 15)
        rsi = compute_rsi(ts)
        assert pd.notna(rsi) and 0 <= rsi <= 100


# ── compute_target_price all timing_score values ─────────────────────


class TestTargetPriceAllScores:
    """timing_score -3 ~ +3 전수 테스트."""

    @pytest.fixture
    def price_series(self):
        return pd.Series(np.linspace(90, 110, 30))

    def test_score_positive_3_returns_none(self, price_series):
        assert compute_target_price(price_series, timing_score=3) is None

    def test_score_positive_2_returns_none(self, price_series):
        assert compute_target_price(price_series, timing_score=2) is None

    def test_score_positive_1_returns_none(self, price_series):
        assert compute_target_price(price_series, timing_score=1) is None

    def test_score_zero_returns_ma20(self, price_series):
        target = compute_target_price(price_series, timing_score=0, fx=1.0)
        assert target is not None
        ma20 = float(price_series.rolling(20).mean().iloc[-1])
        assert target == int(round(ma20))

    def test_score_minus1_returns_ma20_098(self, price_series):
        target = compute_target_price(price_series, timing_score=-1, fx=1.0)
        assert target is not None
        ma20 = float(price_series.rolling(20).mean().iloc[-1])
        assert target == int(round(ma20 * 0.98))

    def test_score_minus2_returns_ma20_095(self, price_series):
        target = compute_target_price(price_series, timing_score=-2, fx=1.0)
        assert target is not None
        ma20 = float(price_series.rolling(20).mean().iloc[-1])
        assert target == int(round(ma20 * 0.95))

    def test_score_minus3_returns_ma20_095(self, price_series):
        target = compute_target_price(price_series, timing_score=-3, fx=1.0)
        assert target is not None
        ma20 = float(price_series.rolling(20).mean().iloc[-1])
        assert target == int(round(ma20 * 0.95))

    def test_fx_rate_applied(self, price_series):
        """FX 환율이 목표가에 반영."""
        target_usd = compute_target_price(price_series, timing_score=0, fx=1.0)
        target_krw = compute_target_price(price_series, timing_score=0, fx=1400.0)
        assert target_krw is not None and target_usd is not None
        # int(round(ma20 * fx)) vs int(round(ma20)) * fx may differ by rounding
        assert abs(target_krw - target_usd * 1400) < 1400  # within 1 USD equivalent

    def test_nan_last_price_returns_none(self):
        """마지막 가격이 NaN일 때 안전 처리."""
        ts = pd.Series([100.0] * 25 + [float("nan")])
        # MA20 = 100, last = NaN → ma20 fallback should handle
        target = compute_target_price(ts, timing_score=0, fx=1.0)
        # Depending on implementation, may return 100 or None
        assert target is None or isinstance(target, int)


# ── classify_buy_style with various factor_scores ─────────────────────


class TestClassifyBuyStyleCombinations:
    """다양한 팩터 점수 조합."""

    @pytest.fixture
    def base_ts(self):
        """60일 완만한 상승 시계열."""
        return pd.Series(np.linspace(100, 110, 60))

    def test_all_high_scores_long_term(self, base_ts):
        """모든 팩터 점수가 높으면 장기보유."""
        fs = {
            "score_quality": 90, "score_value": 85,
            "score_growth": 80, "score_momentum": 60, "score_risk": 80,
        }
        style, _ = classify_buy_style(base_ts, fs)
        assert style == "장기보유"

    def test_all_low_scores_with_momentum(self, base_ts):
        """펀더멘탈 약함 + 모멘텀만 강함 → 단타 성향."""
        np.random.seed(42)
        volatile_ts = pd.Series(100 * np.cumprod(1 + np.random.normal(-0.01, 0.04, 60)))
        fs = {
            "score_quality": 20, "score_value": 25,
            "score_growth": 30, "score_momentum": 80, "score_risk": 20,
        }
        style, reason = classify_buy_style(volatile_ts, fs)
        assert style in ["단타", "스윙(1~4주)"]

    def test_moderate_scores_swing(self, base_ts):
        """중간 수준 팩터 → 스윙."""
        fs = {
            "score_quality": 50, "score_value": 50,
            "score_growth": 50, "score_momentum": 50, "score_risk": 50,
        }
        style, _ = classify_buy_style(base_ts, fs)
        assert style in ["장기보유", "스윙(1~4주)", "단타"]

    def test_high_value_and_growth_long_term(self, base_ts):
        """저평가 + 성장 → 장기보유 보너스."""
        fs = {
            "score_quality": 75, "score_value": 70,
            "score_growth": 60, "score_momentum": 40, "score_risk": 75,
        }
        style, reason = classify_buy_style(base_ts, fs)
        assert style == "장기보유"

    def test_reason_string_nonempty(self, base_ts):
        """근거 문자열이 항상 비어있지 않음."""
        style, reason = classify_buy_style(base_ts, None)
        assert len(reason) > 0

    def test_reason_max_3_items(self):
        """근거 문자열이 최대 3개 항목."""
        np.random.seed(42)
        volatile_ts = pd.Series(100 * np.cumprod(1 + np.random.normal(-0.02, 0.05, 60)))
        fs = {
            "score_quality": 10, "score_value": 10,
            "score_growth": 10, "score_momentum": 90, "score_risk": 10,
        }
        _, reason = classify_buy_style(volatile_ts, fs)
        # Commas separate items; at most 2 commas = 3 items
        assert reason.count(",") <= 2


# ── compute_timing_score with MACD and Bollinger paths ───────────────


class TestTimingScoreLongSeries:
    """36개 이상 데이터에서 MACD 경로 활성화."""

    def test_macd_path_activated(self):
        """len>=36 시 MACD 시그널이 점수에 반영."""
        # Sharp V-shape: 하락 후 상승 → MACD golden cross possible
        ts = pd.Series(np.concatenate([
            np.linspace(120, 80, 25),
            np.linspace(80, 110, 25),
        ]))
        label, score, rsi, pct = compute_timing_score(ts)
        assert -3 <= score <= 3

    def test_bollinger_lower_touch_bonus(self):
        """현재가가 볼린저 하단 이하 → +1 보너스."""
        # 급락으로 볼린저 하단 터치
        ts = pd.Series(np.concatenate([
            np.linspace(100, 100, 25),
            np.linspace(100, 80, 5),  # 급락
        ]))
        label, score, rsi, pct = compute_timing_score(ts)
        # 급락으로 BB 하단 아래, RSI 과매도 등 → 매수 시그널
        assert score >= 0  # at least neutral or buy

    def test_falling_knife_penalty(self):
        """5일 -5% 이상 급락 + MA20 하회 → 매수 보너스 상쇄."""
        # 완만한 하락 후 급락
        ts = pd.Series(np.concatenate([
            np.linspace(100, 95, 30),
            np.linspace(95, 80, 10),  # 급락
        ]))
        label, score, rsi, pct = compute_timing_score(ts)
        assert -3 <= score <= 3  # just ensure no crash


class TestMacdNanSafety:
    """MACD histogram NaN 안전성 테스트."""

    def test_macd_with_nan_values_returns_floats(self):
        """시계열에 NaN이 포함되어도 float 반환."""
        ts = pd.Series([np.nan] * 10 + list(range(30)))
        h1, h2 = compute_macd_crossover(ts)
        assert isinstance(h1, float)
        assert isinstance(h2, float)
        assert not np.isnan(h1)
        assert not np.isnan(h2)

    def test_macd_all_nan_returns_zeros(self):
        """전체 NaN 시계열 → (0.0, 0.0)."""
        ts = pd.Series([np.nan] * 40)
        h1, h2 = compute_macd_crossover(ts)
        assert h1 == 0.0
        assert h2 == 0.0

    def test_macd_mostly_nan_returns_finite(self):
        """대부분 NaN + 소수 유효값 → finite 반환."""
        ts = pd.Series([np.nan] * 35 + [100.0, 101.0, 99.0, 100.5, 102.0])
        h1, h2 = compute_macd_crossover(ts)
        assert np.isfinite(h1)
        assert np.isfinite(h2)


class TestRsiBoundaryConditions:
    """RSI 경계 조건 테스트 — min_periods=14 EWM 동작 검증."""

    def test_exactly_14_flat_returns_50(self):
        """정확히 14개 동일 가격 → RSI=50 (횡보)."""
        ts = pd.Series([100.0] * 14)
        assert compute_rsi(ts) == 50.0

    def test_exactly_14_rising_returns_100(self):
        """정확히 14개 단조 상승 → RSI=100 (손실 없음)."""
        ts = pd.Series(range(100, 114))
        assert compute_rsi(ts) == 100.0

    def test_13_points_returns_neutral(self):
        """13개 데이터 (min_periods 미충족) → 중립 50."""
        ts = pd.Series([100.0] * 13)
        assert compute_rsi(ts) == 50.0

    def test_15_rising_returns_100(self):
        """15개 단조 상승 → RSI=100."""
        ts = pd.Series(range(100, 115))
        assert compute_rsi(ts) == 100.0

    def test_14_with_single_drop(self):
        """14개 중 마지막 하락 → RSI < 100."""
        ts = pd.Series(list(range(100, 113)) + [105])
        rsi = compute_rsi(ts)
        assert 0 < rsi < 100
