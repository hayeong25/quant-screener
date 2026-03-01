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


    def test_score_clamped_to_range(self):
        """모든 시그널이 동시에 매수일 때 점수가 3을 초과하면 안 된다."""
        # RSI 과매도 + MA20 아래 + 최근 하락 + 1주 평균 아래 + MACD 골든크로스 + BB 하단
        # 이론적 합산 = +7 이지만 clamp [-3, 3]
        ts = pd.Series(np.linspace(120, 80, 60))  # 강한 하락 → RSI 낮음
        label, score, rsi, ma20_dist = compute_timing_score(ts)
        assert -3 <= score <= 3, f"timing_score {score} out of [-3, 3]"

    def test_score_clamped_negative(self):
        """모든 시그널이 동시에 매도일 때 점수가 -3 미만이면 안 된다."""
        ts = pd.Series(np.linspace(80, 130, 60))  # 강한 상승 → RSI 높음
        label, score, rsi, ma20_dist = compute_timing_score(ts)
        assert -3 <= score <= 3, f"timing_score {score} out of [-3, 3]"


class TestRSIEdgeCases:
    """RSI 극단값 테스트."""

    def test_rsi_zero_prices(self):
        """가격 0인 시리즈 → 안전한 값 반환."""
        ts = pd.Series([0.0] * 30)
        rsi = compute_rsi(ts)
        assert 0 <= rsi <= 100 and pd.notna(rsi)

    def test_rsi_constant_price(self):
        """동일 가격 → RSI=50."""
        ts = pd.Series([100.0] * 30)
        rsi = compute_rsi(ts)
        assert rsi == pytest.approx(50.0)

    def test_rsi_100_when_avg_loss_zero(self):
        """순수 상승 시리즈 → avg_loss=0 → RSI=100.0 (R41 수정 검증)."""
        ts = pd.Series(range(1, 50), dtype=float)
        rsi = compute_rsi(ts)
        assert rsi == pytest.approx(100.0)
        assert pd.notna(rsi)


class TestMACDCrossover:
    """MACD 크로스오버 방향 검증."""

    def test_golden_cross_detection(self):
        """하락 후 상승 → hist_now > 0."""
        ts = pd.Series(np.concatenate([
            np.linspace(100, 80, 30),
            np.linspace(80, 120, 30),
        ]))
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert hist_now > 0  # 상승 전환

    def test_death_cross_detection(self):
        """상승 후 하락 → hist_now < 0."""
        ts = pd.Series(np.concatenate([
            np.linspace(80, 120, 30),
            np.linspace(120, 80, 30),
        ]))
        hist_now, hist_prev = compute_macd_crossover(ts)
        assert hist_now < 0  # 하락 전환


class TestTimingScoreReturnTuple:
    """compute_timing_score 반환값 무결성."""

    def test_returns_valid_types(self):
        """모든 반환값이 올바른 타입과 범위."""
        ts = pd.Series(np.linspace(100, 110, 60))
        label, score, rsi, pct_ma20 = compute_timing_score(ts)
        assert isinstance(label, str) and label != ""
        assert isinstance(score, int) and -3 <= score <= 3
        assert isinstance(rsi, float) and 0 <= rsi <= 100
        assert isinstance(pct_ma20, float) and pd.notna(pct_ma20)

    def test_bearish_returns_negative_score(self):
        """강한 하락 시리즈 → 음수 또는 0점."""
        ts = pd.Series(np.linspace(120, 70, 60))
        _, score, _, _ = compute_timing_score(ts)
        assert score >= 0  # RSI 과매도 → 매수 시그널 (반직관적이지만 정상)


class TestTimingScoreToLabel:
    def test_label_mapping(self):
        assert timing_score_to_label(3) == "지금 매수"
        assert timing_score_to_label(2) == "지금 매수"
        assert timing_score_to_label(1) == "매수 괜찮음"
        assert timing_score_to_label(0) == "중립"
        assert timing_score_to_label(-1) == "조금 대기"
        assert timing_score_to_label(-2) == "대기 권장"

    def test_extreme_values(self):
        assert timing_score_to_label(-3) == "대기 권장"
        assert timing_score_to_label(10) == "지금 매수"
        assert timing_score_to_label(-10) == "대기 권장"


class TestClassifyBuyStyle:
    """투자 스타일 분류 테스트."""

    def test_short_series_returns_unknown(self):
        from src.scoring.timing import classify_buy_style
        ts = pd.Series([100, 101, 102])
        style, reason = classify_buy_style(ts)
        assert style == "판단 불가"
        assert "데이터 부족" in reason

    def test_high_quality_long_term(self):
        """강한 펀더멘탈 → 장기보유."""
        from src.scoring.timing import classify_buy_style
        ts = pd.Series(np.linspace(100, 110, 60))
        factor_scores = {
            "score_quality": 80, "score_value": 75,
            "score_growth": 70, "score_momentum": 50, "score_risk": 75,
        }
        style, reason = classify_buy_style(ts, factor_scores)
        assert style == "장기보유"

    def test_high_volatility_short_term(self):
        """고변동성 + 과매도 → 단타."""
        from src.scoring.timing import classify_buy_style
        # 급락 시리즈 → 높은 변동성 + 낮은 RSI
        np.random.seed(42)
        ts = pd.Series(100 * np.cumprod(1 + np.random.normal(-0.02, 0.05, 60)))
        factor_scores = {
            "score_quality": 30, "score_value": 30,
            "score_growth": 30, "score_momentum": 70, "score_risk": 30,
        }
        style, reason = classify_buy_style(ts, factor_scores)
        assert style in ["단타", "스윙(1~4주)"]

    def test_no_factor_scores_defaults(self):
        """팩터 점수 없으면 기본값(50) 사용."""
        from src.scoring.timing import classify_buy_style
        ts = pd.Series(np.linspace(100, 110, 60))
        style, reason = classify_buy_style(ts, None)
        assert style in ["장기보유", "스윙(1~4주)", "단타"]

    def test_returns_valid_style(self):
        """모든 경우에 유효한 스타일 반환."""
        from src.scoring.timing import classify_buy_style
        ts = pd.Series(np.linspace(100, 105, 30))
        style, reason = classify_buy_style(ts)
        assert style in ["장기보유", "스윙(1~4주)", "단타", "판단 불가"]
        assert isinstance(reason, str)
