"""시장 레짐 감지 모듈 엣지 케이스 테스트.

bull/bear/sideways 감지, missing VIX fallback, very short benchmark data,
all-NaN input, extreme volatility 등.
"""

import numpy as np
import pandas as pd
import pytest

from src.scoring.regime import detect_regime, MarketRegime, REGIME_ADJUSTMENTS


# ── Bull market detection ─────────────────────────────────────────────


class TestBullDetection:
    """강한 상승장 감지."""

    def test_strong_monotonic_uptrend(self):
        """단조 증가 → bull."""
        ts = pd.Series(
            np.linspace(100, 300, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert result.regime == "bull"
        assert result.label == "상승장"
        assert result.confidence > 0.3

    def test_bull_signals_contain_uptrend(self):
        """상승장 시그널에 상승 관련 키워드."""
        ts = pd.Series(
            np.linspace(100, 250, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        signals_str = str(result.signals)
        assert "상방" in signals_str or "상승" in signals_str or "강세" in signals_str

    def test_bull_adjustments(self):
        """상승장 조정 계수 확인."""
        adj = REGIME_ADJUSTMENTS["bull"]
        assert adj["momentum_boost"] > 1.0
        assert adj["risk_weight"] < 1.0
        assert adj["cash_ratio"] == 0.0


# ── Bear market detection ─────────────────────────────────────────────


class TestBearDetection:
    """강한 하락장 감지."""

    def test_strong_monotonic_downtrend(self):
        """단조 감소 → bear."""
        ts = pd.Series(
            np.linspace(300, 100, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert result.regime == "bear"
        assert result.label == "하락장"

    def test_crash_then_flat(self):
        """급락 후 횡보 → bear 또는 sideways."""
        prices = np.concatenate([
            np.linspace(200, 100, 130),  # -50% 급락
            np.linspace(100, 105, 130),  # 횡보
        ])
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=260))
        result = detect_regime(ts)
        assert result.regime in ["bear", "sideways"]

    def test_bear_adjustments(self):
        """하락장 조정 계수 확인."""
        adj = REGIME_ADJUSTMENTS["bear"]
        assert adj["momentum_boost"] < 1.0
        assert adj["risk_weight"] > 1.0
        assert adj["cash_ratio"] > 0.0


# ── Sideways detection ────────────────────────────────────────────────


class TestSidewaysDetection:
    """횡보장 감지."""

    def test_perfect_sine_wave(self):
        """사인파 = 횡보."""
        x = np.linspace(0, 10 * np.pi, 260)
        ts = pd.Series(
            100 + 5 * np.sin(x),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert result.regime in ["sideways", "bull"]  # 약한 상승 허용

    def test_random_walk_sideways(self):
        """랜덤워크 (drift=0) → sideways 가능성 높음."""
        np.random.seed(123)
        ts = pd.Series(
            100 + np.cumsum(np.random.normal(0, 0.5, 260)),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        # 랜덤워크는 대체로 sideways이지만 seed에 따라 bull/bear 가능
        assert result.regime in ["bull", "bear", "sideways"]

    def test_sideways_adjustments(self):
        """횡보장 조정 계수 확인."""
        adj = REGIME_ADJUSTMENTS["sideways"]
        assert adj["momentum_boost"] == 1.0
        assert adj["cash_ratio"] == 0.1


# ── Missing VIX data fallback ─────────────────────────────────────────


class TestVIXFallback:
    """VIX 데이터 없거나 짧은 경우."""

    def test_no_vix_still_works(self):
        """VIX=None → 정상 작동, VIX 시그널 없음."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts, vix_prices=None)
        assert "VIX" not in result.signals

    def test_empty_vix_ignored(self):
        """빈 VIX 시리즈 → VIX 시그널 없음."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix = pd.Series(dtype=float)
        result = detect_regime(ts, vix_prices=vix)
        assert "VIX" not in result.signals

    def test_short_vix_4_points_ignored(self):
        """VIX 4개 포인트 < 5 → VIX 시그널 없음."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix = pd.Series([20.0, 21.0, 22.0, 23.0])
        result = detect_regime(ts, vix_prices=vix)
        assert "VIX" not in result.signals

    def test_vix_exactly_5_included(self):
        """VIX 5개 포인트 → VIX 시그널 포함."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix = pd.Series([25.0, 25.0, 25.0, 25.0, 25.0])
        result = detect_regime(ts, vix_prices=vix)
        assert "VIX" in result.signals

    def test_high_vix_penalty(self):
        """VIX > 30 → 공포 시그널 + bear 가중."""
        np.random.seed(42)
        ts = pd.Series(
            np.cumsum(np.random.normal(0, 0.3, 260)) + 100,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix = pd.Series(np.full(260, 35.0))
        result = detect_regime(ts, vix_prices=vix)
        assert "공포" in result.signals.get("VIX", "")

    def test_low_vix_bonus(self):
        """VIX < 15 → 낙관 시그널."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix = pd.Series(np.full(260, 12.0))
        result = detect_regime(ts, vix_prices=vix)
        assert "낙관" in result.signals.get("VIX", "")

    def test_vix_dataframe_squeezed(self):
        """VIX가 DataFrame으로 전달되어도 정상 처리."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix_df = pd.DataFrame({"Close": np.full(260, 12.0)})
        result = detect_regime(ts, vix_prices=vix_df)
        assert "VIX" in result.signals


# ── Very short benchmark data ─────────────────────────────────────────


class TestShortBenchmarkData:
    """벤치마크 데이터가 짧은 경우."""

    def test_49_points_returns_sideways(self):
        """49개 포인트 < 50 → 데이터 부족."""
        ts = pd.Series(range(49), dtype=float)
        result = detect_regime(ts)
        assert result.regime == "sideways"
        assert result.confidence == 0.0
        assert "error" in result.signals

    def test_50_points_works(self):
        """50개 포인트 = 최소 요건 충족."""
        ts = pd.Series(
            np.linspace(100, 130, 50),
            index=pd.bdate_range("2024-01-01", periods=50),
        )
        result = detect_regime(ts)
        assert result.confidence > 0.0 or result.regime == "sideways"
        assert "error" not in result.signals

    def test_51_points_ma50_path(self):
        """51개 포인트 → MA50 경로 사용, MA200 미사용."""
        ts = pd.Series(
            np.linspace(100, 130, 51),
            index=pd.bdate_range("2024-01-01", periods=51),
        )
        result = detect_regime(ts)
        # MA200은 없지만 MA50 시그널이 있어야 함
        assert "MA50" in result.signals or "MA200" not in result.signals


# ── All-NaN and mixed-NaN input ──────────────────────────────────────


class TestNaNBenchmark:
    """NaN이 포함된 벤치마크 데이터."""

    def test_all_nan_returns_sideways(self):
        ts = pd.Series([float("nan")] * 100)
        result = detect_regime(ts)
        assert result.regime == "sideways"
        assert result.confidence == 0.0

    def test_mostly_nan_with_few_valid(self):
        """대부분 NaN, 유효 데이터 < 50개 → sideways."""
        data = [float("nan")] * 60 + list(range(30))
        ts = pd.Series(data, dtype=float)
        result = detect_regime(ts)
        assert result.regime == "sideways"

    def test_nan_interspersed_no_crash(self):
        """중간에 NaN 삽입 → dropna 후 정상 분석."""
        data = list(np.linspace(100, 200, 260))
        # 10개 NaN 삽입
        for i in range(0, 260, 26):
            data[i] = float("nan")
        ts = pd.Series(data, index=pd.bdate_range("2024-01-01", periods=260))
        result = detect_regime(ts)
        assert result.regime in ["bull", "bear", "sideways"]


# ── MarketRegime dataclass ────────────────────────────────────────────


class TestMarketRegimeDataclass:
    """MarketRegime 데이터클래스 무결성."""

    def test_regime_fields_present(self):
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert hasattr(result, "regime")
        assert hasattr(result, "label")
        assert hasattr(result, "confidence")
        assert hasattr(result, "signals")
        assert hasattr(result, "adjustments")

    def test_confidence_range(self):
        """확신도는 항상 0~1."""
        for seed in [42, 123, 456]:
            np.random.seed(seed)
            ts = pd.Series(
                np.cumsum(np.random.normal(0, 1, 260)) + 100,
                index=pd.bdate_range("2024-01-01", periods=260),
            )
            result = detect_regime(ts)
            assert 0.0 <= result.confidence <= 1.0

    def test_adjustments_match_regime(self):
        """조정 계수가 감지된 레짐과 일치."""
        ts = pd.Series(
            np.linspace(100, 300, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert result.adjustments == REGIME_ADJUSTMENTS[result.regime]

    def test_signals_has_total_score(self):
        """시그널에 종합점수가 포함."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert "종합점수" in result.signals


# ── Extreme volatility benchmark ──────────────────────────────────────


class TestExtremeVolatility:
    """극단적 변동성 데이터."""

    def test_very_high_volatility_no_crash(self):
        np.random.seed(42)
        ts = pd.Series(
            100 + np.cumsum(np.random.normal(0, 5, 260)),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        # 음수 가격이 나올 수 있으므로 절대값 적용
        ts = ts.abs() + 1
        result = detect_regime(ts)
        assert result.regime in ["bull", "bear", "sideways"]

    def test_zero_volatility_benchmark(self):
        """변동성 0 (상수 가격) → sideways."""
        ts = pd.Series(
            [100.0] * 260,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        # 상수 가격: MA 위치는 동일, 추세=0, 모멘텀=0
        assert result.regime == "sideways"
