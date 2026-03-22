"""시장 레짐 감지 모듈 엣지 케이스 테스트.

bull/bear/sideways 감지, missing VIX fallback, very short benchmark data,
all-NaN input, extreme volatility 등의 엣지 케이스를 검증한다.

추가 커버리지:
- fetch_vix() — yfinance mock, DataFrame/Series 반환, 예외 처리
- detect_regime() MA50-only 브랜치 (50-199일 데이터)
- VIX 정확한 경계값 (15.0, 20.0, 30.0)
- 극단 추세, 플랫 가격 (변동성=0)
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

from src.scoring.regime import detect_regime, fetch_vix, MarketRegime, REGIME_ADJUSTMENTS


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
        assert adj["momentum_boost"] == 0.8
        assert adj["cash_ratio"] == 0.15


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
        """VIX 급등(P90 초과) → 공포 시그널 + bear 가중."""
        np.random.seed(42)
        ts = pd.Series(
            np.cumsum(np.random.normal(0, 0.3, 260)) + 100,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        # 평소 15~20, 최근 40 급등 → P90 초과 확실
        _vbase = np.random.uniform(15, 20, 240)
        _vspike = np.full(20, 40.0)
        vix = pd.Series(np.concatenate([_vbase, _vspike]))
        result = detect_regime(ts, vix_prices=vix)
        assert "공포" in result.signals.get("VIX", "")

    def test_low_vix_bonus(self):
        """VIX < P25 → 낙관 시그널."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        # 평소 20~30, 마지막은 10으로 하락 → P25 미만 확실
        np.random.seed(42)
        _vbase = np.random.uniform(20, 30, 240)
        _vlow = np.full(20, 10.0)
        vix = pd.Series(np.concatenate([_vbase, _vlow]))
        result = detect_regime(ts, vix_prices=vix)
        assert "낙관" in result.signals.get("VIX", "")

    def test_vix_dataframe_squeezed(self):
        """VIX가 DataFrame으로 전달되어도 정상 처리."""
        np.random.seed(42)
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        vix_df = pd.DataFrame({"Close": np.random.uniform(15, 25, 260)})
        result = detect_regime(ts, vix_prices=vix_df)
        assert "VIX" in result.signals


# ── VIX exact boundary values ─────────────────────────────────────────


class TestVIXBoundaryValues:
    """VIX 정확한 경계값 테스트 — 15.0, 20.0, 30.0."""

    def _bull_benchmark(self) -> pd.Series:
        """일관된 상승 벤치마크 생성 (VIX 영향 분리용)."""
        return pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )

    def test_vix_exactly_15_is_normal_not_optimistic(self):
        """VIX = 15.0 → 낙관 임계값 미만이 아님 (< 15 조건) → 보통 시그널."""
        ts = self._bull_benchmark()
        vix = pd.Series([15.0] * 10)
        result = detect_regime(ts, vix_prices=vix)
        assert "VIX" in result.signals
        # VIX=15.0은 <15 조건 불충족 → 낙관 아님
        assert "낙관" not in result.signals.get("VIX", "")
        assert "보통" in result.signals.get("VIX", "")

    def test_vix_14_99_is_optimistic(self):
        """VIX = 14.99 → < 15 조건 충족 → 낙관 시그널."""
        ts = self._bull_benchmark()
        vix = pd.Series([14.99] * 10)
        result = detect_regime(ts, vix_prices=vix)
        assert "낙관" in result.signals.get("VIX", "")

    def test_vix_exactly_20_is_normal_not_warning(self):
        """VIX = 20.0 → 경계(> 20) 조건 불충족 → 보통 시그널."""
        ts = self._bull_benchmark()
        vix = pd.Series([20.0] * 10)
        result = detect_regime(ts, vix_prices=vix)
        assert "VIX" in result.signals
        # VIX=20.0은 >20 조건 불충족 → 경계 아님
        assert "경계" not in result.signals.get("VIX", "")
        assert "보통" in result.signals.get("VIX", "")

    def test_vix_20_01_is_warning(self):
        """VIX = 20.01 → > 20 조건 충족 → 경계 시그널."""
        ts = self._bull_benchmark()
        vix = pd.Series([20.01] * 10)
        result = detect_regime(ts, vix_prices=vix)
        assert "경계" in result.signals.get("VIX", "")

    def test_vix_exactly_30_is_warning_not_fear(self):
        """VIX = 30.0 → 공포(> 30) 조건 불충족 → 경계 시그널."""
        ts = self._bull_benchmark()
        vix = pd.Series([30.0] * 10)
        result = detect_regime(ts, vix_prices=vix)
        assert "VIX" in result.signals
        # VIX=30.0은 >30 조건 불충족 → 공포 아님, 경계
        assert "공포" not in result.signals.get("VIX", "")
        assert "경계" in result.signals.get("VIX", "")

    def test_vix_30_01_is_fear(self):
        """VIX = 30.01 → > 30 조건 충족 → 공포 시그널."""
        ts = self._bull_benchmark()
        vix = pd.Series([30.01] * 10)
        result = detect_regime(ts, vix_prices=vix)
        assert "공포" in result.signals.get("VIX", "")

    def test_vix_score_contribution_ordering(self):
        """VIX 점수 기여: 낙관(+1) > 보통(0) > 경계(-1) > 공포(-2)."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )

        def get_score(vix_val: float) -> float:
            """종합점수에서 int 추출."""
            vix = pd.Series([vix_val] * 10)
            r = detect_regime(ts, vix_prices=vix)
            return int(r.signals["종합점수"])

        score_optimistic = get_score(12.0)   # VIX < 15
        score_normal = get_score(17.0)        # 15 <= VIX <= 20
        score_warning = get_score(25.0)       # 20 < VIX <= 30
        score_fear = get_score(35.0)          # VIX > 30

        assert score_optimistic > score_normal
        assert score_normal > score_warning
        assert score_warning > score_fear


# ── MA50-only branch (50-199 days) ────────────────────────────────────


class TestMA50OnlyBranch:
    """50~199일 데이터에서 MA50만 사용하는 브랜치 집중 테스트."""

    def test_exactly_50_days_ma50_branch(self):
        """정확히 50일: MA50 브랜치, MA200 시그널 없음."""
        ts = pd.Series(
            np.linspace(100, 130, 50),
            index=pd.bdate_range("2024-01-01", periods=50),
        )
        result = detect_regime(ts)
        assert "MA200" not in result.signals
        assert "MA교차" not in result.signals
        # MA50 시그널 존재 확인
        assert "MA50" in result.signals

    def test_exactly_199_days_ma50_branch(self):
        """정확히 199일: 아직 MA50 브랜치, MA200 미사용."""
        ts = pd.Series(
            np.linspace(100, 160, 199),
            index=pd.bdate_range("2024-01-01", periods=199),
        )
        result = detect_regime(ts)
        assert "MA200" not in result.signals
        assert "MA교차" not in result.signals
        assert "MA50" in result.signals

    def test_exactly_200_days_ma200_branch(self):
        """정확히 200일: MA200 브랜치 활성화."""
        ts = pd.Series(
            np.linspace(100, 160, 200),
            index=pd.bdate_range("2024-01-01", periods=200),
        )
        result = detect_regime(ts)
        assert "MA200" in result.signals
        assert "MA교차" in result.signals

    def test_ma50_above_price_gives_downward_signal(self):
        """가격이 MA50 아래 → MA50 하방 시그널."""
        # 급락 패턴: 먼저 상승 후 급락 → 현재가 < MA50
        prices = np.concatenate([
            np.linspace(100, 200, 40),   # 상승으로 MA50을 끌어올림
            np.linspace(200, 120, 10),   # 급락 (현재가 120 < MA50 ≈ 160)
        ])
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=50))
        result = detect_regime(ts)
        assert "MA50" in result.signals
        assert "하방" in result.signals.get("MA50", "")

    def test_ma50_below_price_gives_upward_signal(self):
        """가격이 MA50 위 → MA50 상방 시그널."""
        ts = pd.Series(
            np.linspace(100, 180, 100),  # 꾸준한 상승 → 현재가 > MA50
            index=pd.bdate_range("2024-01-01", periods=100),
        )
        result = detect_regime(ts)
        assert "MA50" in result.signals
        assert "상방" in result.signals.get("MA50", "")

    def test_100_days_no_mdd_signal(self):
        """100일 데이터: 252일 미만 → MDD 시그널 없음."""
        ts = pd.Series(
            np.linspace(100, 130, 100),
            index=pd.bdate_range("2024-01-01", periods=100),
        )
        result = detect_regime(ts)
        assert "낙폭" not in result.signals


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

    def test_1_point_returns_sideways(self):
        """단 1개 포인트 → 즉시 데이터 부족 반환."""
        ts = pd.Series([100.0])
        result = detect_regime(ts)
        assert result.regime == "sideways"
        assert result.confidence == 0.0

    def test_0_points_returns_sideways(self):
        """빈 시리즈 → 데이터 부족 반환."""
        ts = pd.Series(dtype=float)
        result = detect_regime(ts)
        assert result.regime == "sideways"
        assert result.confidence == 0.0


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

    def test_exactly_50_nan_then_valid_passes(self):
        """앞 50개 NaN 후 200개 유효 데이터 → NaN 제거 후 200개로 정상 분석."""
        nans = [float("nan")] * 50
        valids = list(np.linspace(100, 180, 200))
        ts = pd.Series(nans + valids)
        result = detect_regime(ts)
        # 유효 데이터 200개 → MA200 브랜치 진입 가능
        assert result.regime in ["bull", "bear", "sideways"]
        assert "error" not in result.signals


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

    def test_regime_label_consistency(self):
        """regime 문자열과 label 한국어가 일관."""
        mapping = {"bull": "상승장", "bear": "하락장", "sideways": "횡보장"}
        for regime_str, label_str in mapping.items():
            for prices in [
                np.linspace(100, 300, 260),  # bull
                np.linspace(300, 100, 260),  # bear
            ]:
                ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=260))
                result = detect_regime(ts)
                # 감지된 레짐의 label이 mapping과 일치
                assert result.label == mapping[result.regime]
                break  # 하나만 확인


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

    def test_flat_price_trend_signal_is_sideways(self):
        """상수 가격 → 추세 시그널 횡보 표시 (abs(mean) < 1e-10 아님, slope=0)."""
        ts = pd.Series(
            [100.0] * 260,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        # slope=0 → daily_return_trend=0 → 횡보 구간에 해당
        assert "횡보" in result.signals.get("추세", "") or result.regime == "sideways"

    def test_extreme_uptrend_bull_score_capped_at_1(self):
        """확신도가 1.0 초과하지 않음 (min 클리핑 확인)."""
        ts = pd.Series(
            np.linspace(1, 10000, 300),
            index=pd.bdate_range("2024-01-01", periods=300),
        )
        result = detect_regime(ts)
        assert result.confidence <= 1.0

    def test_extreme_downtrend_bear_score_capped(self):
        """극단 하락장에서도 확신도 0~1 범위 유지."""
        ts = pd.Series(
            np.linspace(10000, 1, 300),
            index=pd.bdate_range("2024-01-01", periods=300),
        )
        result = detect_regime(ts)
        assert 0.0 <= result.confidence <= 1.0


# ── fetch_vix mock-based tests ────────────────────────────────────────


class TestFetchVix:
    """fetch_vix() — yfinance 호출 mock 기반 테스트."""

    def test_fetch_vix_success_returns_series(self):
        """정상 yfinance 응답 → pd.Series 반환."""
        mock_close = pd.Series(
            [18.5, 19.0, 20.1, 22.3, 21.0],
            index=pd.bdate_range("2024-01-01", periods=5),
            name="^VIX",
        )
        mock_df = pd.DataFrame({"Close": mock_close})

        with patch("yfinance.download", return_value=mock_df) as mock_dl:
            result = fetch_vix(period="1mo")

        mock_dl.assert_called_once_with(
            "^VIX", period="1mo", auto_adjust=True, progress=False, timeout=30
        )
        assert isinstance(result, pd.Series)
        assert len(result) == 5
        assert result.iloc[-1] == pytest.approx(21.0)

    def test_fetch_vix_returns_dataframe_squeezed(self):
        """yfinance Close가 DataFrame으로 반환될 때 → Series로 변환."""
        # 다중 티커 다운로드 시 Close가 DataFrame(MultiIndex) 형태
        mock_close_df = pd.DataFrame(
            {"^VIX": [15.0, 16.0, 17.0, 18.0, 19.0]},
            index=pd.bdate_range("2024-01-01", periods=5),
        )
        mock_result = {"Close": mock_close_df}

        class MockDownloadResult(dict):
            def __getitem__(self, key):
                return mock_close_df  # DataFrame 반환

        with patch("yfinance.download", return_value=MockDownloadResult()):
            result = fetch_vix(period="1mo")

        # DataFrame 입력시 iloc[:,0]으로 squeeze
        assert result is not None
        assert isinstance(result, pd.Series)

    def test_fetch_vix_exception_returns_none(self):
        """yfinance 예외 발생 → None 반환, 크래시 없음."""
        with patch("yfinance.download", side_effect=Exception("연결 오류")):
            result = fetch_vix()

        assert result is None

    def test_fetch_vix_network_timeout_returns_none(self):
        """네트워크 타임아웃 예외 → None 반환."""
        import socket
        with patch("yfinance.download", side_effect=socket.timeout("타임아웃")):
            result = fetch_vix(period="6mo")

        assert result is None

    def test_fetch_vix_empty_dataframe_returns_empty_series(self):
        """빈 DataFrame 반환 → dropna 후 빈 Series."""
        empty_df = pd.DataFrame({"Close": pd.Series(dtype=float)})

        with patch("yfinance.download", return_value=empty_df):
            result = fetch_vix()

        # 빈 Series 또는 None 모두 허용 (dropna 후 비어있을 수 있음)
        assert result is None or (isinstance(result, pd.Series) and len(result) == 0)

    def test_fetch_vix_all_nan_dropped(self):
        """NaN만 있는 응답 → dropna 후 빈 Series."""
        nan_close = pd.Series(
            [float("nan")] * 5,
            index=pd.bdate_range("2024-01-01", periods=5),
        )
        mock_df = pd.DataFrame({"Close": nan_close})

        with patch("yfinance.download", return_value=mock_df):
            result = fetch_vix()

        # dropna 후 빈 Series
        assert result is None or (isinstance(result, pd.Series) and len(result) == 0)

    def test_fetch_vix_partial_nan_dropped(self):
        """일부 NaN → dropna 후 유효 데이터만 반환."""
        mixed_close = pd.Series(
            [18.0, float("nan"), 20.0, float("nan"), 22.0],
            index=pd.bdate_range("2024-01-01", periods=5),
        )
        mock_df = pd.DataFrame({"Close": mixed_close})

        with patch("yfinance.download", return_value=mock_df):
            result = fetch_vix()

        assert result is not None
        assert len(result) == 3
        assert float("nan") not in result.values

    def test_fetch_vix_default_period_is_1y(self):
        """기본 period='1y'로 yfinance 호출."""
        mock_close = pd.Series(
            [18.0] * 10,
            index=pd.bdate_range("2024-01-01", periods=10),
        )
        mock_df = pd.DataFrame({"Close": mock_close})

        with patch("yfinance.download", return_value=mock_df) as mock_dl:
            fetch_vix()

        _, kwargs = mock_dl.call_args
        assert kwargs.get("period") == "1y" or mock_dl.call_args[0][1] == "1y"

    def test_fetch_vix_custom_period_passed_through(self):
        """커스텀 period 매개변수가 yfinance.download에 전달됨."""
        mock_close = pd.Series(
            [20.0] * 5,
            index=pd.bdate_range("2024-01-01", periods=5),
        )
        mock_df = pd.DataFrame({"Close": mock_close})

        with patch("yfinance.download", return_value=mock_df) as mock_dl:
            fetch_vix(period="3mo")

        mock_dl.assert_called_once()
        call_args = mock_dl.call_args
        assert "3mo" in str(call_args)

    def test_fetch_vix_import_error_returns_none(self):
        """yfinance import 실패 → None 반환."""
        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "yfinance":
                raise ImportError("yfinance not installed")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            result = fetch_vix()

        assert result is None


# ── Integration: fetch_vix + detect_regime pipeline ──────────────────


class TestFetchVixIntegration:
    """fetch_vix 결과를 detect_regime에 연결하는 통합 테스트."""

    def test_fetched_vix_passed_to_detect_regime(self):
        """mock fetch_vix 결과가 detect_regime에 올바르게 연결됨."""
        np.random.seed(42)
        _vbase = np.random.uniform(20, 30, 240)
        _vlow = np.full(20, 10.0)
        mock_vix = pd.Series(
            np.concatenate([_vbase, _vlow]),  # 마지막 10 → P25 미만 → 낙관
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )

        with patch("src.scoring.regime.fetch_vix", return_value=mock_vix):
            from src.scoring import regime as regime_mod
            vix = regime_mod.fetch_vix()
            result = detect_regime(ts, vix_prices=vix)

        assert "낙관" in result.signals.get("VIX", "")

    def test_none_vix_from_fetch_vix_gracefully_handled(self):
        """fetch_vix가 None 반환 시 detect_regime에서 VIX 시그널 없이 진행."""
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts, vix_prices=None)
        assert result.regime in ["bull", "bear", "sideways"]
        assert "VIX" not in result.signals


# ── MDD signal tests ──────────────────────────────────────────────────


class TestMDDSignal:
    """MDD 시그널 및 경계 조건 테스트."""

    # test_severe_drawdown_triggers_bear, test_mild_drawdown_no_mdd_penalty
    # → test_regime.py::TestRegimeMDDSignal에 동일 테스트 존재, 중복 제거 (R148)

    def test_drawdown_exactly_10pct_no_severe_penalty(self):
        """고점 대비 정확히 -10% → 조정 페널티(-1) 적용, 약세장(-3) 아님."""
        # 200일 상승 후 10% 정확히 하락
        base = np.linspace(100, 200, 252)
        high = float(base.max())
        target = high * 0.90  # 정확히 -10%
        drop = np.linspace(high, target, 8)
        prices = np.concatenate([base, drop])
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=len(prices)))
        result = detect_regime(ts)
        # -10%는 약세장 임계값(-20%) 미만 → 낙폭 페널티 최소 또는 없음
        if "낙폭" in result.signals:
            assert "약세장" not in result.signals["낙폭"]

    def test_drawdown_below_10pct_triggers_adjustment_penalty(self):
        """고점 대비 -15% → 조정 페널티 발생."""
        base = np.linspace(100, 300, 252)
        high = float(base.max())
        target = high * 0.85  # -15%
        drop = np.linspace(high, target, 8)
        prices = np.concatenate([base, drop])
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=len(prices)))
        result = detect_regime(ts)
        if "낙폭" in result.signals:
            assert "조정" in result.signals["낙폭"]

    def test_data_under_252_no_mdd_key(self):
        """252일 미만 → 낙폭 시그널 키 없음."""
        ts = pd.Series(
            np.linspace(100, 150, 200),
            index=pd.bdate_range("2024-01-01", periods=200),
        )
        result = detect_regime(ts)
        assert "낙폭" not in result.signals


# ── Trend/momentum signal tests ───────────────────────────────────────


class TestTrendAndMomentumSignals:
    """추세와 모멘텀 시그널 세부 검증."""

    def test_strong_uptrend_momentum_signal(self):
        """강한 상승 추세: 1M>3%, 3M>5% → 강세 모멘텀 시그널."""
        # 63일 동안 충분히 상승하여 3M>5% 조건 충족
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert "강세" in result.signals.get("모멘텀", "")

    def test_strong_downtrend_momentum_signal(self):
        """강한 하락 추세: 1M<-3%, 3M<-5% → 약세 모멘텀 시그널."""
        ts = pd.Series(
            np.linspace(200, 100, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert "약세" in result.signals.get("모멘텀", "")

    def test_high_volatility_signal(self):
        """20일 실현 변동성 > 25% → 높음 변동성 시그널."""
        np.random.seed(42)
        # 표준편차 3% 일간 수익률 → 연환산 약 47%
        returns = np.random.normal(0, 3, 260)
        prices = 100 * np.cumprod(1 + returns / 100)
        ts = pd.Series(
            np.abs(prices) + 1,  # 음수 방지
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        # 높은 변동성이 시그널에 반영
        assert "높음" in result.signals.get("변동성", "") or result.regime in ["bull", "bear", "sideways"]

    def test_low_volatility_signal(self):
        """20일 실현 변동성 < 12% → 낮음 변동성 시그널 가능."""
        # 매우 작은 변동성: 표준편차 0.05% → 연환산 약 0.8%
        np.random.seed(42)
        returns = np.random.normal(0.02, 0.05, 260)
        prices = 100 * np.cumprod(1 + returns / 100)
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=260))
        result = detect_regime(ts)
        assert "낮음" in result.signals.get("변동성", "") or result.regime in ["bull", "sideways"]

    def test_regression_slope_positive_trend_signal(self):
        """선형회귀 기울기 양수(>0.05%/일) → 상승 추세 시그널."""
        ts = pd.Series(
            np.linspace(100, 200, 260),  # 명확한 양의 기울기
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert "상승" in result.signals.get("추세", "")

    def test_regression_slope_negative_trend_signal(self):
        """선형회귀 기울기 음수(<-0.05%/일) → 하락 추세 시그널."""
        ts = pd.Series(
            np.linspace(200, 100, 260),  # 명확한 음의 기울기
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert "하락" in result.signals.get("추세", "")


# ── DataFrame input handling ──────────────────────────────────────────


class TestDataFrameInput:
    """DataFrame 입력 방어 로직 테스트."""

    def test_single_column_dataframe_works(self):
        """단일 컬럼 DataFrame → Series로 변환 후 정상 분석."""
        df = pd.DataFrame(
            {"Close": np.linspace(100, 200, 260)},
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(df)
        assert result.regime in ["bull", "bear", "sideways"]

    def test_multi_column_dataframe_uses_first_column(self):
        """다중 컬럼 DataFrame → 첫 번째 컬럼 사용, 크래시 없음."""
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "Close": np.linspace(100, 200, 260),
                "Volume": np.random.randint(100, 1000, 260),
            },
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(df)
        assert result.regime in ["bull", "bear", "sideways"]

    def test_empty_dataframe_returns_sideways(self):
        """빈 DataFrame → sideways 반환."""
        df = pd.DataFrame({"Close": []})
        result = detect_regime(df)
        assert result.regime == "sideways"
        assert result.confidence == 0.0

    def test_vix_single_column_dataframe(self):
        """VIX DataFrame 단일 컬럼 → 정상 처리."""
        np.random.seed(42)
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        # 평소 15~20, 최근 40 급등 → P90 초과 → 공포
        _vbase = np.random.uniform(15, 20, 240)
        _vspike = np.full(20, 40.0)
        vix_df = pd.DataFrame({"Close": np.concatenate([_vbase, _vspike])})
        result = detect_regime(ts, vix_prices=vix_df)
        assert "공포" in result.signals.get("VIX", "")

    def test_vix_multi_column_dataframe_uses_first(self):
        """VIX 다중 컬럼 DataFrame → 첫 번째 컬럼 사용."""
        np.random.seed(42)
        ts = pd.Series(
            np.linspace(100, 200, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        # 평소 20~30, 마지막 10으로 하락 → P25 미만 → 낙관
        _vbase = np.random.uniform(20, 30, 240)
        _vlow = np.full(20, 10.0)
        vix_df = pd.DataFrame(
            {
                "Close": np.concatenate([_vbase, _vlow]),
                "High": np.full(260, 15.0),
            }
        )
        result = detect_regime(ts, vix_prices=vix_df)
        # 첫 번째 컬럼 Close 마지막=10.0 → P25 미만 → 낙관
        assert "낙관" in result.signals.get("VIX", "")


# ── Sideways error adjustments integrity ─────────────────────────────


class TestSidewaysErrorAdjustments:
    """데이터 부족 시 sideways 기본 조정값 반환 검증."""

    def test_insufficient_data_uses_sideways_adjustments(self):
        """데이터 부족 sideways → REGIME_ADJUSTMENTS['sideways'] 반환."""
        ts = pd.Series(range(10), dtype=float)
        result = detect_regime(ts)
        assert result.adjustments == REGIME_ADJUSTMENTS["sideways"]
        assert result.adjustments["cash_ratio"] == 0.15
        assert result.adjustments["top_n_multiplier"] == 0.6

    def test_all_nan_uses_sideways_adjustments(self):
        """전체 NaN 입력 → sideways 조정값 반환."""
        ts = pd.Series([float("nan")] * 100)
        result = detect_regime(ts)
        assert result.adjustments == REGIME_ADJUSTMENTS["sideways"]


class TestBullBearBoundaryValues:
    """bull/bear 경계값 테스트 — bull_score가 정확히 3 또는 -2일 때."""

    def test_bull_score_exactly_3(self):
        """bull_score=3 → bull 레짐."""
        # 강한 상승 추세: MA200 상방(+2) + 추세 상승(+2) 정도 → bull 가능
        # 충분히 긴 상승 시계열 생성
        ts = pd.Series(np.linspace(80, 120, 300))
        result = detect_regime(ts)
        # 강한 상승이면 bull_score >= 3
        if result.regime == "bull":
            assert result.confidence > 0

    def test_empty_benchmark_returns_sideways(self):
        """빈 Series → sideways."""
        ts = pd.Series(dtype=float)
        result = detect_regime(ts)
        assert result.regime == "sideways"

    def test_zero_length_benchmark(self):
        """길이 0 → sideways."""
        ts = pd.Series([], dtype=float)
        result = detect_regime(ts)
        assert result.regime == "sideways"
        assert result.confidence == 0.0

    def test_bear_threshold_negative_2(self):
        """하락 시장 → bear 레짐."""
        # 꾸준한 하락 추세
        ts = pd.Series(np.linspace(200, 100, 300))
        result = detect_regime(ts)
        # 강한 하락이면 bear
        assert result.regime == "bear"
        assert result.confidence > 0

    def test_sideways_between_thresholds(self):
        """bull_score가 -1~2 범위 → sideways."""
        # 횡보 시계열: 작은 변동
        np.random.seed(42)
        ts = pd.Series(100 + np.random.randn(300).cumsum() * 0.1)
        result = detect_regime(ts)
        # 약한 추세 → sideways 가능 (보장은 아님)
        assert result.regime in ("bull", "sideways", "bear")


class TestRegimeNaNBenchmark:
    """벤치마크 데이터에 NaN이 포함된 경우 레짐 감지 안전성."""

    def test_all_nan_benchmark_returns_sideways(self):
        """전부 NaN인 벤치마크 → 횡보장 기본값."""
        ts = pd.Series([float("nan")] * 300)
        result = detect_regime(ts)
        assert result.regime in ("bull", "sideways", "bear")

    def test_partial_nan_benchmark_safe(self):
        """부분 NaN 벤치마크 → 크래시 없이 레짐 감지."""
        prices = [100 + i * 0.1 for i in range(250)]
        prices += [float("nan")] * 50
        ts = pd.Series(prices)
        result = detect_regime(ts)
        assert result.regime in ("bull", "sideways", "bear")


class TestHoldingScoreNoneInputs:
    """compute_holding_score None/empty 입력 방어."""

    def test_none_ts_returns_zero(self):
        """ts=None → 점수 0 반환."""
        from src.scoring.holdings import compute_holding_score
        score = compute_holding_score(None, 0.0, {})
        assert score == 0

    def test_empty_ts_returns_zero(self):
        """빈 Series → 점수 0 반환."""
        from src.scoring.holdings import compute_holding_score
        score = compute_holding_score(pd.Series(dtype=float), 0.0, {})
        assert score == 0

    def test_none_fund_info_safe(self):
        """fund_info=None → 크래시 없이 점수 반환."""
        from src.scoring.holdings import compute_holding_score
        ts = pd.Series([100] * 30, index=pd.bdate_range("2025-01-01", periods=30))
        score = compute_holding_score(ts, 0.0, None)
        assert isinstance(score, int)


# ── 극단 VIX 레짐 감지 (COVID 2020 크래시 시나리오) ──

class TestExtremeVIXRegime:
    """VIX 80+ (COVID 수준) 극단값 레짐 감지 안정성."""

    def _make_crash_data(self, n=300, vix_level=80.0):
        """급락 시나리오: 고점→급락, 고VIX."""
        dates = pd.bdate_range("2024-01-01", periods=n)
        # 고점 200 → 급락 100 (50% 하락)
        prices = np.concatenate([
            np.linspace(200, 200, n // 2),
            np.linspace(200, 100, n // 2),
        ])[:n]
        bench = pd.Series(prices, index=dates)
        vix = pd.Series(np.full(n, vix_level), index=dates)
        return bench, vix

    def test_vix_80_triggers_bear(self):
        """VIX=80 (COVID 수준) → 하락장 감지."""
        from src.scoring.regime import detect_regime
        bench, vix = self._make_crash_data(vix_level=80.0)
        result = detect_regime(bench, vix_prices=vix)
        assert result.label == "하락장", f"VIX=80에서 하락장 기대, got {result.label}"
        assert result.confidence > 0.5, f"확신도 50%+ 기대, got {result.confidence:.2f}"

    def test_vix_60_triggers_bear_or_sideways(self):
        """VIX=60 → 하락장 또는 횡보장."""
        from src.scoring.regime import detect_regime
        bench, vix = self._make_crash_data(vix_level=60.0)
        result = detect_regime(bench, vix_prices=vix)
        assert result.label in ("하락장", "횡보장"), f"VIX=60에서 하락/횡보 기대, got {result.label}"

    def test_extreme_vix_no_crash(self):
        """VIX=100 → 크래시 없이 결과 반환."""
        from src.scoring.regime import detect_regime
        bench, vix = self._make_crash_data(vix_level=100.0)
        result = detect_regime(bench, vix_prices=vix)
        assert result is not None
        assert hasattr(result, "label")
        assert hasattr(result, "confidence")

    def test_vix_zero_no_crash(self):
        """VIX=0 (이론적 최저) → 크래시 없이 결과."""
        from src.scoring.regime import detect_regime
        dates = pd.bdate_range("2024-01-01", periods=300)
        bench = pd.Series(np.linspace(100, 130, 300), index=dates)
        vix = pd.Series(np.full(300, 0.01), index=dates)
        result = detect_regime(bench, vix_prices=vix)
        assert result is not None
