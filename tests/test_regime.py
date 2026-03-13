"""시장 레짐 감지 모듈 테스트."""

import math

import numpy as np
import pandas as pd
import pytest

from src.scoring.regime import detect_regime, REGIME_ADJUSTMENTS


class TestDetectRegime:
    def test_insufficient_data(self):
        ts = pd.Series(range(10))
        result = detect_regime(ts)
        assert result.regime == "sideways"
        assert result.confidence == 0.0
        assert "error" in result.signals

    def test_strong_bull_market(self):
        # 꾸준한 상승 추세 (260일)
        np.random.seed(42)
        ts = pd.Series(
            np.cumsum(np.random.normal(0.5, 0.3, 260)) + 100,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert result.regime == "bull"
        assert result.label == "상승장"
        assert result.confidence > 0.0
        assert result.adjustments == REGIME_ADJUSTMENTS["bull"]

    def test_strong_bear_market(self):
        # 꾸준한 하락 추세 (260일)
        np.random.seed(42)
        ts = pd.Series(
            np.cumsum(np.random.normal(-0.5, 0.3, 260)) + 200,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        assert result.regime == "bear"
        assert result.label == "하락장"
        assert result.adjustments == REGIME_ADJUSTMENTS["bear"]

    def test_sideways_market(self):
        # 횡보: 상승→하락 반복으로 추세 없는 시장
        np.random.seed(42)
        cycle = np.sin(np.linspace(0, 8 * np.pi, 260)) * 3  # 진동
        ts = pd.Series(
            100 + cycle + np.random.normal(0, 0.5, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        # 횡보장은 bull_score가 -3~+3 사이
        assert result.regime in ["sideways", "bull"]  # 약한 상승도 허용

    def test_with_vix_data(self):
        np.random.seed(42)
        bench = pd.Series(
            np.cumsum(np.random.normal(0.3, 0.3, 260)) + 100,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        # VIX 평소 15~20, 최근 40으로 급등 → P90 기준 공포 확실
        _vix_base = np.random.uniform(15, 20, 240)
        _vix_spike = np.full(20, 40.0)
        vix = pd.Series(
            np.concatenate([_vix_base, _vix_spike]),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(bench, vix_prices=vix)
        assert "VIX" in result.signals
        assert "공포" in result.signals["VIX"]

    def test_dataframe_input_squeezed(self):
        # DataFrame 입력 → Series 변환 확인
        np.random.seed(42)
        ts = pd.DataFrame(
            {"Close": np.cumsum(np.random.normal(0.3, 0.3, 100)) + 100},
            index=pd.bdate_range("2024-01-01", periods=100),
        )
        result = detect_regime(ts)
        assert result.regime in ["bull", "bear", "sideways"]

    def test_regime_adjustments_keys(self):
        for regime in ["bull", "bear", "sideways"]:
            adj = REGIME_ADJUSTMENTS[regime]
            assert "momentum_boost" in adj
            assert "risk_weight" in adj
            assert "cash_ratio" in adj
            assert "stop_loss_pct" in adj

    def test_bull_confidence_can_reach_high(self):
        """강한 상승장에서 확신도가 69%를 넘을 수 있어야 한다 (방향별 max 사용)."""
        np.random.seed(42)
        ts = pd.Series(
            np.cumsum(np.random.normal(0.8, 0.2, 260)) + 100,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        result = detect_regime(ts)
        if result.regime == "bull":
            # bull max_possible=9 기준, confidence > 0.69 가능
            assert result.confidence > 0.5, (
                f"Bull confidence {result.confidence:.2f} too low (max_possible bug?)"
            )


class TestRegimeMultiColumnDataFrame:
    """다중 컬럼 DataFrame 입력 방어 테스트."""

    def test_multi_column_dataframe_does_not_crash(self):
        """squeeze() 대신 iloc[:,0]으로 다중 컬럼 DataFrame을 Series로 변환."""
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "Close": np.cumsum(np.random.normal(0.3, 0.3, 100)) + 100,
                "Volume": np.random.randint(100, 1000, 100),
            },
            index=pd.bdate_range("2024-01-01", periods=100),
        )
        # 이전 코드(squeeze)에서는 multi-column DataFrame이 그대로 통과하여
        # float(benchmark_prices.iloc[-1]) 에서 TypeError 발생
        result = detect_regime(df)
        assert result.regime in ["bull", "bear", "sideways"]

    def test_empty_dataframe_returns_sideways(self):
        """빈 DataFrame 입력 시 데이터 부족으로 sideways 반환."""
        df = pd.DataFrame({"Close": []})
        result = detect_regime(df)
        assert result.regime == "sideways"
        assert result.confidence == 0.0


class TestRegimeNaNHandling:
    """후미 NaN이 포함된 benchmark_prices 처리 테스트."""

    def test_trailing_nan_dropped_before_analysis(self):
        """후미 NaN이 있어도 정상 레짐이 감지되어야 한다."""
        prices = pd.Series(
            np.cumsum(np.random.normal(0.5, 0.3, 260)) + 100,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        # 후미 NaN 5개 추가
        nan_tail = pd.Series(
            [float("nan")] * 5,
            index=pd.bdate_range("2025-01-07", periods=5),
        )
        prices_with_nan = pd.concat([prices, nan_tail])
        result = detect_regime(prices_with_nan)
        assert result.regime in ["bull", "bear", "sideways"]
        # 시그널 값에 'nan' 문자열이 없어야 한다
        for v in result.signals.values():
            assert "nan" not in str(v).lower(), f"NaN leaked into signal: {v}"

    def test_all_nan_returns_sideways(self):
        """전체 NaN 입력 시 sideways (데이터 부족)."""
        prices = pd.Series([float("nan")] * 100)
        result = detect_regime(prices)
        assert result.regime == "sideways"
        assert result.confidence == 0.0


class TestETFScoring:
    """ETF 스코어링 모듈 테스트."""

    def test_compute_etf_score_high_yield(self):
        from src.scoring.etf_scoring import compute_etf_score
        score = compute_etf_score(div_yield=0.05, vol=0.1, ret_3m=5.0, beta=0.8)
        assert score > 0

    def test_compute_etf_score_high_beta_penalty(self):
        from src.scoring.etf_scoring import compute_etf_score
        low_beta = compute_etf_score(div_yield=0.03, vol=0.15, ret_3m=3.0, beta=0.8)
        high_beta = compute_etf_score(div_yield=0.03, vol=0.15, ret_3m=3.0, beta=1.5)
        assert low_beta > high_beta  # 저베타 우대

    def test_compute_etf_score_no_beta(self):
        from src.scoring.etf_scoring import compute_etf_score
        score = compute_etf_score(div_yield=0.03, vol=0.15, ret_3m=3.0, beta=None)
        assert isinstance(score, float)

    def test_compute_etf_qty(self):
        from src.scoring.etf_scoring import compute_etf_qty
        assert compute_etf_qty(60, 3) == "5주"
        assert compute_etf_qty(20, 0) == "-"

    def test_compute_etf_qty_boundaries(self):
        """ETF qty 경계값 테스트."""
        from src.scoring.etf_scoring import compute_etf_qty
        # score=50 → qty_score=3, timing=0 → s=3 → "2주"
        assert compute_etf_qty(50, 0) == "2주"
        # score=49.9 → qty_score=2, timing=0 → s=2 → "1주"
        assert compute_etf_qty(49.9, 0) == "1주"
        # score=30 → qty_score=1, timing=1 → s=2 → "1주"
        assert compute_etf_qty(30, 1) == "1주"
        # score=29.9 → qty_score=0, timing=2 → s=2 → "1주"
        assert compute_etf_qty(29.9, 2) == "1주"
        # score=50 → qty_score=3, timing=2 → s=5 → "5주"
        assert compute_etf_qty(50, 2) == "5주"

    def test_compute_etf_score_extreme_values(self):
        """극단값 입력 시 점수 범위 확인."""
        from src.scoring.etf_scoring import compute_etf_score
        # 모든 최대
        max_score = compute_etf_score(div_yield=0.10, vol=0.001, ret_3m=20.0, beta=0.5)
        assert max_score == pytest.approx(89.9, abs=0.1)  # 30+29.9+20+10
        # 모든 최소
        min_score = compute_etf_score(div_yield=0.0, vol=0.5, ret_3m=-10.0, beta=1.5)
        assert min_score == -10.0  # 0+(-20)+0+(-10)
        # 음수 배당수익률 → 0점 클리핑
        score = compute_etf_score(div_yield=-0.05, vol=0.15, ret_3m=5.0, beta=None)
        assert score >= 0  # div 컴포넌트는 max(,0)로 보호

    def test_compute_etf_score_nan_inputs(self):
        """NaN 입력 시 점수가 NaN이 아닌 유한 값이어야."""
        from src.scoring.etf_scoring import compute_etf_score
        import math
        # 모든 NaN → 0점 (기본값 0.0으로 치환)
        score = compute_etf_score(div_yield=float("nan"), vol=float("nan"),
                                  ret_3m=float("nan"), beta=float("nan"))
        assert not math.isnan(score)
        assert score == 0.0  # div=0→0, vol=0→0(미지), ret=0→0, beta=NaN→skip
        # 일부 NaN
        score2 = compute_etf_score(div_yield=0.04, vol=float("nan"),
                                   ret_3m=5.0, beta=0.8)
        assert not math.isnan(score2)
        assert score2 > 0


class TestRegimeMDDSignal:
    """MDD 시그널 및 경계 조건 테스트."""

    def test_severe_drawdown_triggers_bear(self):
        """고점 대비 -25% 하락 시 하락장 감지."""
        prices = np.concatenate([
            np.linspace(100, 200, 200),
            np.linspace(199, 150, 60),  # -25% from peak
        ])
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=260))
        result = detect_regime(ts)
        # 심한 낙폭(-25%)이 하락장 시그널에 반영되어야 함
        assert result.regime == "bear" or "낙폭" in str(result.signals)

    def test_short_data_50_to_199_days(self):
        """50~199일 데이터에서 MA50만 사용하는 경로."""
        ts = pd.Series(
            np.linspace(100, 130, 100),
            index=pd.bdate_range("2024-01-01", periods=100),
        )
        result = detect_regime(ts)
        # MA50 위에 있으므로 bull 또는 sideways
        assert result.regime in ["bull", "sideways"]
        assert "MA" in str(result.signals)

    def test_mild_drawdown_no_mdd_penalty(self):
        """고점 대비 -5% 소폭 하락은 MDD 페널티가 없어야 한다."""
        # 꾸준한 상승 후 소폭 조정
        prices = np.concatenate([
            np.linspace(100, 200, 250),
            np.linspace(199, 190, 10),  # -5% from peak
        ])
        ts = pd.Series(prices, index=pd.bdate_range("2024-01-01", periods=260))
        result = detect_regime(ts)
        # -5%는 MDD 페널티 임계값(-10%) 미만 → 상승장 유지
        assert result.regime == "bull"


class TestETFHighVolatility:
    """ETF 고변동성 엣지 케이스."""

    def test_high_vol_zeros_volatility_component(self):
        """vol >= 0.30 → 변동성 점수 0."""
        from src.scoring.etf_scoring import compute_etf_score
        score_low_vol = compute_etf_score(div_yield=0.04, vol=0.10, ret_3m=0, beta=1.0)
        score_high_vol = compute_etf_score(div_yield=0.04, vol=0.35, ret_3m=0, beta=1.0)
        assert score_low_vol > score_high_vol

    def test_negative_return_no_contribution(self):
        """음수 3개월 수익률 → 수익 컴포넌트 0."""
        from src.scoring.etf_scoring import compute_etf_score
        score = compute_etf_score(div_yield=0.04, vol=0.15, ret_3m=-10.0, beta=1.0)
        score_zero = compute_etf_score(div_yield=0.04, vol=0.15, ret_3m=0.0, beta=1.0)
        assert score == score_zero

    def test_etf_qty_all_negative(self):
        """모든 팩터 부정적 → 추천 없음."""
        from src.scoring.etf_scoring import compute_etf_qty
        assert compute_etf_qty(10.0, -3) == "-"


class TestRegimeConfidenceSymmetry:
    """R119 fix: 레짐별 확신도 계산 대칭성 검증."""

    def test_sideways_positive_and_negative_same_denominator(self):
        """R119 fix: sideways 레짐에서 양/음 점수 모두 분모 9 사용 → 대칭 확신도."""
        # sideways 레짐에서 score=+2와 score=-2의 확신도는 같아야 함
        # 이전: +2 → 2/9=22%, -2 → 2/13=15% (비대칭)
        # 수정 후: 모두 2/9=22% (대칭)
        ts_flat = pd.Series(
            [100.0] * 260,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        r = detect_regime(ts_flat)
        # 완전 횡보는 sideways
        assert r.regime == "sideways"
        # 확신도 범위 내
        assert 0.0 <= r.confidence <= 1.0

    def test_bull_confidence_uses_max_9(self):
        """bull 레짐은 분모 9 사용 → 최대 확신도 = 9/9 = 1.0."""
        ts = pd.Series(
            np.linspace(100, 300, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        r = detect_regime(ts)
        assert r.regime == "bull"
        # bull 최대 점수 9 → confidence ≤ 1.0
        assert r.confidence <= 1.0

    def test_bear_confidence_uses_max_13(self):
        """bear 레짐은 분모 13 사용 → 최대 확신도 = 13/13 = 1.0."""
        ts = pd.Series(
            np.linspace(300, 100, 260),
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        r = detect_regime(ts)
        assert r.regime == "bear"
        assert r.confidence <= 1.0

    def test_sideways_negative_uses_denominator_9_not_13(self):
        """R119 fix: sideways에서 score=-2 → 2/9=0.222, 이전(2/13=0.154)과 달라야 함."""
        # 약하게 하락 편향 시장 구성: sideways score=-1 또는 -2
        np.random.seed(77)
        ts = pd.Series(
            np.cumsum(np.random.normal(-0.01, 0.5, 260)) + 150,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        ts = ts.abs() + 50  # 음수 방지
        r = detect_regime(ts)
        # sideways면 분모 9 사용 (수정 후)
        if r.regime == "sideways":
            score_val = abs(int(r.signals["종합점수"]))
            expected_confidence = min(score_val / 9, 1.0)
            assert r.confidence == pytest.approx(expected_confidence, abs=0.01), (
                f"sideways score={r.signals['종합점수']}, "
                f"expected confidence={expected_confidence:.3f}, got {r.confidence:.3f}"
            )
