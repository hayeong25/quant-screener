"""ML 예측 모듈 v3 테스트 (앙상블 + 워크포워드 CV + 기술적 피처)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _make_accuracy_csv(tmp_dir: Path, n: int = 100, horizon: int = 7) -> Path:
    """더미 적중률 CSV 생성."""
    feedback_dir = tmp_dir / "feedback"
    feedback_dir.mkdir(parents=True, exist_ok=True)
    path = feedback_dir / "accuracy_report_US.csv"

    np.random.seed(42)
    rows = []
    for i in range(n):
        date_str = f"2026{(i % 12 + 1):02d}{(i % 28 + 1):02d}"
        cs = 50 + np.random.randn() * 15
        sv = 45 + np.random.randn() * 20
        # value score와 양의 상관관계 설정
        ret = sv * 0.05 + np.random.randn() * 2
        rows.append({
            "rec_date": date_str,
            "eval_date": f"2026-{(i % 12 + 1):02d}-{(i % 28 + 1):02d}",
            "ticker": f"T{i % 10}",
            "source": "top30",
            "horizon_days": horizon,
            "price_at_rec": 100.0,
            "price_at_eval": 100 + ret,
            "return_pct": ret,
            "benchmark_return_pct": np.random.randn() * 1.5,
            "excess_return_pct": np.random.randn() * 2,
            "was_positive": ret > 0,
            "beat_benchmark": np.random.random() > 0.5,
            "composite_score": cs,
            "timing_score": np.random.randint(-3, 4),
            "recommended_qty": "1주",
            "score_risk": 40 + np.random.randn() * 20,
            "score_quality": 50 + np.random.randn() * 20,
            "score_value": sv,
            "score_momentum": 55 + np.random.randn() * 20,
            "score_growth": 35 + np.random.randn() * 20,
            "score_sentiment": 50 + np.random.randn() * 15,
            "rsi_14": 30 + np.random.random() * 40,
            "ma20_distance_pct": np.random.randn() * 3,
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return tmp_dir


class TestFeatureEngineering:
    """피처 엔지니어링 테스트."""

    def test_engineer_features_creates_cross_features(self):
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0],
            "timing_score": [2],
            "score_risk": [70.0],
            "score_quality": [60.0],
            "score_value": [75.0],
            "score_momentum": [50.0],
            "score_growth": [40.0],
        })
        result = _engineer_features(df)
        assert "value_x_risk" in result.columns
        assert "value_x_quality" in result.columns
        assert "value_over_momentum" in result.columns
        assert "high_momentum_flag" in result.columns
        assert "timing_positive" in result.columns

    def test_engineer_features_handles_nan(self):
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [float("nan")],
            "timing_score": [0],
            "score_risk": [float("nan")],
            "score_quality": [50.0],
            "score_value": [60.0],
            "score_momentum": [0.0],
            "score_growth": [30.0],
        })
        result = _engineer_features(df)
        # NaN은 0으로 대체되어야 함
        assert not result["composite_score"].isna().any()

    def test_engineer_features_technical_indicators(self):
        """RSI/MA20 기술적 피처 파생 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0],
            "timing_score": [2],
            "score_risk": [70.0],
            "score_quality": [60.0],
            "score_value": [75.0],
            "score_momentum": [50.0],
            "score_growth": [40.0],
            "rsi_14": [25.0],  # 과매도
            "ma20_distance_pct": [-7.0],  # MA20 하방 이탈
        })
        result = _engineer_features(df)
        assert result.loc[0, "rsi_oversold"] == 1.0
        assert result.loc[0, "rsi_overbought"] == 0.0
        assert result.loc[0, "below_ma20"] == 1.0
        assert result.loc[0, "far_below_ma20"] == 1.0
        assert "value_rsi_signal" in result.columns


    def test_earnings_proximity_features(self):
        """실적 발표 근접 피처 생성 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 70.0],
            "timing_score": [2, 1],
            "score_risk": [70.0, 60.0],
            "score_quality": [60.0, 50.0],
            "score_value": [75.0, 65.0],
            "score_momentum": [50.0, 40.0],
            "score_growth": [40.0, 30.0],
            "earnings_proximity": [3, 30],  # 3일 vs 30일
        })
        result = _engineer_features(df)
        assert result.loc[0, "earnings_imminent"] == 1.0
        assert result.loc[1, "earnings_imminent"] == 0.0

    def test_short_squeeze_signal(self):
        """공매도 스퀴즈 시그널 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0],
            "timing_score": [2],
            "score_risk": [70.0],
            "score_quality": [60.0],
            "score_value": [75.0],
            "score_momentum": [50.0],
            "score_growth": [40.0],
            "rsi_14": [25.0],
            "short_pct_float": [15.0],
        })
        result = _engineer_features(df)
        assert result.loc[0, "short_squeeze_signal"] == 1.0

    def test_bb_width_features(self):
        """볼린저 밴드 폭 피처 생성 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 80.0],
            "timing_score": [2, 2],
            "score_risk": [70.0, 70.0],
            "score_quality": [60.0, 60.0],
            "score_value": [75.0, 75.0],
            "score_momentum": [50.0, 50.0],
            "score_growth": [40.0, 40.0],
            "bb_width_pct": [3.0, 20.0],  # 압축 vs 확장
        })
        result = _engineer_features(df)
        assert result.loc[0, "volatility_compressed"] == 1.0
        assert result.loc[1, "volatility_compressed"] == 0.0
        assert result.loc[0, "volatility_expanded"] == 0.0
        assert result.loc[1, "volatility_expanded"] == 1.0

    def test_macd_histogram_features(self):
        """MACD 히스토그램 피처 생성 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 80.0],
            "timing_score": [2, 2],
            "score_risk": [70.0, 70.0],
            "score_quality": [60.0, 60.0],
            "score_value": [75.0, 75.0],
            "score_momentum": [50.0, 50.0],
            "score_growth": [40.0, 40.0],
            "macd_histogram": [1.0, -1.0],
        })
        result = _engineer_features(df)
        assert result.loc[0, "macd_strong_bull"] == 1.0
        assert result.loc[1, "macd_strong_bear"] == 1.0
        assert "macd_momentum" in result.columns

    def test_short_mean_reversion_feature(self):
        """공매도 평균회귀 시그널 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 80.0],
            "timing_score": [2, 2],
            "score_risk": [70.0, 70.0],
            "score_quality": [60.0, 60.0],
            "score_value": [75.0, 75.0],
            "score_momentum": [50.0, 50.0],
            "score_growth": [40.0, 40.0],
            "rsi_14": [25.0, 60.0],
            "short_pct_float": [20.0, 5.0],
        })
        result = _engineer_features(df)
        assert result.loc[0, "short_squeeze_strong"] == 1.0
        assert result.loc[1, "short_squeeze_strong"] == 0.0
        assert result.loc[0, "short_mean_reversion"] > result.loc[1, "short_mean_reversion"]


    def test_price_position_features(self):
        """가격 위치 피처 생성 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 80.0, 80.0],
            "timing_score": [2, 2, 2],
            "score_risk": [70.0, 70.0, 70.0],
            "score_quality": [60.0, 60.0, 60.0],
            "score_value": [75.0, 75.0, 75.0],
            "score_momentum": [50.0, 50.0, 50.0],
            "score_growth": [40.0, 40.0, 40.0],
            "price_position_60d": [0.1, 0.9, 0.5],
        })
        result = _engineer_features(df)
        assert result.loc[0, "near_support"] == 1.0
        assert result.loc[1, "near_resistance"] == 1.0
        assert result.loc[2, "near_support"] == 0.0
        assert result.loc[2, "near_resistance"] == 0.0
        assert "value_at_support" in result.columns

    def test_momentum_acceleration_features(self):
        """모멘텀 가속도 피처 생성 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 80.0, 80.0],
            "timing_score": [2, 2, 2],
            "score_risk": [70.0, 70.0, 70.0],
            "score_quality": [60.0, 60.0, 60.0],
            "score_value": [75.0, 75.0, 75.0],
            "score_momentum": [50.0, 50.0, 50.0],
            "score_growth": [40.0, 40.0, 40.0],
            "momentum_acceleration": [5.0, -5.0, 0.0],
        })
        result = _engineer_features(df)
        assert result.loc[0, "momentum_accelerating"] == 1.0
        assert result.loc[1, "momentum_decelerating"] == 1.0
        assert result.loc[2, "momentum_accelerating"] == 0.0
        assert result.loc[2, "momentum_decelerating"] == 0.0

    def test_rsi_divergence_features(self):
        """RSI 다이버전스 피처 생성 검증."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 80.0, 80.0],
            "timing_score": [2, 2, 2],
            "score_risk": [70.0, 70.0, 70.0],
            "score_quality": [60.0, 60.0, 60.0],
            "score_value": [75.0, 75.0, 75.0],
            "score_momentum": [50.0, 50.0, 50.0],
            "score_growth": [40.0, 40.0, 40.0],
            "rsi_divergence": [15.0, -15.0, 0.0],
        })
        result = _engineer_features(df)
        assert result.loc[0, "bullish_divergence"] == 1.0
        assert result.loc[1, "bearish_divergence"] == 1.0
        assert result.loc[2, "bullish_divergence"] == 0.0
        assert result.loc[2, "bearish_divergence"] == 0.0


class TestTickerBlacklist:
    """티커 블랙리스트 테스트."""

    def test_blacklist_identifies_repeat_losers(self):
        from src.scoring.predictor import _compute_ticker_blacklist
        acc = pd.DataFrame({
            "horizon_days": [7] * 6,
            "ticker": ["BAD"] * 4 + ["GOOD"] * 2,
            "return_pct": [-5.0, -4.0, -6.0, -3.5, 2.0, 1.5],
        })
        bl = _compute_ticker_blacklist(acc, horizon=7)
        assert "BAD" in bl
        assert "GOOD" not in bl
        assert 0 < bl["BAD"] <= 0.5

    def test_blacklist_empty_for_good_tickers(self):
        from src.scoring.predictor import _compute_ticker_blacklist
        acc = pd.DataFrame({
            "horizon_days": [7] * 4,
            "ticker": ["A", "A", "B", "B"],
            "return_pct": [2.0, 1.5, 0.5, 1.0],
        })
        bl = _compute_ticker_blacklist(acc, horizon=7)
        assert len(bl) == 0


class TestTrainPredictor:
    """앙상블 모델 학습 테스트."""

    def test_train_with_sufficient_data(self):
        from src.scoring.predictor import train_predictor
        with tempfile.TemporaryDirectory() as tmp:
            _make_accuracy_csv(Path(tmp), n=100, horizon=7)
            models = train_predictor(Path(tmp), market="US", horizons=[7])
            assert models is not None
            assert 7 in models
            assert "models" in models[7]  # 앙상블 모델 리스트
            assert len(models[7]["models"]) >= 3  # XGB reg + cls + RF
            m = models[7]["metrics"]
            assert "direction_accuracy" in m
            assert "cls_accuracy" in m
            assert "top20_avg_return" in m
            assert "n_ensemble_models" in m

    def test_train_insufficient_data(self):
        from src.scoring.predictor import train_predictor
        with tempfile.TemporaryDirectory() as tmp:
            _make_accuracy_csv(Path(tmp), n=10, horizon=7)
            models = train_predictor(Path(tmp), market="US", horizons=[7])
            assert models is None

    def test_train_no_file(self):
        from src.scoring.predictor import train_predictor
        with tempfile.TemporaryDirectory() as tmp:
            models = train_predictor(Path(tmp), market="US")
            assert models is None


class TestPredictReturns:
    """앙상블 예측 테스트."""

    def test_predict_with_ensemble(self):
        from src.scoring.predictor import train_predictor, predict_returns
        with tempfile.TemporaryDirectory() as tmp:
            _make_accuracy_csv(Path(tmp), n=100, horizon=7)
            models = train_predictor(Path(tmp), market="US", horizons=[7])
            assert models is not None

            factor_scores = pd.DataFrame({
                "composite_score": [80, 60, 40],
                "timing_score": [2, 0, -1],
                "score_risk": [70, 50, 30],
                "score_quality": [80, 60, 40],
                "score_value": [75, 55, 35],
                "score_momentum": [65, 50, 45],
                "score_growth": [60, 50, 30],
            }, index=["HIGH", "MED", "LOW"])

            preds = predict_returns(models, factor_scores)
            assert "pred_7d" in preds.columns
            assert "pred_return" in preds.columns
            assert "prob_up_7d" in preds.columns
            assert "pred_signal" in preds.columns
            assert len(preds) == 3

    def test_predict_empty_models(self):
        from src.scoring.predictor import predict_returns
        factor_scores = pd.DataFrame({"composite_score": [80]}, index=["A"])
        result = predict_returns(None, factor_scores)
        assert result.empty or len(result.columns) == 0

    def test_predict_empty_dict_models(self):
        """models={}도 None과 동일하게 빈 DataFrame 반환."""
        from src.scoring.predictor import predict_returns
        factor_scores = pd.DataFrame({"composite_score": [80, 75]}, index=["A", "B"])
        result = predict_returns({}, factor_scores)
        assert result.empty or len(result.columns) == 0
        # 인덱스가 입력과 동일한지 확인
        assert list(result.index) == ["A", "B"]


class TestApplyPredictionFilter:
    """예측 필터 v2 테스트."""

    def test_filter_penalizes_negative_predictions(self):
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0, 75.0, 70.0],
            "rank": [1, 2, 3],
            "score_value": [60, 55, 50],
        }, index=["A", "B", "C"])

        predictions = pd.DataFrame({
            "pred_return": [2.0, -2.0, 0.5],
            "prob_up": [0.7, 0.3, 0.55],
            "pred_signal": ["매수", "매도", "중립"],
            "pred_confidence": [2.0, 2.0, 0.5],
        }, index=["A", "B", "C"])

        result = apply_prediction_filter(scored, predictions)
        # B는 pred_return < -1 + prob_up < 0.4 → 이중 페널티
        assert result.loc["B", "composite_score"] < scored.loc["B", "composite_score"]
        assert result.loc["A", "rank"] < result.loc["B", "rank"]

    def test_prediction_weight_default_25pct(self):
        """기본 예측 반영 비중이 25%인지 확인."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0],
            "rank": [1],
        }, index=["A"])
        predictions = pd.DataFrame({
            "pred_return": [5.0],
            "prob_up": [0.8],
            "pred_signal": ["매수"],
            "pred_confidence": [4.0],
        }, index=["A"])
        result = apply_prediction_filter(scored, predictions)
        # 80 * 0.75 + 100 * 0.25 = 85.0
        assert abs(result.loc["A", "composite_score"] - 85.0) < 0.5

    def test_adaptive_weight_high_confidence(self):
        """모델 신뢰도 높으면 예측 반영 비중 증가."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0],
            "rank": [1],
        }, index=["A"])
        predictions = pd.DataFrame({
            "pred_return": [5.0],
            "prob_up": [0.8],
            "pred_signal": ["매수"],
            "pred_confidence": [4.0],
        }, index=["A"])
        # 승률 70% → weight 30%
        result = apply_prediction_filter(scored, predictions, model_confidence=0.70)
        # 80 * 0.70 + 100 * 0.30 = 86.0
        assert abs(result.loc["A", "composite_score"] - 86.0) < 0.5

    def test_adaptive_weight_low_confidence(self):
        """모델 신뢰도 낮으면 예측 반영 비중 감소."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0],
            "rank": [1],
        }, index=["A"])
        predictions = pd.DataFrame({
            "pred_return": [5.0],
            "prob_up": [0.8],
            "pred_signal": ["매수"],
            "pred_confidence": [4.0],
        }, index=["A"])
        # 승률 50% → weight 10% (0.5-0.4=0.1)
        result = apply_prediction_filter(scored, predictions, model_confidence=0.50)
        # min(0.35, max(0.15, 0.10)) = 0.15
        # 80 * 0.85 + 100 * 0.15 = 83.0
        assert abs(result.loc["A", "composite_score"] - 83.0) < 0.5


    def test_earnings_proximity_penalty(self):
        """실적 발표 근접 시 composite_score 감점."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0, 80.0],
            "rank": [1, 2],
            "earnings_proximity": [3, 30],
        }, index=["NEAR", "FAR"])
        predictions = pd.DataFrame({
            "pred_return": [1.0, 1.0],
            "prob_up": [0.6, 0.6],
            "pred_signal": ["매수", "매수"],
            "pred_confidence": [1.0, 1.0],
        }, index=["NEAR", "FAR"])
        result = apply_prediction_filter(scored, predictions)
        # NEAR는 실적 근접 감점 (-8%)
        assert result.loc["NEAR", "composite_score"] < result.loc["FAR", "composite_score"]


class TestGetPredictionSummary:
    """요약 테스트."""

    def test_summary_format_v3(self):
        from src.scoring.predictor import get_prediction_summary
        models = {
            7: {
                "metrics": {
                    "direction_accuracy": 65.0,
                    "cls_accuracy": 62.0,
                    "top20_avg_return": 1.5,
                    "top20_winrate": 70.0,
                    "n_cv_folds": 3,
                    "cv_top20_avg_return": 1.2,
                    "cv_direction_accuracy": 63.0,
                    "feature_importance": {"value_x_risk": 0.2, "score_value": 0.18},
                }
            }
        }
        summary = get_prediction_summary(models)
        assert "앙상블" in summary
        assert "7일" in summary
        assert "TOP20" in summary
        assert "CV" in summary

    def test_empty_summary(self):
        from src.scoring.predictor import get_prediction_summary
        assert "데이터 부족" in get_prediction_summary({})


class TestMacroFeatures:
    """매크로 피처 파이프라인 통합 테스트."""

    def test_macro_from_pipeline_signals(self):
        """pipeline macro_signals가 있으면 API 호출 없이 재활용."""
        from src.scoring.predictor import _get_macro_features
        signals = {
            "fear_greed_value": 22.0,
            "vix_level": 30.0,
            "vix_ma20": 20.0,
            "yield_curve_spread": -0.5,
            "yield_curve_signal": "inverted",
            "market_breadth_score": -0.7,
        }
        result = _get_macro_features(signals)
        assert result["fear_greed"] == 22.0
        assert result["fear_greed_extreme_fear"] == 1.0
        assert result["vix_high"] == 1.0
        assert result["vix_above_ma20"] == 1.0
        assert result["yield_curve_inverted"] == 1.0
        assert result["market_breadth"] == -0.7

    def test_macro_without_signals_uses_defaults(self):
        """macro_signals=None이면 기본값 폴백."""
        from src.scoring.predictor import _get_macro_features
        result = _get_macro_features(None)
        assert "fear_greed" in result
        assert "vix_level" in result
        assert "yield_curve_spread" in result


class TestWalkForwardSplit:
    """워크포워드 분할 테스트."""

    def test_walk_forward_produces_folds(self):
        from src.scoring.predictor import _walk_forward_split
        folds = list(_walk_forward_split(200, n_folds=3, gap=5))
        assert len(folds) >= 1
        for train_idx, val_idx in folds:
            # 학습 데이터가 검증 데이터보다 앞에 위치
            assert train_idx.max() < val_idx.min()
            # gap 존재
            assert val_idx.min() - train_idx.max() > 1

    def test_walk_forward_small_data_fallback(self):
        """데이터가 적으면 단순 70/30 폴백."""
        from src.scoring.predictor import _walk_forward_split
        folds = list(_walk_forward_split(30, n_folds=3, gap=5))
        assert len(folds) == 1  # 단일 분할


class TestStopLossUpdate:
    """손절 기준 -6% 유지 검증."""

    def test_default_config_is_minus_6(self):
        from src.scoring.sell_signals import DEFAULT_CONFIG
        assert DEFAULT_CONFIG["stop_loss_pct"] == -6.0

    def test_stop_loss_triggers_at_minus_6(self):
        from src.scoring.sell_signals import compute_sell_signals
        ts = pd.Series(np.linspace(100, 93.5, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        assert any("손절" in r for r in result.reasons)

    def test_no_stop_loss_at_minus_5(self):
        from src.scoring.sell_signals import compute_sell_signals
        ts = pd.Series(np.linspace(100, 95, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        assert not any("손절 기준 도달" in r for r in result.reasons)


class TestFactorWeightSum:
    """팩터 가중치 합 = 1.00 검증."""

    def test_factors_yaml_weight_sum(self):
        import yaml
        with open("config/factors.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        total = sum(cat["weight"] for cat in cfg["categories"].values())
        assert abs(total - 1.0) < 0.01, f"factors.yaml weight sum: {total}"

    def test_factors_conservative_weight_sum(self):
        import yaml
        with open("config/factors_conservative.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        total = sum(cat["weight"] for cat in cfg["categories"].values())
        assert abs(total - 1.0) < 0.01, f"factors_conservative.yaml weight sum: {total}"


# ── 피처 엔지니어링 엣지 케이스 ─────────────────────────────────────

class TestFeatureEngineeringEdgeCases:
    """_engineer_features 추가 엣지 케이스."""

    def test_empty_dataframe(self):
        """빈 DataFrame → 빈 결과."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame()
        result = _engineer_features(df)
        assert result.empty

    def test_only_composite_score(self):
        """composite_score만 있어도 크래시 없음."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({"composite_score": [80.0, 60.0]})
        result = _engineer_features(df)
        assert "composite_score" in result.columns
        assert len(result) == 2

    def test_all_nan_scores(self):
        """모든 스코어가 NaN이면 0으로 채워짐."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [float("nan")] * 3,
            "timing_score": [float("nan")] * 3,
            "score_risk": [float("nan")] * 3,
            "score_quality": [float("nan")] * 3,
            "score_value": [float("nan")] * 3,
            "score_momentum": [float("nan")] * 3,
            "score_growth": [float("nan")] * 3,
        })
        result = _engineer_features(df)
        # 모든 기본 피처가 0으로 채워져야 함
        for col in ["composite_score", "score_risk", "score_value"]:
            assert not result[col].isna().any()
            assert (result[col] == 0.0).all()

    def test_zero_momentum_no_division_error(self):
        """score_momentum=0 → value_over_momentum에서 0으로 나누기 없음."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0],
            "timing_score": [2],
            "score_risk": [70.0],
            "score_quality": [60.0],
            "score_value": [75.0],
            "score_momentum": [0.0],
            "score_growth": [0.0],
        })
        result = _engineer_features(df)
        assert np.isfinite(result.loc[0, "value_over_momentum"])
        assert np.isfinite(result.loc[0, "risk_over_growth"])

    def test_extreme_rsi_values(self):
        """RSI 극값(0, 100) 처리."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0, 80.0],
            "timing_score": [2, 2],
            "score_risk": [70.0, 70.0],
            "score_quality": [60.0, 60.0],
            "score_value": [75.0, 75.0],
            "score_momentum": [50.0, 50.0],
            "score_growth": [40.0, 40.0],
            "rsi_14": [0.0, 100.0],
        })
        result = _engineer_features(df)
        assert result.loc[0, "rsi_oversold"] == 1.0
        assert result.loc[1, "rsi_overbought"] == 1.0

    def test_string_scores_coerced(self):
        """문자열 스코어 → pd.to_numeric으로 변환."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": ["80.0", "invalid"],
            "timing_score": ["2", "bad"],
            "score_risk": ["70.0", "50.0"],
            "score_quality": ["60.0", "40.0"],
            "score_value": ["75.0", "55.0"],
            "score_momentum": ["50.0", "30.0"],
            "score_growth": ["40.0", "20.0"],
        })
        result = _engineer_features(df)
        # "invalid" → NaN → 0.0
        assert result.loc[1, "composite_score"] == 0.0
        assert result.loc[1, "timing_score"] == 0.0

    def test_garp_score_calculation(self):
        """GARP 점수 = (value+quality+risk) / 3."""
        from src.scoring.predictor import _engineer_features
        df = pd.DataFrame({
            "composite_score": [80.0],
            "timing_score": [2],
            "score_risk": [60.0],
            "score_quality": [90.0],
            "score_value": [75.0],
            "score_momentum": [50.0],
            "score_growth": [40.0],
        })
        result = _engineer_features(df)
        expected_garp = (75.0 + 90.0 + 60.0) / 3
        assert abs(result.loc[0, "garp_score"] - expected_garp) < 1e-6

    def test_score_consistency_calculation(self):
        """스코어 일관성: 분산 낮으면 consistency 높음."""
        from src.scoring.predictor import _engineer_features
        # 균일 점수 → 일관성 높음
        df_uniform = pd.DataFrame({
            "composite_score": [50.0],
            "timing_score": [0],
            "score_risk": [50.0],
            "score_quality": [50.0],
            "score_value": [50.0],
            "score_momentum": [50.0],
            "score_growth": [50.0],
        })
        # 불균일 점수 → 일관성 낮음
        df_diverse = pd.DataFrame({
            "composite_score": [50.0],
            "timing_score": [0],
            "score_risk": [10.0],
            "score_quality": [90.0],
            "score_value": [20.0],
            "score_momentum": [80.0],
            "score_growth": [50.0],
        })
        r1 = _engineer_features(df_uniform)
        r2 = _engineer_features(df_diverse)
        assert r1.loc[0, "score_consistency"] > r2.loc[0, "score_consistency"]


class TestPredictionFilterEdgeCases:
    """apply_prediction_filter 엣지 케이스."""

    def test_empty_predictions(self):
        """빈 predictions → scored 그대로 반환."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0, 70.0],
            "rank": [1, 2],
        }, index=["A", "B"])
        predictions = pd.DataFrame()
        result = apply_prediction_filter(scored, predictions)
        assert result.loc["A", "composite_score"] == 80.0

    def test_mismatched_index(self):
        """predictions에 없는 종목은 원래 점수 유지."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0, 70.0],
            "rank": [1, 2],
        }, index=["A", "B"])
        predictions = pd.DataFrame({
            "pred_return": [5.0],
            "prob_up": [0.8],
            "pred_signal": ["매수"],
            "pred_confidence": [3.0],
        }, index=["A"])
        result = apply_prediction_filter(scored, predictions)
        # B는 predictions에 없으므로 원래 점수
        assert result.loc["B", "composite_score"] == 70.0

    def test_none_predictions(self):
        """predictions=None → scored 그대로."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0],
            "rank": [1],
        }, index=["A"])
        result = apply_prediction_filter(scored, None)
        assert result.loc["A", "composite_score"] == 80.0
