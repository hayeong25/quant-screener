"""ML 예측 모듈 v2 테스트 (앙상블 + 피처 확장)."""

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

    def test_prediction_weight_is_25pct(self):
        """예측 반영 비중이 25%인지 확인."""
        from src.scoring.predictor import apply_prediction_filter
        scored = pd.DataFrame({
            "composite_score": [80.0],
            "rank": [1],
        }, index=["A"])
        # pred_return=+5 → pred_score = (5+5)/10*100 = 100
        predictions = pd.DataFrame({
            "pred_return": [5.0],
            "prob_up": [0.8],
            "pred_signal": ["매수"],
            "pred_confidence": [4.0],
        }, index=["A"])
        result = apply_prediction_filter(scored, predictions)
        # 80 * 0.75 + 100 * 0.25 = 85.0
        assert abs(result.loc["A", "composite_score"] - 85.0) < 0.5


class TestGetPredictionSummary:
    """요약 테스트."""

    def test_summary_format_v2(self):
        from src.scoring.predictor import get_prediction_summary
        models = {
            7: {
                "metrics": {
                    "direction_accuracy": 65.0,
                    "cls_accuracy": 62.0,
                    "top20_avg_return": 1.5,
                    "top20_winrate": 70.0,
                    "feature_importance": {"value_x_risk": 0.2, "score_value": 0.18},
                }
            }
        }
        summary = get_prediction_summary(models)
        assert "앙상블" in summary
        assert "7일" in summary
        assert "TOP20" in summary

    def test_empty_summary(self):
        from src.scoring.predictor import get_prediction_summary
        assert "데이터 부족" in get_prediction_summary({})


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
