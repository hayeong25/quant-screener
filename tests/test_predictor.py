"""ML 예측 모듈 테스트."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


class TestTrainPredictor:
    """train_predictor 학습 테스트."""

    def _make_accuracy_csv(self, tmp_dir: Path, n: int = 100, horizon: int = 7) -> Path:
        """더미 적중률 CSV 생성."""
        feedback_dir = tmp_dir / "feedback"
        feedback_dir.mkdir(parents=True, exist_ok=True)
        path = feedback_dir / "accuracy_report_US.csv"

        np.random.seed(42)
        rows = []
        for i in range(n):
            date_str = f"2026{(i % 12 + 1):02d}{(i % 28 + 1):02d}"
            rows.append({
                "rec_date": date_str,
                "eval_date": f"2026-{(i % 12 + 1):02d}-{(i % 28 + 1):02d}",
                "ticker": f"T{i % 10}",
                "source": "top30",
                "horizon_days": horizon,
                "price_at_rec": 100.0,
                "price_at_eval": 100 + np.random.randn() * 5,
                "return_pct": np.random.randn() * 3,
                "benchmark_return_pct": np.random.randn() * 1.5,
                "excess_return_pct": np.random.randn() * 2,
                "was_positive": np.random.random() > 0.5,
                "beat_benchmark": np.random.random() > 0.5,
                "composite_score": 50 + np.random.randn() * 15,
                "timing_score": np.random.randint(-3, 4),
                "recommended_qty": "1주",
                "score_risk": 40 + np.random.randn() * 20,
                "score_quality": 50 + np.random.randn() * 20,
                "score_value": 45 + np.random.randn() * 20,
                "score_momentum": 55 + np.random.randn() * 20,
                "score_growth": 35 + np.random.randn() * 20,
            })
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return tmp_dir

    def test_train_with_sufficient_data(self):
        """충분한 데이터로 학습이 성공한다."""
        from src.scoring.predictor import train_predictor
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self._make_accuracy_csv(tmp_path, n=100, horizon=7)
            models = train_predictor(tmp_path, market="US", horizons=[7])
            assert models is not None
            assert 7 in models
            assert "model" in models[7]
            assert "metrics" in models[7]
            m = models[7]["metrics"]
            assert "direction_accuracy" in m
            assert 0 <= m["direction_accuracy"] <= 100

    def test_train_insufficient_data(self):
        """데이터 부족 시 None을 반환한다."""
        from src.scoring.predictor import train_predictor
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self._make_accuracy_csv(tmp_path, n=10, horizon=7)
            models = train_predictor(tmp_path, market="US", horizons=[7])
            # 10건 < MIN_TRAIN_SAMPLES(50)
            assert models is None

    def test_train_no_file(self):
        """적중률 파일이 없으면 None을 반환한다."""
        from src.scoring.predictor import train_predictor
        with tempfile.TemporaryDirectory() as tmp:
            models = train_predictor(Path(tmp), market="US")
            assert models is None


class TestPredictReturns:
    """predict_returns 예측 테스트."""

    def test_predict_with_model(self):
        """학습된 모델로 예측이 올바르게 반환된다."""
        from src.scoring.predictor import train_predictor, predict_returns
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 학습 데이터 생성
            feedback_dir = tmp_path / "feedback"
            feedback_dir.mkdir(parents=True, exist_ok=True)
            path = feedback_dir / "accuracy_report_US.csv"

            np.random.seed(42)
            rows = []
            for i in range(100):
                cs = 50 + np.random.randn() * 15
                ret = cs * 0.1 + np.random.randn() * 2  # score와 양의 상관관계
                rows.append({
                    "rec_date": f"2026{(i % 12 + 1):02d}{(i % 28 + 1):02d}",
                    "eval_date": f"2026-{(i % 12 + 1):02d}-{(i % 28 + 1):02d}",
                    "ticker": f"T{i}",
                    "source": "top30",
                    "horizon_days": 7,
                    "price_at_rec": 100.0,
                    "price_at_eval": 100 + ret,
                    "return_pct": ret,
                    "benchmark_return_pct": 0,
                    "excess_return_pct": ret,
                    "was_positive": ret > 0,
                    "beat_benchmark": ret > 0,
                    "composite_score": cs,
                    "timing_score": 0,
                    "recommended_qty": "-",
                    "score_risk": 50 + np.random.randn() * 10,
                    "score_quality": 50 + np.random.randn() * 10,
                    "score_value": 50 + np.random.randn() * 10,
                    "score_momentum": 50 + np.random.randn() * 10,
                    "score_growth": 50 + np.random.randn() * 10,
                })
            pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")

            models = train_predictor(tmp_path, market="US", horizons=[7])
            assert models is not None

            # 예측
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
            assert "pred_signal" in preds.columns
            assert len(preds) == 3

    def test_predict_empty_models(self):
        """모델이 없으면 빈 DataFrame을 반환한다."""
        from src.scoring.predictor import predict_returns
        factor_scores = pd.DataFrame({"composite_score": [80]}, index=["A"])
        result = predict_returns(None, factor_scores)
        assert result.empty or len(result.columns) == 0


class TestApplyPredictionFilter:
    """apply_prediction_filter 테스트."""

    def test_filter_penalizes_negative_predictions(self):
        """예측 손실 종목의 composite_score가 감소한다."""
        from src.scoring.predictor import apply_prediction_filter

        scored = pd.DataFrame({
            "composite_score": [80.0, 75.0, 70.0],
            "rank": [1, 2, 3],
            "score_value": [60, 55, 50],
        }, index=["A", "B", "C"])

        predictions = pd.DataFrame({
            "pred_return": [2.0, -2.0, 0.5],
            "pred_signal": ["매수", "매도", "중립"],
            "pred_confidence": [2.0, 2.0, 0.5],
        }, index=["A", "B", "C"])

        result = apply_prediction_filter(scored, predictions)
        # B는 pred_return < -1 → 페널티 → 점수 하락
        assert result.loc["B", "composite_score"] < scored.loc["B", "composite_score"]
        # A는 양수 예측 → 점수 유지 또는 상승
        assert result.loc["A", "rank"] < result.loc["B", "rank"]

    def test_filter_with_empty_predictions(self):
        """빈 예측이면 원본 반환."""
        from src.scoring.predictor import apply_prediction_filter

        scored = pd.DataFrame({
            "composite_score": [80.0],
            "rank": [1],
        }, index=["A"])
        result = apply_prediction_filter(scored, pd.DataFrame())
        assert result.loc["A", "composite_score"] == 80.0


class TestGetPredictionSummary:
    """get_prediction_summary 테스트."""

    def test_summary_format(self):
        """요약 문자열 포맷이 올바르다."""
        from src.scoring.predictor import get_prediction_summary

        models = {
            7: {
                "metrics": {
                    "horizon": 7,
                    "direction_accuracy": 58.5,
                    "filtered_avg_return": 1.23,
                    "improvement_pct": 0.87,
                    "feature_importance": {
                        "score_value": 0.35,
                        "composite_score": 0.25,
                        "score_risk": 0.15,
                    },
                }
            }
        }
        summary = get_prediction_summary(models)
        assert "예측 모델 성능" in summary
        assert "7일" in summary
        assert "58%" in summary

    def test_empty_summary(self):
        """모델이 없으면 데이터 부족 메시지."""
        from src.scoring.predictor import get_prediction_summary
        summary = get_prediction_summary({})
        assert "데이터 부족" in summary


class TestStopLossUpdate:
    """손절 기준 -6% 변경 검증."""

    def test_default_config_is_minus_6(self):
        """DEFAULT_CONFIG stop_loss_pct가 -6.0이다."""
        from src.scoring.sell_signals import DEFAULT_CONFIG
        assert DEFAULT_CONFIG["stop_loss_pct"] == -6.0

    def test_stop_loss_triggers_at_minus_6(self):
        """-6% 손실에서 손절 시그널이 발생한다."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=93.5 → pnl=-6.5%
        ts = pd.Series(np.linspace(100, 93.5, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        assert any("손절" in r for r in result.reasons)
        assert result.action == "전량 매도"

    def test_no_stop_loss_at_minus_5(self):
        """-5% 손실에서는 손절 시그널이 발생하지 않는다."""
        from src.scoring.sell_signals import compute_sell_signals
        # cost=100, current=95 → pnl=-5%
        ts = pd.Series(np.linspace(100, 95, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        has_stop_loss = any("손절 기준 도달" in r for r in result.reasons)
        assert not has_stop_loss
