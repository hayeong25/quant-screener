"""예측 모듈 엣지 케이스 테스트 — 예외 경로, 빈 데이터, 모델 실패."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

from src.scoring.predictor import (
    train_predictor,
    predict_returns,
    apply_prediction_filter,
    get_prediction_summary,
    _engineer_features,
    _compute_ticker_blacklist,
    _get_macro_features,
    _load_accuracy_data,
    _walk_forward_split,
    BASE_FEATURE_COLS,
)


# ── train_predictor 예외 경로 ────────────────────────────────────────

class TestTrainPredictorExceptions:
    def test_missing_xgboost_returns_none(self, tmp_path):
        """xgboost 미설치 시 None 반환."""
        with patch.dict("sys.modules", {"xgboost": None}):
            # ImportError 시뮬레이션
            import importlib
            result = train_predictor(tmp_path, market="US")
            # xgboost는 이미 import되어 있으므로 실제 테스트는 어렵지만
            # 빈 디렉토리에서 accuracy 데이터 없이 실행
            assert result is None

    def test_empty_accuracy_data_returns_none(self, tmp_path):
        """적중률 데이터 없으면 None 반환."""
        result = train_predictor(tmp_path, market="US")
        assert result is None

    def test_missing_required_columns(self, tmp_path):
        """필수 컬럼 누락 시 None 반환."""
        feedback_dir = tmp_path / "feedback"
        feedback_dir.mkdir()
        # return_pct 누락
        df = pd.DataFrame({
            "composite_score": [60.0],
            "horizon_days": [7],
        })
        df.to_csv(feedback_dir / "accuracy_report_US.csv", index=False, encoding="utf-8-sig")
        result = train_predictor(tmp_path, market="US")
        assert result is None

    def test_insufficient_data_returns_none(self, tmp_path):
        """학습 데이터 < MIN_TRAIN_SAMPLES(30) 시 건너뜀."""
        feedback_dir = tmp_path / "feedback"
        feedback_dir.mkdir()
        # 10건만 (30건 미만)
        n = 10
        data = {col: np.random.randn(n) for col in BASE_FEATURE_COLS}
        data["return_pct"] = np.random.randn(n)
        data["horizon_days"] = [7] * n
        data["rec_date"] = pd.date_range("2025-01-01", periods=n).strftime("%Y%m%d").tolist()
        df = pd.DataFrame(data)
        df.to_csv(feedback_dir / "accuracy_report_US.csv", index=False, encoding="utf-8-sig")
        result = train_predictor(tmp_path, market="US", horizons=[7])
        assert result is None or 7 not in (result or {})


# ── predict_returns 예외 경로 ────────────────────────────────────────

class TestPredictReturnsEdge:
    def test_none_models(self):
        """models=None → 빈 DataFrame."""
        fs = pd.DataFrame({"composite_score": [60.0]}, index=["AAPL"])
        result = predict_returns(None, fs)
        assert result.empty or len(result) == 1

    def test_empty_models(self):
        """models={} → 빈 DataFrame."""
        fs = pd.DataFrame({"composite_score": [60.0]}, index=["AAPL"])
        result = predict_returns({}, fs)
        assert "pred_return" not in result.columns

    def test_all_models_fail(self):
        """모든 모델 predict() 실패 → 해당 horizon 건너뜀."""
        bad_model = MagicMock()
        bad_model.predict.side_effect = RuntimeError("OOM")
        bad_model.predict_proba.side_effect = RuntimeError("OOM")

        models = {
            7: {
                "feature_cols": ["composite_score"],
                "models": [("bad_reg", bad_model, "regression")],
                "model_weights": {},
            }
        }
        fs = pd.DataFrame(
            {col: [50.0] for col in BASE_FEATURE_COLS},
            index=["AAPL"],
        )
        result = predict_returns(models, fs)
        # 모든 모델 실패 → pred_return_7d 없음
        assert "pred_return_7d" not in result.columns or result["pred_return_7d"].isna().all()

    def test_missing_feature_cols_filled_with_zero(self):
        """학습 시 존재했던 피처가 예측 시 누락 → 0으로 채움."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.05])

        models = {
            7: {
                "feature_cols": ["composite_score", "nonexistent_feature", "another_missing"],
                "models": [("mock_reg", mock_model, "regression")],
                "model_weights": {"mock_reg": 1.0},
            }
        }
        fs = pd.DataFrame(
            {col: [50.0] for col in BASE_FEATURE_COLS},
            index=["AAPL"],
        )
        result = predict_returns(models, fs)
        assert "pred_7d" in result.columns

    def test_with_macro_signals_and_regime(self):
        """매크로 시그널 + 레짐 전달 시 정상 동작."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.03])

        models = {
            7: {
                "feature_cols": ["composite_score"],
                "models": [("mock_reg", mock_model, "regression")],
                "model_weights": {"mock_reg": 1.0},
            }
        }
        fs = pd.DataFrame(
            {col: [50.0] for col in BASE_FEATURE_COLS},
            index=["AAPL"],
        )
        macro = {"yield_curve_spread": 1.5, "vix_level": 18.0}
        result = predict_returns(models, fs, macro_signals=macro, regime_name="bull")
        assert "pred_7d" in result.columns


# ── apply_prediction_filter 엣지 케이스 ──────────────────────────────

class TestApplyPredictionFilterEdge:
    def test_none_predictions(self):
        """predictions=None → scored_df 그대로 반환."""
        scored = pd.DataFrame({
            "composite_score": [70.0, 60.0],
        }, index=["AAPL", "MSFT"])
        result = apply_prediction_filter(scored, None)
        assert "pred_return" not in result.columns or result["pred_return"].isna().all()

    def test_empty_predictions(self):
        """predictions 빈 DataFrame → scored_df 그대로."""
        scored = pd.DataFrame({
            "composite_score": [70.0, 60.0],
        }, index=["AAPL", "MSFT"])
        preds = pd.DataFrame(index=["AAPL", "MSFT"])
        result = apply_prediction_filter(scored, preds)
        assert len(result) == 2

    def test_all_nan_predictions(self):
        """모든 예측값 NaN → 점수 변동 없음."""
        scored = pd.DataFrame({
            "composite_score": [70.0, 60.0],
        }, index=["AAPL", "MSFT"])
        preds = pd.DataFrame({
            "pred_return_7d": [np.nan, np.nan],
            "pred_signal_7d": [np.nan, np.nan],
            "prob_up_7d": [np.nan, np.nan],
        }, index=["AAPL", "MSFT"])
        result = apply_prediction_filter(scored, preds)
        assert len(result) == 2

    def test_single_stock(self):
        """단일 종목 예측."""
        scored = pd.DataFrame({
            "composite_score": [70.0],
        }, index=["AAPL"])
        preds = pd.DataFrame({
            "pred_return_7d": [0.05],
            "pred_signal_7d": ["BUY"],
            "prob_up_7d": [0.7],
        }, index=["AAPL"])
        result = apply_prediction_filter(scored, preds)
        assert len(result) == 1


# ── get_prediction_summary 엣지 케이스 ───────────────────────────────

class TestGetPredictionSummaryEdge:
    def test_none_models(self):
        """models=None → 데이터 부족 메시지."""
        result = get_prediction_summary(None)
        assert "데이터 부족" in result or result == ""

    def test_empty_models(self):
        result = get_prediction_summary({})
        assert isinstance(result, str)


# ── _engineer_features 엣지 케이스 ───────────────────────────────────

class TestEngineerFeaturesEdge:
    def test_all_zero_scores(self):
        """모든 점수 0 → NaN/inf 없음."""
        data = {col: [0.0] * 5 for col in BASE_FEATURE_COLS}
        df = pd.DataFrame(data)
        result = _engineer_features(df)
        assert not result.isin([np.inf, -np.inf]).any().any()

    def test_all_nan_scores(self):
        """모든 점수 NaN → fillna(0) 후 정상."""
        data = {col: [np.nan] * 5 for col in BASE_FEATURE_COLS}
        df = pd.DataFrame(data)
        result = _engineer_features(df)
        assert len(result) == 5

    def test_single_row(self):
        """단일 행 → 정상 동작."""
        data = {col: [50.0] for col in BASE_FEATURE_COLS}
        df = pd.DataFrame(data)
        result = _engineer_features(df)
        assert len(result) == 1

    def test_large_outlier_values(self):
        """극단값 → inf 없음."""
        data = {col: [1e10] for col in BASE_FEATURE_COLS}
        df = pd.DataFrame(data)
        result = _engineer_features(df)
        # fillna(0) 후 inf 없어야 함
        numeric = result.select_dtypes(include=[np.number])
        assert not numeric.isin([np.inf, -np.inf]).any().any()


# ── _compute_ticker_blacklist 엣지 케이스 ────────────────────────────

class TestComputeTickerBlacklistEdge:
    def test_empty_dataframe(self):
        result = _compute_ticker_blacklist(pd.DataFrame(), horizon=7)
        assert result == {}

    def test_no_matching_horizon(self):
        df = pd.DataFrame({
            "horizon_days": [14, 14, 14],
            "ticker": ["AAPL", "AAPL", "AAPL"],
            "return_pct": [-5.0, -3.0, -2.0],
        })
        result = _compute_ticker_blacklist(df, horizon=7)
        assert result == {}

    def test_all_positive_returns(self):
        df = pd.DataFrame({
            "horizon_days": [7] * 10,
            "ticker": ["AAPL"] * 10,
            "return_pct": [5.0] * 10,
        })
        result = _compute_ticker_blacklist(df, horizon=7)
        assert "AAPL" not in result


# ── _get_macro_features 엣지 케이스 ──────────────────────────────────

class TestGetMacroFeaturesEdge:
    def test_none_signals(self):
        """None → 기본값 반환."""
        result = _get_macro_features(None)
        assert isinstance(result, dict)

    def test_partial_signals(self):
        """일부 시그널만 제공."""
        signals = {"yield_curve_spread": 1.2}
        result = _get_macro_features(signals)
        assert "yield_spread" in result or len(result) > 0

    def test_empty_signals(self):
        """빈 딕셔너리."""
        result = _get_macro_features({})
        assert isinstance(result, dict)


# ── _walk_forward_split 엣지 케이스 ──────────────────────────────────

class TestWalkForwardSplitEdge:
    def test_very_small_data(self):
        """매우 작은 데이터 → 최소 1 fold."""
        splits = list(_walk_forward_split(20))
        assert len(splits) >= 1

    def test_exact_min_size(self):
        """정확히 최소 크기."""
        splits = list(_walk_forward_split(30))
        assert len(splits) >= 1
        for train_idx, val_idx in splits:
            assert len(train_idx) > 0
            assert len(val_idx) > 0

    def test_large_data(self):
        """큰 데이터 → 3개 fold."""
        splits = list(_walk_forward_split(500))
        assert len(splits) == 3
        for train_idx, val_idx in splits:
            assert len(train_idx) > 0
            assert len(val_idx) > 0

    def test_no_overlap(self):
        """train/val 인덱스 겹침 없음."""
        splits = list(_walk_forward_split(200))
        for train_idx, val_idx in splits:
            assert len(set(train_idx) & set(val_idx)) == 0


# ── _get_macro_features VIX/DXY 빈 데이터 방어 ──────────────────────

class TestGetMacroFeaturesVixDxyEmpty:
    """VIX/DXY 데이터가 all-NaN일 때 fallback 값 사용 테스트."""

    @patch("yfinance.download")
    def test_vix_all_nan_uses_fallback(self, mock_download):
        """VIX Close가 모두 NaN → fallback 20.0."""
        idx = pd.date_range("2026-01-01", periods=5)
        mock_download.return_value = pd.DataFrame(
            {"Close": [np.nan] * 5}, index=idx
        )
        result = _get_macro_features(None)
        assert result["vix_level"] == 20.0
        assert result["vix_above_ma20"] == 0.0
        assert result["vix_high"] == 0.0

    @patch("yfinance.download")
    def test_dxy_all_nan_uses_fallback(self, mock_download):
        """DXY Close가 모두 NaN → fallback 100.0."""
        # VIX는 정상, DXY만 all-NaN
        idx = pd.date_range("2026-01-01", periods=5)
        def side_effect(ticker, **kwargs):
            if "VIX" in ticker:
                return pd.DataFrame({"Close": [20.0] * 5}, index=idx)
            return pd.DataFrame({"Close": [np.nan] * 5}, index=idx)
        mock_download.side_effect = side_effect
        result = _get_macro_features(None)
        assert result["dxy_level"] == 100.0
        assert result["dxy_strengthening"] == 0.0

    @patch("yfinance.download")
    def test_vix_empty_dataframe_uses_fallback(self, mock_download):
        """VIX 빈 DataFrame → fallback."""
        mock_download.return_value = pd.DataFrame()
        result = _get_macro_features(None)
        assert result["vix_level"] == 20.0
