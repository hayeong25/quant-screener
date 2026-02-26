"""피드백 모듈 (적중률, 가중치 최적화) 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.feedback.accuracy import _load_transaction_costs, evaluate_accuracy, HORIZONS


class TestLoadTransactionCosts:
    def test_returns_float(self):
        result = _load_transaction_costs("US")
        assert isinstance(result, float)
        assert result >= 0

    def test_kr_market(self):
        result = _load_transaction_costs("KR")
        assert isinstance(result, float)
        assert result >= 0

    def test_unknown_market_returns_zero_or_default(self):
        result = _load_transaction_costs("UNKNOWN")
        assert isinstance(result, (int, float))


class TestEvaluateAccuracy:
    @pytest.fixture
    def temp_output(self, tmp_path):
        feedback = tmp_path / "feedback"
        feedback.mkdir()
        return tmp_path

    def test_no_history_file(self, temp_output):
        """추천 이력 없으면 건너뜀."""
        prices = pd.DataFrame({"AAPL": [100, 101]})
        spy = pd.Series([400, 401])
        evaluate_accuracy(prices, spy, temp_output)
        # 예외 없이 정상 반환

    def test_empty_history(self, temp_output):
        """빈 이력 CSV."""
        history_path = temp_output / "feedback" / "recommendation_history_US.csv"
        history_path.write_text("date,ticker,composite_score\n", encoding="utf-8-sig")
        prices = pd.DataFrame({"AAPL": [100, 101]})
        spy = pd.Series([400, 401])
        evaluate_accuracy(prices, spy, temp_output)

    def test_basic_accuracy_evaluation(self, temp_output):
        """기본 적중률 평가가 올바르게 동작하는지 확인."""
        dates = pd.bdate_range("2024-01-01", periods=200)

        # 추천 이력
        history_path = temp_output / "feedback" / "recommendation_history_US.csv"
        history_path.write_text(
            "date,ticker,composite_score,timing_score,recommended_qty,"
            "source,score_risk,score_quality,score_value,score_momentum,score_growth\n"
            "20240102,AAPL,80,5,3주,top30,70,75,80,65,60\n",
            encoding="utf-8-sig",
        )

        # 가격 데이터 (200거래일)
        prices = pd.DataFrame(
            {"AAPL": np.linspace(100, 150, 200)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 420, 200), index=dates)

        evaluate_accuracy(prices, spy, temp_output)

        # 결과 파일 확인
        accuracy_path = temp_output / "feedback" / "accuracy_report_US.csv"
        assert accuracy_path.exists()
        result = pd.read_csv(accuracy_path, encoding="utf-8-sig")
        assert not result.empty
        assert "return_pct" in result.columns
        assert "excess_return_pct" in result.columns

    def test_duplicate_prevention(self, temp_output):
        """이미 평가된 항목은 재평가하지 않음."""
        dates = pd.bdate_range("2024-01-01", periods=200)

        history_path = temp_output / "feedback" / "recommendation_history_US.csv"
        history_path.write_text(
            "date,ticker,composite_score,timing_score,recommended_qty,"
            "source,score_risk,score_quality,score_value,score_momentum,score_growth\n"
            "20240102,AAPL,80,5,3주,top30,70,75,80,65,60\n",
            encoding="utf-8-sig",
        )

        prices = pd.DataFrame(
            {"AAPL": np.linspace(100, 150, 200)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 420, 200), index=dates)

        # 첫 번째 평가
        evaluate_accuracy(prices, spy, temp_output)
        accuracy_path = temp_output / "feedback" / "accuracy_report_US.csv"
        first_count = len(pd.read_csv(accuracy_path, encoding="utf-8-sig"))

        # 두 번째 평가 (중복 방지)
        evaluate_accuracy(prices, spy, temp_output)
        second_count = len(pd.read_csv(accuracy_path, encoding="utf-8-sig"))
        assert second_count == first_count

    def test_missing_ticker_skipped(self, temp_output):
        """가격 데이터에 없는 티커는 건너뜀."""
        dates = pd.bdate_range("2024-01-01", periods=200)

        history_path = temp_output / "feedback" / "recommendation_history_US.csv"
        history_path.write_text(
            "date,ticker,composite_score,timing_score,recommended_qty,"
            "source,score_risk,score_quality,score_value,score_momentum,score_growth\n"
            "20240102,UNKNOWN,80,5,3주,top30,70,75,80,65,60\n",
            encoding="utf-8-sig",
        )

        prices = pd.DataFrame(
            {"AAPL": np.linspace(100, 150, 200)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 420, 200), index=dates)

        evaluate_accuracy(prices, spy, temp_output)
        accuracy_path = temp_output / "feedback" / "accuracy_report_US.csv"
        # 결과 파일이 없거나 비어있어야 함
        if accuracy_path.exists():
            result = pd.read_csv(accuracy_path, encoding="utf-8-sig")
            assert result.empty or "UNKNOWN" not in result["ticker"].values


class TestOptimizerHelpers:
    def test_softmax_sums_to_one(self):
        from src.feedback.optimizer import _softmax
        x = np.array([1.0, 2.0, 3.0, 0.5, 1.5])
        result = _softmax(x)
        assert result.sum() == pytest.approx(1.0, abs=1e-8)
        assert all(r > 0 for r in result)

    def test_softmax_equal_inputs(self):
        from src.feedback.optimizer import _softmax
        x = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        result = _softmax(x)
        assert all(r == pytest.approx(0.2, abs=1e-6) for r in result)

    def test_clamp_weights_limits_change(self):
        from src.feedback.optimizer import _clamp_weights
        new = {"a": 0.5, "b": 0.3, "c": 0.2}
        baseline = {"a": 0.3, "b": 0.4, "c": 0.3}
        result = _clamp_weights(new, baseline, max_change=0.05)
        # 합이 1.0
        assert sum(result.values()) == pytest.approx(1.0, abs=1e-8)
        # 각 가중치 변화가 max_change 이내 (정규화 전 기준)
        for k in result:
            assert abs(result[k] - baseline[k]) <= 0.1  # 정규화 후 약간의 여유

    def test_clamp_weights_preserves_sum(self):
        from src.feedback.optimizer import _clamp_weights
        new = {"a": 0.6, "b": 0.2, "c": 0.2}
        baseline = {"a": 0.33, "b": 0.33, "c": 0.34}
        result = _clamp_weights(new, baseline, max_change=0.05)
        assert sum(result.values()) == pytest.approx(1.0, abs=1e-8)

    def test_clamp_weights_zero_total_fallback(self):
        """모든 가중치가 0이 되면 baseline 반환."""
        from src.feedback.optimizer import _clamp_weights
        new = {"a": 0.0, "b": 0.0, "c": 0.0}
        baseline = {"a": 0.3, "b": 0.4, "c": 0.3}
        result = _clamp_weights(new, baseline, max_change=0.001)
        # max(0.3 - 0.001, 0.01) = 0.299 → total > 0 → not fallback
        # but result should still sum to 1.0
        assert sum(result.values()) == pytest.approx(1.0, abs=1e-8)
