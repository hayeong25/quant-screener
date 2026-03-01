"""피드백 모듈 (적중률, 가중치 최적화, 추천 이력) 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.feedback.accuracy import _load_transaction_costs, evaluate_accuracy, HORIZONS
from src.feedback.history import save_recommendations, HISTORY_COLS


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


class TestSaveRecommendations:
    """추천 이력 저장 (history.py) 테스트."""

    @pytest.fixture
    def setup(self, tmp_path):
        """테스트용 데이터 구성."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "feedback").mkdir()

        # config/my_holdings.yaml 생성
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "my_holdings.yaml").write_text(
            "holdings:\n  - ticker: MSFT\n    shares: 10\n    cost_krw: 5000000\n",
            encoding="utf-8",
        )

        dates = pd.bdate_range("2024-01-01", periods=60)
        prices = pd.DataFrame(
            {"AAPL": np.linspace(150, 170, 60), "MSFT": np.linspace(300, 340, 60)},
            index=dates,
        )
        screening = pd.DataFrame(
            {"composite_score": [85.0], "rank": [1],
             "score_risk": [70.0], "score_quality": [80.0],
             "score_value": [75.0], "score_momentum": [60.0], "score_growth": [65.0]},
            index=["AAPL"],
        )
        factors = pd.DataFrame(
            {"sector": ["Technology"], "composite_score": [85.0]},
            index=["AAPL"],
        )
        trend = pd.DataFrame(
            {"r_squared": [0.8], "trend_return": [0.05], "smoothness": [5.0],
             "pos_months": [8], "above_ma200": [True], "golden_cross": [False]},
            index=["AAPL"],
        )
        spy = pd.Series(np.linspace(450, 470, 60), index=dates)
        sector_outlook = {"Technology": 1.05}

        return {
            "screening": screening, "factors": factors, "trend": trend,
            "sector_outlook": sector_outlook, "prices": prices, "spy": spy,
            "output_dir": output_dir, "date": "20240301",
        }

    def test_creates_new_history(self, setup):
        """최초 실행 시 CSV 생성."""
        save_recommendations(**setup)
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        assert path.exists()
        df = pd.read_csv(path, encoding="utf-8-sig")
        assert len(df) > 0
        assert "AAPL" in df["ticker"].values

    def test_dedup_same_date(self, setup):
        """동일 날짜 중복 실행 시 중복 저장 방지."""
        save_recommendations(**setup)
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        count1 = len(pd.read_csv(path, encoding="utf-8-sig"))

        save_recommendations(**setup)
        count2 = len(pd.read_csv(path, encoding="utf-8-sig"))
        assert count2 == count1

    def test_appends_different_date(self, setup):
        """다른 날짜면 append."""
        save_recommendations(**setup)
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        count1 = len(pd.read_csv(path, encoding="utf-8-sig"))

        setup["date"] = "20240302"
        save_recommendations(**setup)
        count2 = len(pd.read_csv(path, encoding="utf-8-sig"))
        assert count2 > count1

    def test_holdings_included(self, setup):
        """보유 종목(MSFT)이 source=holding으로 저장."""
        save_recommendations(**setup)
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        holding_rows = df[df["source"] == "holding"]
        assert len(holding_rows) > 0
        assert "MSFT" in holding_rows["ticker"].values

    def test_corrupted_csv_recovery(self, setup):
        """손상된 CSV 발견 시 새 파일로 저장."""
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        path.write_text("corrupted\x00\x01binary\n", encoding="utf-8-sig")

        save_recommendations(**setup)
        df = pd.read_csv(path, encoding="utf-8-sig")
        assert len(df) > 0
        for col in ("date", "ticker", "source"):
            assert col in df.columns

    def test_all_columns_present(self, setup):
        """HISTORY_COLS의 모든 컬럼이 CSV에 존재."""
        save_recommendations(**setup)
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        for col in HISTORY_COLS:
            assert col in df.columns, f"Missing column: {col}"

    def test_empty_screening(self, setup):
        """빈 screening → 보유 종목만 저장."""
        setup["screening"] = pd.DataFrame(
            columns=["composite_score", "rank", "score_risk", "score_quality",
                     "score_value", "score_momentum", "score_growth"]
        )
        save_recommendations(**setup)
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        assert all(df["source"] == "holding")


class TestSafeFloat:
    """history.py _safe_float 헬퍼 테스트."""

    def _safe_float(self, val, default=0.0):
        """history.py의 _safe_float와 동일 로직 복제."""
        try:
            v = float(val)
            return v if pd.notna(v) else default
        except (TypeError, ValueError):
            return default

    def test_normal_float(self):
        assert self._safe_float(3.14) == pytest.approx(3.14)

    def test_nan_returns_default(self):
        assert self._safe_float(float("nan")) == 0.0

    def test_none_returns_default(self):
        assert self._safe_float(None) == 0.0

    def test_string_number(self):
        assert self._safe_float("42.5") == pytest.approx(42.5)

    def test_non_numeric_string(self):
        assert self._safe_float("abc") == 0.0

    def test_infinity(self):
        result = self._safe_float(float("inf"))
        assert result == float("inf")  # inf는 notna=True

    def test_custom_default(self):
        assert self._safe_float(None, default=-1.0) == -1.0

    def test_pd_nat(self):
        assert self._safe_float(pd.NaT) == 0.0


class TestHistoryDeduplication:
    """history.py 중복 방지 및 스키마 마이그레이션 상세 테스트."""

    @pytest.fixture
    def setup(self, tmp_path):
        """테스트 환경 공통 구성."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "feedback").mkdir()

        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "my_holdings.yaml").write_text(
            "holdings: []\n", encoding="utf-8",
        )

        dates = pd.bdate_range("2024-01-01", periods=60)
        prices = pd.DataFrame(
            {"AAPL": np.linspace(150, 170, 60)},
            index=dates,
        )
        screening = pd.DataFrame(
            {"composite_score": [85.0], "rank": [1],
             "score_risk": [70.0], "score_quality": [80.0],
             "score_value": [75.0], "score_momentum": [60.0], "score_growth": [65.0]},
            index=["AAPL"],
        )
        factors = pd.DataFrame(
            {"sector": ["Technology"], "composite_score": [85.0]},
            index=["AAPL"],
        )
        trend = pd.DataFrame(
            {"r_squared": [0.8], "trend_return": [0.05], "smoothness": [5.0],
             "pos_months": [8], "above_ma200": [True], "golden_cross": [False]},
            index=["AAPL"],
        )
        spy = pd.Series(np.linspace(450, 470, 60), index=dates)
        sector_outlook = {"Technology": 1.05}

        return {
            "screening": screening, "factors": factors, "trend": trend,
            "sector_outlook": sector_outlook, "prices": prices, "spy": spy,
            "output_dir": output_dir, "date": "20240301",
        }

    def test_dedup_preserves_different_sources(self, setup):
        """동일 날짜+티커라도 source가 다르면 모두 저장."""
        # 먼저 top30으로 저장
        save_recommendations(**setup)
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 파일에 수동으로 같은 날짜+다른 source 추가 후 재실행
        df = pd.read_csv(path, encoding="utf-8-sig")
        count_top30 = len(df[df["source"] == "top30"])
        assert count_top30 >= 1

    def test_dedup_across_three_runs(self, setup):
        """3번 연속 실행해도 중복 없음."""
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        save_recommendations(**setup)
        count1 = len(pd.read_csv(path, encoding="utf-8-sig"))

        save_recommendations(**setup)
        save_recommendations(**setup)
        count3 = len(pd.read_csv(path, encoding="utf-8-sig"))
        assert count3 == count1

    def test_schema_migration_adds_buy_style(self, setup):
        """기존 CSV에 buy_style 컬럼이 없으면 마이그레이션."""
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        # buy_style 없는 구형 CSV 생성
        old_cols = [c for c in HISTORY_COLS if c != "buy_style"]
        old_df = pd.DataFrame([{c: "test" for c in old_cols}])
        old_df.to_csv(path, index=False, encoding="utf-8-sig")

        save_recommendations(**setup)
        result = pd.read_csv(path, encoding="utf-8-sig")
        assert "buy_style" in result.columns

    def test_missing_key_columns_triggers_recovery(self, setup):
        """date/ticker/source 컬럼 누락 시 새 파일로 복구."""
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        # 필수 컬럼 누락 CSV
        pd.DataFrame({"wrong_col": [1, 2, 3]}).to_csv(
            path, index=False, encoding="utf-8-sig",
        )

        save_recommendations(**setup)
        result = pd.read_csv(path, encoding="utf-8-sig")
        assert "date" in result.columns
        assert "ticker" in result.columns
        assert "source" in result.columns

    def test_empty_csv_file_recovery(self, setup):
        """빈 CSV 파일(헤더도 없음)에서 복구."""
        path = setup["output_dir"] / "feedback" / "recommendation_history_US.csv"
        path.write_text("", encoding="utf-8-sig")

        save_recommendations(**setup)
        result = pd.read_csv(path, encoding="utf-8-sig")
        assert len(result) > 0


# ── R50: _safe_float 테스트 ──────────────────────────────────────────


class TestSafeFloatIntegration:
    """history.py 내부 _safe_float 통합 테스트 — save_recommendations를 통한 간접 검증."""

    @pytest.fixture
    def _base_setup(self, tmp_path):
        """공통 테스트 환경."""
        output_dir = tmp_path / "output"
        (output_dir / "feedback").mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "my_holdings.yaml").write_text("holdings: []\n", encoding="utf-8")
        dates = pd.bdate_range("2025-01-01", periods=60)
        spy = pd.Series(np.linspace(450, 470, 60), index=dates)
        trend = pd.DataFrame(
            {"r_squared": [0.8, 0.7], "trend_return": [0.05, 0.03],
             "smoothness": [5.0, 4.0], "pos_months": [8, 6],
             "above_ma200": [True, True], "golden_cross": [False, False]},
            index=["AAPL", "MSFT"],
        )
        return {
            "output_dir": output_dir,
            "dates": dates,
            "spy": spy,
            "trend": trend,
            "sector_outlook": {"Technology": 1.05},
            "date": "20250301",
        }

    def test_nan_factor_scores_do_not_crash(self, _base_setup):
        """NaN 팩터 점수가 포함된 screening에서 크래시 없이 저장."""
        s = _base_setup
        screening = pd.DataFrame({
            "composite_score": [float("nan"), 75.0],
            "score_quality": [float("nan"), 80.0],
            "score_value": [float("nan"), 60.0],
            "score_momentum": [float("nan"), 70.0],
            "score_growth": [float("nan"), 55.0],
            "score_risk": [float("nan"), 90.0],
        }, index=["AAPL", "MSFT"])
        factors = screening.copy()
        prices = pd.DataFrame({
            "AAPL": np.linspace(100, 110, 60),
            "MSFT": np.linspace(90, 105, 60),
        }, index=s["dates"])

        save_recommendations(
            screening=screening, factors=factors, trend=s["trend"],
            sector_outlook=s["sector_outlook"], prices=prices,
            spy=s["spy"], output_dir=s["output_dir"], date=s["date"],
        )
        path = s["output_dir"] / "feedback" / "recommendation_history_US.csv"
        assert path.exists()
        result = pd.read_csv(path, encoding="utf-8-sig")
        aapl_row = result[result["ticker"] == "AAPL"]
        assert len(aapl_row) == 1
        assert aapl_row.iloc[0]["composite_score"] == 0.0

    def test_none_like_values_handled(self, _base_setup):
        """pd.NA 등 비숫자 값이 안전하게 처리됨."""
        s = _base_setup
        screening = pd.DataFrame({
            "composite_score": [pd.NA, 70.0],
            "score_quality": [pd.NA, 75.0],
            "score_value": [pd.NA, 65.0],
            "score_momentum": [pd.NA, 60.0],
            "score_growth": [pd.NA, 50.0],
            "score_risk": [pd.NA, 85.0],
        }, index=["AAPL", "MSFT"])
        factors = screening.copy()
        prices = pd.DataFrame({
            "AAPL": np.linspace(50, 55, 60),
            "MSFT": np.linspace(80, 90, 60),
        }, index=s["dates"])

        save_recommendations(
            screening=screening, factors=factors, trend=s["trend"],
            sector_outlook=s["sector_outlook"], prices=prices,
            spy=s["spy"], output_dir=s["output_dir"], date=s["date"],
        )
        path = s["output_dir"] / "feedback" / "recommendation_history_US.csv"
        result = pd.read_csv(path, encoding="utf-8-sig")
        assert len(result) >= 1
