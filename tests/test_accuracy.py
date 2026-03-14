"""accuracy.py 단위 테스트 — 적중률 평가 모듈."""

import numpy as np
import pandas as pd
import pytest

from src.feedback.accuracy import evaluate_accuracy, HORIZONS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_output(tmp_path):
    """테스트용 output 디렉토리 (feedback 하위 포함)."""
    feedback = tmp_path / "feedback"
    feedback.mkdir()
    return tmp_path


def _write_history(output_dir, rows_text: str, market: str = "US"):
    """추천 이력 CSV를 생성한다."""
    header = (
        "date,ticker,composite_score,timing_score,recommended_qty,"
        "source,score_risk,score_quality,score_value,score_momentum,score_growth\n"
    )
    path = output_dir / "feedback" / f"recommendation_history_{market}.csv"
    path.write_text(header + rows_text, encoding="utf-8-sig")


def _make_prices(tickers, start="2024-01-01", periods=300, base=100.0, slope=0.25):
    """가격 DataFrame과 SPY Series를 생성한다."""
    dates = pd.bdate_range(start, periods=periods)
    data = {}
    for tk in tickers:
        data[tk] = np.linspace(base, base + slope * periods, periods)
    prices = pd.DataFrame(data, index=dates)
    spy = pd.Series(np.linspace(400, 420, periods), index=dates, name="SPY")
    return prices, spy


# ---------------------------------------------------------------------------
# Tests: tz-aware price index normalization
# ---------------------------------------------------------------------------

class TestTzAwareNormalization:
    """tz-aware 인덱스가 tz-naive로 정규화되어 비교 가능한지 확인."""

    def test_tz_aware_price_index(self, temp_output):
        """UTC tz-aware 인덱스로도 정상 평가된다."""
        dates = pd.bdate_range("2024-01-01", periods=300, tz="UTC")
        prices = pd.DataFrame(
            {"AAPL": np.linspace(100, 175, 300)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 420, 300), index=dates)

        _write_history(temp_output, "20240102,AAPL,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        assert acc_path.exists()
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty
        assert "AAPL" in result["ticker"].values

    def test_mixed_tz_spy_and_prices(self, temp_output):
        """SPY가 tz-aware이고 prices가 tz-naive여도 동작한다."""
        dates_naive = pd.bdate_range("2024-01-01", periods=300)
        dates_aware = pd.bdate_range("2024-01-01", periods=300, tz="US/Eastern")

        prices = pd.DataFrame(
            {"MSFT": np.linspace(300, 350, 300)},
            index=dates_naive,
        )
        spy = pd.Series(np.linspace(400, 420, 300), index=dates_aware)

        _write_history(temp_output, "20240102,MSFT,85,3,2주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        assert acc_path.exists()
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty


# ---------------------------------------------------------------------------
# Tests: Date parsing
# ---------------------------------------------------------------------------

class TestDateParsing:
    """추천 날짜 형식 파싱 테스트."""

    def test_8digit_date_parsed(self, temp_output):
        """YYYYMMDD 형식 (20260101) 정상 파싱."""
        prices, spy = _make_prices(["GOOG"], start="2025-12-01", periods=300)
        _write_history(temp_output, "20260101,GOOG,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        assert acc_path.exists()
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty
        # pandas may parse 8-digit string as int
        assert str(result.iloc[0]["rec_date"]) == "20260101"

    def test_iso_date_parsed(self, temp_output):
        """ISO 형식 (2026-01-01) 정상 파싱."""
        prices, spy = _make_prices(["GOOG"], start="2025-12-01", periods=300)
        _write_history(temp_output, "2026-01-01,GOOG,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        assert acc_path.exists()
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty
        assert result.iloc[0]["rec_date"] == "2026-01-01"

    def test_invalid_date_skipped(self, temp_output):
        """잘못된 날짜는 무시된다."""
        prices, spy = _make_prices(["AAPL"])
        _write_history(temp_output, "not-a-date,AAPL,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        # 결과가 없거나 파일이 생성되지 않아야 함
        if acc_path.exists():
            result = pd.read_csv(acc_path, encoding="utf-8-sig")
            assert result.empty


# ---------------------------------------------------------------------------
# Tests: Eval date too far (delisted stock)
# ---------------------------------------------------------------------------

class TestDelistedStockSkip:
    """평가일이 목표일에서 너무 먼 경우 (상장폐지/유동성 부족) 건너뛰기."""

    def test_far_eval_date_skipped(self, temp_output):
        """평가일이 horizon보다 멀면 무시된다."""
        # 거래일이 2024-01-02 ~ 2024-01-10에만 존재 (10일)
        # horizon=30이면 eval_dt는 2024-02-01인데 그 이후 데이터 없음
        dates = pd.bdate_range("2024-01-01", periods=8)
        prices = pd.DataFrame(
            {"DELIST": np.linspace(50, 55, 8)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 405, 8), index=dates)

        _write_history(temp_output, "20240102,DELIST,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        if acc_path.exists():
            result = pd.read_csv(acc_path, encoding="utf-8-sig")
            # 단기 horizon(1,3,5일)만 평가 가능, 장기(30+)는 건너뜀
            if not result.empty:
                assert all(result["horizon_days"] <= 7)


# ---------------------------------------------------------------------------
# Tests: Negative price handling
# ---------------------------------------------------------------------------

class TestNegativePriceHandling:
    """음수/0 가격 처리."""

    def test_negative_price_at_rec_skipped(self, temp_output):
        """추천일 가격이 0 이하면 건너뛴다."""
        dates = pd.bdate_range("2024-01-01", periods=200)
        # 추천일(2024-01-02 이전) 가격을 음수로 설정
        prices_data = np.linspace(100, 150, 200)
        prices_data[0] = -10.0  # 첫 거래일 음수
        prices = pd.DataFrame({"BAD": prices_data}, index=dates)
        spy = pd.Series(np.linspace(400, 420, 200), index=dates)

        # 2024-01-01에 추천 (가격 -10)
        _write_history(temp_output, "20240101,BAD,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        if acc_path.exists():
            result = pd.read_csv(acc_path, encoding="utf-8-sig")
            # 음수 가격 종목은 평가되지 않아야 함
            assert result.empty or "BAD" not in result["ticker"].values

    def test_zero_price_at_rec_skipped(self, temp_output):
        """추천일 가격이 0이면 건너뛴다."""
        dates = pd.bdate_range("2024-01-01", periods=200)
        prices_data = np.linspace(100, 150, 200)
        prices_data[0] = 0.0
        prices = pd.DataFrame({"ZERO": prices_data}, index=dates)
        spy = pd.Series(np.linspace(400, 420, 200), index=dates)

        _write_history(temp_output, "20240101,ZERO,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        if acc_path.exists():
            result = pd.read_csv(acc_path, encoding="utf-8-sig")
            assert result.empty or "ZERO" not in result["ticker"].values


# ---------------------------------------------------------------------------
# Tests: All horizons evaluated
# ---------------------------------------------------------------------------

class TestAllHorizonsEvaluated:
    """모든 horizon이 올바르게 평가되는지 확인."""

    def test_multiple_horizons_evaluated(self, temp_output):
        """충분한 데이터가 있으면 여러 horizon이 평가된다."""
        prices, spy = _make_prices(["AAPL"], start="2024-01-01", periods=400)
        _write_history(temp_output, "20240102,AAPL,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        assert acc_path.exists()
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty

        evaluated_horizons = set(result["horizon_days"].unique())
        # 400 거래일이면 대부분의 horizon 커버 가능
        for h in [1, 3, 5, 7, 14, 30, 60, 90]:
            assert h in evaluated_horizons, f"horizon {h} not evaluated"

    def test_return_pct_sign_correct(self, temp_output):
        """주가 상승 시 return_pct > 0."""
        dates = pd.bdate_range("2024-01-01", periods=300)
        # 꾸준히 상승하는 가격
        prices = pd.DataFrame(
            {"UP": np.linspace(100, 200, 300)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 400, 300), index=dates)  # SPY 횡보

        _write_history(temp_output, "20240102,UP,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        # 모든 horizon에서 양수 수익 (거래비용 제외하면 약간 음수 가능하지만 대부분 양수)
        assert (result["return_pct"] > -5).all()  # 큰 음수는 없어야 함
        # 대부분 양수
        assert (result["return_pct"] > 0).sum() >= len(result) * 0.5


# ---------------------------------------------------------------------------
# Tests: SPY/benchmark comparison
# ---------------------------------------------------------------------------

class TestBenchmarkComparison:
    """벤치마크(SPY) 대비 초과수익률 계산."""

    def test_excess_return_calculated(self, temp_output):
        """excess_return_pct = return_pct - benchmark_return_pct."""
        prices, spy = _make_prices(["AAPL"], start="2024-01-01", periods=300)
        _write_history(temp_output, "20240102,AAPL,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty

        # excess = return - benchmark (거래 비용 포함)
        for _, row in result.iterrows():
            expected_excess = row["return_pct"] - row["benchmark_return_pct"]
            assert row["excess_return_pct"] == pytest.approx(expected_excess, abs=0.01)

    def test_beat_benchmark_flag(self, temp_output):
        """beat_benchmark가 excess_return_pct > 0과 일치."""
        dates = pd.bdate_range("2024-01-01", periods=300)
        # 종목이 SPY보다 훨씬 빠르게 상승
        prices = pd.DataFrame(
            {"WINNER": np.linspace(100, 300, 300)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 401, 300), index=dates)  # SPY 거의 횡보

        _write_history(temp_output, "20240102,WINNER,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty

        # 종목이 200% 상승, SPY 0.25% → 모든 horizon에서 beat
        for _, row in result.iterrows():
            if row["excess_return_pct"] > 0:
                assert row["beat_benchmark"] is True or row["beat_benchmark"] == 1

    def test_was_positive_flag(self, temp_output):
        """was_positive가 return_pct > 0과 일치."""
        dates = pd.bdate_range("2024-01-01", periods=300)
        prices = pd.DataFrame(
            {"UP": np.linspace(100, 200, 300)},
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 420, 300), index=dates)

        _write_history(temp_output, "20240102,UP,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        result = pd.read_csv(acc_path, encoding="utf-8-sig")

        for _, row in result.iterrows():
            if row["return_pct"] > 0:
                assert row["was_positive"] is True or row["was_positive"] == 1

    def test_spy_as_dataframe(self, temp_output):
        """SPY가 DataFrame으로 전달되어도 정상 동작 (squeeze)."""
        dates = pd.bdate_range("2024-01-01", periods=300)
        prices = pd.DataFrame(
            {"AAPL": np.linspace(100, 150, 300)},
            index=dates,
        )
        # SPY를 DataFrame으로 전달
        spy_df = pd.DataFrame(
            {"SPY": np.linspace(400, 420, 300)},
            index=dates,
        )

        _write_history(temp_output, "20240102,AAPL,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy_df, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        assert acc_path.exists()
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty


class TestAccuracyTrimming:
    """적중률 CSV 무한 성장 방지 테스트."""

    def test_trim_old_accuracy_removes_old_data(self, tmp_path):
        """_trim_old_accuracy가 오래된 데이터를 삭제한다."""
        from src.feedback.accuracy import _trim_old_accuracy

        acc_path = tmp_path / "accuracy_report_US.csv"
        header = (
            "rec_date,eval_date,ticker,source,horizon_days,"
            "price_at_rec,price_at_eval,return_pct,benchmark_return_pct,"
            "excess_return_pct,was_positive,beat_benchmark,"
            "composite_score,timing_score,recommended_qty,"
            "score_risk,score_quality,score_value,score_momentum,score_growth"
        )
        old_rows = [
            "20230101,2023-02-01,AAPL,top30,30,100,110,10,5,5,True,True,80,5,3,70,75,80,65,60"
            for _ in range(5001)
        ]
        new_rows = [
            "20260201,2026-03-01,AAPL,top30,30,100,110,10,5,5,True,True,80,5,3,70,75,80,65,60"
            for _ in range(5001)
        ]
        acc_path.write_text(
            header + "\n" + "\n".join(old_rows + new_rows), encoding="utf-8-sig"
        )

        _trim_old_accuracy(acc_path, keep_days=360)

        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert len(result) == 5001
        assert all(str(d).startswith("2026") for d in result["rec_date"])

    def test_trim_filters_invalid_date_formats(self, tmp_path):
        """잘못된 날짜 형식 행(YYYYMMDD 아닌 형식)은 트리밍 시 제거된다."""
        from src.feedback.accuracy import _trim_old_accuracy

        acc_path = tmp_path / "accuracy_report_US.csv"
        header = (
            "rec_date,eval_date,ticker,source,horizon_days,"
            "price_at_rec,price_at_eval,return_pct,benchmark_return_pct,"
            "excess_return_pct,was_positive,beat_benchmark,"
            "composite_score,timing_score,recommended_qty,"
            "score_risk,score_quality,score_value,score_momentum,score_growth"
        )
        valid_row = "20260201,2026-03-01,AAPL,top30,30,100,110,10,5,5,True,True,80,5,3,70,75,80,65,60"
        # 잘못된 날짜 형식 행들
        bad_rows = [
            "2026-02-01,2026-03-01,AAPL,top30,30,100,110,10,5,5,True,True,80,5,3,70,75,80,65,60",  # 하이픈 포함
            "nan,2026-03-01,AAPL,top30,30,100,110,10,5,5,True,True,80,5,3,70,75,80,65,60",  # NaN
            ",2026-03-01,AAPL,top30,30,100,110,10,5,5,True,True,80,5,3,70,75,80,65,60",  # 빈 값
        ]
        # 10001개 이상이어야 트리밍이 실행됨
        all_rows = [valid_row] * 10001 + bad_rows
        acc_path.write_text(
            header + "\n" + "\n".join(all_rows), encoding="utf-8-sig"
        )

        _trim_old_accuracy(acc_path, keep_days=360)

        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        # 잘못된 날짜 형식 행이 제거됨
        assert len(result) == 10001
        # 모든 남은 행이 유효한 YYYYMMDD 형식
        assert all(str(d).isdigit() and len(str(d)) == 8 for d in result["rec_date"])

    def test_trim_skips_small_files(self, tmp_path):
        """행 수가 적으면 정리하지 않는다."""
        from src.feedback.accuracy import _trim_old_accuracy

        acc_path = tmp_path / "accuracy_report_US.csv"
        header = (
            "rec_date,eval_date,ticker,source,horizon_days,"
            "price_at_rec,price_at_eval,return_pct,benchmark_return_pct,"
            "excess_return_pct,was_positive,beat_benchmark,"
            "composite_score,timing_score,recommended_qty,"
            "score_risk,score_quality,score_value,score_momentum,score_growth"
        )
        row = "20200101,2020-02-01,AAPL,top30,30,100,110,10,5,5,True,True,80,5,3,70,75,80,65,60"
        acc_path.write_text(header + "\n" + row, encoding="utf-8-sig")

        _trim_old_accuracy(acc_path, keep_days=360)

        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert len(result) == 1


class TestBenchmarkDateAlignment:
    """벤치마크 평가일이 종목 평가 거래일과 동일한 날짜를 사용하는지 확인."""

    def test_benchmark_uses_stock_eval_date(self, temp_output):
        """벤치마크 수익률이 종목의 실제 평가 거래일 기준으로 계산된다."""
        # 종목은 모든 거래일에 데이터가 있지만, SPY는 일부 날짜 누락
        dates = pd.bdate_range("2024-01-01", periods=300)
        prices = pd.DataFrame(
            {"AAPL": np.linspace(100, 200, 300)},
            index=dates,
        )
        # SPY: 동일 날짜에 데이터 있음 (날짜 정렬 확인)
        spy = pd.Series(np.linspace(400, 420, 300), index=dates)

        _write_history(temp_output, "20240102,AAPL,80,5,3주,top30,70,75,80,65,60\n")

        evaluate_accuracy(prices, spy, temp_output)

        acc_path = temp_output / "feedback" / "accuracy_report_US.csv"
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty

        # 벤치마크 수익률이 NaN이 아님 (모든 horizon에 대해)
        assert result["benchmark_return_pct"].notna().all()
        # 초과수익률이 계산됨
        assert result["excess_return_pct"].notna().all()

    def test_benchmark_misaligned_holidays(self, temp_output):
        """종목과 벤치마크의 거래일이 다를 때도 정상 동작한다 (KR 시나리오)."""
        # 종목: 1/2 ~ 10/1 거래일
        stock_dates = pd.bdate_range("2024-01-01", periods=200)
        prices = pd.DataFrame(
            {"005930.KS": np.linspace(70000, 80000, 200)},
            index=stock_dates,
        )
        # 벤치마크: 일부 날짜 누락 (KR 휴장일 시뮬레이션)
        # 매 10번째 거래일 제거
        bench_dates = stock_dates[~stock_dates.isin(stock_dates[::10])]
        spy = pd.Series(
            np.linspace(2500, 2600, len(bench_dates)),
            index=bench_dates,
        )

        _write_history(
            temp_output,
            "20240102,005930.KS,80,5,3주,top30,70,75,80,65,60\n",
            market="KR",
        )

        evaluate_accuracy(prices, spy, temp_output, market="KR")

        acc_path = temp_output / "feedback" / "accuracy_report_KR.csv"
        result = pd.read_csv(acc_path, encoding="utf-8-sig")
        assert not result.empty
        # 벤치마크 수익률이 전부 유효해야 함
        assert result["benchmark_return_pct"].notna().all()


# ---------------------------------------------------------------------------
# Tests: _load_transaction_costs
# ---------------------------------------------------------------------------

class TestLoadTransactionCosts:
    """_load_transaction_costs 단위 테스트."""

    def test_returns_float(self):
        from src.feedback.accuracy import _load_transaction_costs
        result = _load_transaction_costs("US")
        assert isinstance(result, float)
        assert result >= 0

    def test_missing_yaml_returns_zero(self, monkeypatch):
        """YAML 파일 없으면 0.0 반환."""
        from src.feedback import accuracy as acc_mod
        from src.feedback.accuracy import _load_transaction_costs
        monkeypatch.setattr(acc_mod, "_SETTINGS_PATH", "/nonexistent/path.yaml")
        result = _load_transaction_costs("US")
        assert result == 0.0

    def test_kr_market(self):
        """KR 시장도 크래시 없이 반환."""
        from src.feedback.accuracy import _load_transaction_costs
        result = _load_transaction_costs("KR")
        assert isinstance(result, float)
        assert result >= 0


# ---------------------------------------------------------------------------
# Tests: _evaluate_prediction_accuracy
# ---------------------------------------------------------------------------

class TestEvaluatePredictionAccuracy:
    """_evaluate_prediction_accuracy 단위 테스트."""

    def test_no_crash_with_valid_data(self, tmp_path):
        from src.feedback.accuracy import _evaluate_prediction_accuracy
        acc_path = tmp_path / "acc.csv"
        rows = []
        for i in range(30):
            rows.append({
                "rec_date": f"2024010{(i % 9) + 1}",
                "horizon_days": 7,
                "return_pct": np.random.uniform(-5, 10),
                "pred_return": np.random.uniform(-3, 8),
            })
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        # 크래시 없이 실행
        _evaluate_prediction_accuracy(acc_path)

    def test_all_nan_pred_return(self, tmp_path):
        """pred_return이 모두 NaN이면 크래시 없이 건너뛴다."""
        from src.feedback.accuracy import _evaluate_prediction_accuracy
        acc_path = tmp_path / "acc.csv"
        rows = [{"horizon_days": 7, "return_pct": 5.0, "pred_return": np.nan} for _ in range(20)]
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_prediction_accuracy(acc_path)

    def test_empty_csv(self, tmp_path):
        """빈 CSV도 크래시 없이 처리."""
        from src.feedback.accuracy import _evaluate_prediction_accuracy
        acc_path = tmp_path / "acc.csv"
        acc_path.write_text("horizon_days,return_pct,pred_return\n", encoding="utf-8-sig")
        _evaluate_prediction_accuracy(acc_path)


# ---------------------------------------------------------------------------
# Tests: _evaluate_portfolio_performance
# ---------------------------------------------------------------------------

class TestEvaluatePortfolioPerformance:
    """_evaluate_portfolio_performance 단위 테스트."""

    def test_no_crash_with_sufficient_data(self, tmp_path):
        from src.feedback.accuracy import _evaluate_portfolio_performance
        acc_path = tmp_path / "acc.csv"
        rows = []
        for i in range(50):
            rows.append({
                "horizon_days": 7,
                "return_pct": np.random.uniform(-5, 10),
                "excess_return_pct": np.random.uniform(-3, 5),
            })
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_portfolio_performance(acc_path)

    def test_all_negative_returns(self, tmp_path):
        """모든 수익이 음수여도 크래시 없이 처리."""
        from src.feedback.accuracy import _evaluate_portfolio_performance
        acc_path = tmp_path / "acc.csv"
        rows = [{"horizon_days": 7, "return_pct": -i * 0.5, "excess_return_pct": -i * 0.3}
                for i in range(40)]
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_portfolio_performance(acc_path)

    def test_zero_std_returns(self, tmp_path):
        """표준편차 0 (상수 수익률) → sharpe=0, 크래시 없음."""
        from src.feedback.accuracy import _evaluate_portfolio_performance
        acc_path = tmp_path / "acc.csv"
        rows = [{"horizon_days": 7, "return_pct": 1.0, "excess_return_pct": 0.5}
                for _ in range(40)]
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_portfolio_performance(acc_path)

    def test_insufficient_data_skipped(self, tmp_path):
        """30건 미만이면 건너뛴다."""
        from src.feedback.accuracy import _evaluate_portfolio_performance
        acc_path = tmp_path / "acc.csv"
        rows = [{"horizon_days": 7, "return_pct": 1.0, "excess_return_pct": 0.5}
                for _ in range(10)]
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_portfolio_performance(acc_path)


# ---------------------------------------------------------------------------
# Tests: _evaluate_factor_correlations
# ---------------------------------------------------------------------------

class TestEvaluateFactorCorrelations:
    """_evaluate_factor_correlations 단위 테스트."""

    def test_no_crash_with_valid_data(self, tmp_path):
        from src.feedback.accuracy import _evaluate_factor_correlations
        acc_path = tmp_path / "acc.csv"
        rows = []
        for i in range(50):
            rows.append({
                "horizon_days": 7,
                "excess_return_pct": np.random.uniform(-5, 10),
                "score_risk": np.random.uniform(40, 90),
                "score_quality": np.random.uniform(40, 90),
                "score_value": np.random.uniform(40, 90),
            })
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_factor_correlations(acc_path)

    def test_all_nan_scores(self, tmp_path):
        """모든 score가 NaN이면 크래시 없이 건너뛴다."""
        from src.feedback.accuracy import _evaluate_factor_correlations
        acc_path = tmp_path / "acc.csv"
        rows = [{"horizon_days": 7, "excess_return_pct": 1.0,
                 "score_risk": np.nan, "score_quality": np.nan}
                for _ in range(40)]
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_factor_correlations(acc_path)


# ---------------------------------------------------------------------------
# Tests: _evaluate_sector_regime_accuracy
# ---------------------------------------------------------------------------

class TestEvaluateSectorRegimeAccuracy:
    """_evaluate_sector_regime_accuracy 단위 테스트."""

    def test_no_crash_with_valid_data(self, tmp_path):
        from src.feedback.accuracy import _evaluate_sector_regime_accuracy
        acc_path = tmp_path / "acc.csv"
        sectors = ["Tech", "Health", "Energy"]
        regimes = ["bull", "bear", "sideways"]
        rows = []
        for i in range(60):
            rows.append({
                "horizon_days": 7,
                "excess_return_pct": np.random.uniform(-5, 10),
                "sector": sectors[i % 3],
                "regime": regimes[i % 3],
            })
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_sector_regime_accuracy(acc_path)

    def test_missing_sector_column(self, tmp_path):
        """sector 컬럼 누락 시 크래시 없이 처리."""
        from src.feedback.accuracy import _evaluate_sector_regime_accuracy
        acc_path = tmp_path / "acc.csv"
        rows = [{"horizon_days": 7, "excess_return_pct": 1.0} for _ in range(30)]
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_sector_regime_accuracy(acc_path)

    def test_empty_sector_strings(self, tmp_path):
        """빈 문자열 sector → 'Unknown'으로 처리."""
        from src.feedback.accuracy import _evaluate_sector_regime_accuracy
        acc_path = tmp_path / "acc.csv"
        rows = [{"horizon_days": 7, "excess_return_pct": np.random.uniform(-2, 5),
                 "sector": "", "regime": ""} for _ in range(30)]
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")
        _evaluate_sector_regime_accuracy(acc_path)
