"""적중률 평가 (accuracy.py) 에지 케이스 테스트."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feedback.accuracy import evaluate_accuracy, _load_transaction_costs


class TestLoadTransactionCosts:
    """거래 비용 로드 테스트."""

    def test_default_when_file_missing(self, tmp_path, monkeypatch):
        """설정 파일 없으면 0.0 반환."""
        monkeypatch.setattr("src.feedback.accuracy._SETTINGS_PATH",
                           tmp_path / "nonexistent.yaml")
        assert _load_transaction_costs("US") == 0.0

    def test_valid_config(self, tmp_path, monkeypatch):
        """정상 설정 → 왕복 비용 계산."""
        cfg = tmp_path / "settings.yaml"
        cfg.write_text(
            "transaction_costs:\n"
            "  us:\n"
            "    commission_pct: 0.01\n"
            "    tax_pct: 0.001\n"
            "    sec_fee_pct: 0.0\n"
            "    slippage_pct: 0.05\n"
            "    fx_conversion_pct: 0.1\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("src.feedback.accuracy._SETTINGS_PATH", cfg)
        cost = _load_transaction_costs("US")
        # commission*2 + tax + slippage*2 + fx*2
        # 0.01*2 + 0.001 + 0.05*2 + 0.1*2 = 0.02 + 0.001 + 0.1 + 0.2 = 0.321
        assert abs(cost - 0.321) < 0.001

    def test_missing_market_key(self, tmp_path, monkeypatch):
        """시장 키 없으면 모든 tc=0 → 0.0."""
        cfg = tmp_path / "settings.yaml"
        cfg.write_text("transaction_costs:\n  kr:\n    commission_pct: 0.01\n",
                      encoding="utf-8")
        monkeypatch.setattr("src.feedback.accuracy._SETTINGS_PATH", cfg)
        assert _load_transaction_costs("US") == 0.0


class TestEvaluateAccuracy:
    """evaluate_accuracy 에지 케이스."""

    def test_no_history_file(self, tmp_path):
        """추천 이력 파일 없으면 조용히 반환."""
        prices = pd.DataFrame({"AAPL": [100, 101, 102]},
                             index=pd.bdate_range("2025-01-01", periods=3))
        spy = pd.Series([400, 401, 402],
                       index=pd.bdate_range("2025-01-01", periods=3))
        # 예외 없이 정상 반환
        evaluate_accuracy(prices, spy, tmp_path, "US")
        assert not (tmp_path / "feedback" / "accuracy_report_US.csv").exists()

    def test_empty_history(self, tmp_path):
        """빈 이력 CSV → 조용히 반환."""
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        hist_path = fb_dir / "recommendation_history_US.csv"
        hist_path.write_text("date,ticker,composite_score\n", encoding="utf-8")

        prices = pd.DataFrame({"AAPL": [100]},
                             index=pd.bdate_range("2025-01-01", periods=1))
        spy = pd.Series([400], index=pd.bdate_range("2025-01-01", periods=1))
        evaluate_accuracy(prices, spy, tmp_path, "US")

    def test_corrupted_history(self, tmp_path):
        """손상된 CSV → 예외 없이 반환."""
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        hist_path = fb_dir / "recommendation_history_US.csv"
        hist_path.write_text("", encoding="utf-8")

        prices = pd.DataFrame({"AAPL": [100]},
                             index=pd.bdate_range("2025-01-01", periods=1))
        spy = pd.Series([400], index=pd.bdate_range("2025-01-01", periods=1))
        evaluate_accuracy(prices, spy, tmp_path, "US")

    def test_ticker_not_in_prices(self, tmp_path):
        """이력에 있지만 가격에 없는 종목 → 건너뜀."""
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        hist_path = fb_dir / "recommendation_history_US.csv"
        hist_path.write_text(
            "date,ticker,composite_score\n"
            "20250101,MISSING,85.0\n",
            encoding="utf-8",
        )

        prices = pd.DataFrame(
            {"AAPL": np.random.RandomState(42).normal(100, 1, 100)},
            index=pd.bdate_range("2025-01-01", periods=100),
        )
        spy = pd.Series(
            np.random.RandomState(42).normal(400, 2, 100),
            index=pd.bdate_range("2025-01-01", periods=100),
        )
        evaluate_accuracy(prices, spy, tmp_path, "US")

    def test_spy_as_dataframe(self, tmp_path):
        """SPY가 DataFrame으로 전달되어도 정상."""
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        hist_path = fb_dir / "recommendation_history_US.csv"
        hist_path.write_text(
            "date,ticker,composite_score\n"
            "20250101,AAPL,85.0\n",
            encoding="utf-8",
        )

        dates = pd.bdate_range("2025-01-01", periods=100)
        prices = pd.DataFrame(
            {"AAPL": np.random.RandomState(42).normal(100, 1, 100)},
            index=dates,
        )
        spy_df = pd.DataFrame(
            {"SPY": np.random.RandomState(42).normal(400, 2, 100)},
            index=dates,
        )
        evaluate_accuracy(prices, spy_df, tmp_path, "US")

    def test_tz_aware_prices(self, tmp_path):
        """tz-aware 인덱스 가격 → 정상 처리."""
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        hist_path = fb_dir / "recommendation_history_US.csv"
        hist_path.write_text(
            "date,ticker,composite_score\n"
            "20250101,AAPL,85.0\n",
            encoding="utf-8",
        )

        dates = pd.bdate_range("2025-01-01", periods=100, tz="US/Eastern")
        prices = pd.DataFrame(
            {"AAPL": np.random.RandomState(42).normal(100, 1, 100)},
            index=dates,
        )
        spy = pd.Series(
            np.random.RandomState(42).normal(400, 2, 100),
            index=dates,
        )
        evaluate_accuracy(prices, spy, tmp_path, "US")


class TestAccuracyRangeIndexSafety:
    """RangeIndex (비DatetimeIndex) 가격 데이터 방어 테스트."""

    def test_empty_spy_series_no_crash(self, tmp_path):
        """SPY가 빈 DataFrame → RangeIndex, .tz 접근 시 crash 없음."""
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        hist_path = fb_dir / "recommendation_history_US.csv"
        hist_path.write_text(
            "date,ticker,composite_score\n"
            "20250101,AAPL,85.0\n",
            encoding="utf-8",
        )

        dates = pd.bdate_range("2025-01-01", periods=50)
        prices = pd.DataFrame(
            {"AAPL": np.random.RandomState(42).normal(100, 1, 50)},
            index=dates,
        )
        spy_empty = pd.DataFrame()
        evaluate_accuracy(prices, spy_empty, tmp_path, "US")

    def test_empty_spy_dataframe_with_columns_no_crash(self, tmp_path):
        """SPY DataFrame에 컬럼은 있으나 행이 없을 때 crash 없음."""
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        hist_path = fb_dir / "recommendation_history_US.csv"
        hist_path.write_text(
            "date,ticker,composite_score\n"
            "20250101,AAPL,85.0\n",
            encoding="utf-8",
        )

        dates = pd.bdate_range("2025-01-01", periods=50)
        prices = pd.DataFrame(
            {"AAPL": np.random.RandomState(42).normal(100, 1, 50)},
            index=dates,
        )
        # 컬럼은 있지만 행이 없는 DataFrame → RangeIndex 아닌 빈 DatetimeIndex
        spy_empty_rows = pd.DataFrame({"Close": pd.Series(dtype=float)})
        evaluate_accuracy(prices, spy_empty_rows, tmp_path, "US")
