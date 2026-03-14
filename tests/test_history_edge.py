"""추천 이력 저장 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch

from src.feedback.history import save_recommendations, _trim_old_history, HISTORY_COLS


def _make_test_data(n_tickers=3, n_holdings=1):
    """테스트용 데이터 생성."""
    tickers = [f"TK{i}" for i in range(n_tickers)]
    screening = pd.DataFrame({
        "composite_score": [70.0 + i for i in range(n_tickers)],
        "score_risk": [5.0] * n_tickers,
        "score_quality": [4.0] * n_tickers,
        "score_value": [3.0] * n_tickers,
        "score_momentum": [2.0] * n_tickers,
        "score_growth": [1.0] * n_tickers,
        "pred_return": [0.05] * n_tickers,
        "pred_signal": ["BUY"] * n_tickers,
        "prob_up": [0.7] * n_tickers,
    }, index=tickers)

    factors = pd.DataFrame({
        "sector": ["Technology"] * n_tickers,
    }, index=tickers)

    trend = pd.DataFrame({
        "r_squared": [0.8] * n_tickers,
    }, index=tickers)

    prices = pd.DataFrame(
        np.random.randn(100, n_tickers).cumsum(axis=0) + 100,
        columns=tickers,
    )

    spy = pd.Series(np.random.randn(100).cumsum() + 300)

    return screening, factors, trend, prices, spy


class TestSaveRecommendations:
    def test_basic_save(self, tmp_path):
        """기본 저장 → CSV 생성."""
        screening, factors, trend, prices, spy = _make_test_data()
        save_recommendations(
            screening, factors, trend,
            sector_outlook={"Technology": 1.1},
            prices=prices, spy=spy,
            output_dir=tmp_path, date="20250301",
        )
        history = tmp_path / "feedback" / "recommendation_history_US.csv"
        assert history.exists()
        df = pd.read_csv(history, encoding="utf-8-sig")
        assert len(df) == 3

    def test_duplicate_prevention(self, tmp_path):
        """같은 날짜 중복 저장 방지."""
        screening, factors, trend, prices, spy = _make_test_data()
        for _ in range(3):
            save_recommendations(
                screening, factors, trend,
                sector_outlook={}, prices=prices, spy=spy,
                output_dir=tmp_path, date="20250301",
            )
        history = tmp_path / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(history, encoding="utf-8-sig")
        assert len(df) == 3  # 중복 없이 3건만

    def test_empty_screening(self, tmp_path):
        """빈 screening → 저장 안 함."""
        screening = pd.DataFrame()
        factors = pd.DataFrame()
        trend = pd.DataFrame()
        prices = pd.DataFrame()
        spy = pd.Series(dtype=float)
        save_recommendations(
            screening, factors, trend,
            sector_outlook={}, prices=prices, spy=spy,
            output_dir=tmp_path, date="20250301",
        )
        history = tmp_path / "feedback" / "recommendation_history_US.csv"
        assert not history.exists()

    def test_kr_market(self, tmp_path):
        """KR 시장 저장."""
        screening, factors, trend, prices, spy = _make_test_data(n_tickers=2)
        save_recommendations(
            screening, factors, trend,
            sector_outlook={}, prices=prices, spy=spy,
            output_dir=tmp_path, date="20250301", market="KR",
        )
        history = tmp_path / "feedback" / "recommendation_history_KR.csv"
        assert history.exists()

    def test_with_volume(self, tmp_path):
        """볼륨 데이터 포함."""
        screening, factors, trend, prices, spy = _make_test_data(n_tickers=2)
        volume = pd.DataFrame(
            np.random.randint(100000, 1000000, (100, 2)),
            columns=prices.columns,
        )
        save_recommendations(
            screening, factors, trend,
            sector_outlook={}, prices=prices, spy=spy,
            output_dir=tmp_path, date="20250301", volume=volume,
        )
        history = tmp_path / "feedback" / "recommendation_history_US.csv"
        assert history.exists()

    def test_nan_values_in_screening(self, tmp_path):
        """screening에 NaN 있어도 크래시 안 남."""
        screening, factors, trend, prices, spy = _make_test_data(n_tickers=2)
        screening.loc[screening.index[0], "composite_score"] = np.nan
        save_recommendations(
            screening, factors, trend,
            sector_outlook={}, prices=prices, spy=spy,
            output_dir=tmp_path, date="20250301",
        )
        history = tmp_path / "feedback" / "recommendation_history_US.csv"
        assert history.exists()

    def test_append_different_dates(self, tmp_path):
        """다른 날짜에 append."""
        screening, factors, trend, prices, spy = _make_test_data(n_tickers=2)
        save_recommendations(
            screening, factors, trend,
            sector_outlook={}, prices=prices, spy=spy,
            output_dir=tmp_path, date="20250301",
        )
        save_recommendations(
            screening, factors, trend,
            sector_outlook={}, prices=prices, spy=spy,
            output_dir=tmp_path, date="20250302",
        )
        history = tmp_path / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(history, encoding="utf-8-sig")
        assert len(df) == 4  # 2건 × 2일

    def test_regime_saved(self, tmp_path):
        """레짐 정보 저장."""
        screening, factors, trend, prices, spy = _make_test_data(n_tickers=1)
        save_recommendations(
            screening, factors, trend,
            sector_outlook={}, prices=prices, spy=spy,
            output_dir=tmp_path, date="20250301", regime="bull",
        )
        history = tmp_path / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(history, encoding="utf-8-sig")
        assert df["regime"].iloc[0] == "bull"


class TestTrimOldHistory:
    def test_small_file_not_trimmed(self, tmp_path):
        """5000건 미만이면 정리 안 함."""
        p = tmp_path / "history.csv"
        df = pd.DataFrame({
            "date": ["20250301"] * 100,
            "ticker": ["AAPL"] * 100,
        })
        df.to_csv(p, index=False, encoding="utf-8-sig")
        _trim_old_history(p, keep_days=180)
        result = pd.read_csv(p, encoding="utf-8-sig")
        assert len(result) == 100  # 변경 없음

    def test_large_file_trimmed(self, tmp_path):
        """5000건 이상이면 오래된 데이터 삭제."""
        p = tmp_path / "history.csv"
        dates = pd.date_range("20240101", periods=6000).strftime("%Y%m%d").tolist()
        df = pd.DataFrame({
            "date": dates,
            "ticker": ["AAPL"] * 6000,
        })
        df.to_csv(p, index=False, encoding="utf-8-sig")
        _trim_old_history(p, keep_days=180)
        result = pd.read_csv(p, encoding="utf-8-sig")
        assert len(result) < 6000

    def test_invalid_dates_handled(self, tmp_path):
        """잘못된 날짜 형식도 처리."""
        p = tmp_path / "history.csv"
        df = pd.DataFrame({
            "date": ["20250301", "invalid", "20250302", ""] * 1500,
            "ticker": ["AAPL"] * 6000,
        })
        df.to_csv(p, index=False, encoding="utf-8-sig")
        # 예외 없이 실행 완료
        _trim_old_history(p, keep_days=180)

    def test_empty_file(self, tmp_path):
        """빈 파일 처리."""
        p = tmp_path / "history.csv"
        pd.DataFrame(columns=["date", "ticker"]).to_csv(p, index=False, encoding="utf-8-sig")
        _trim_old_history(p, keep_days=180)  # 예외 없이 완료

    def test_no_date_column(self, tmp_path):
        """date 컬럼 없는 파일."""
        p = tmp_path / "history.csv"
        pd.DataFrame({"ticker": ["AAPL"] * 5001}).to_csv(p, index=False, encoding="utf-8-sig")
        _trim_old_history(p, keep_days=180)  # 예외 없이 완료
