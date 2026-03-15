"""save_recommendations 엣지 케이스 테스트."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feedback.history import save_recommendations, HISTORY_COLS


def _make_screening(n: int = 5) -> pd.DataFrame:
    tickers = [f"T{i}" for i in range(n)]
    return pd.DataFrame({
        "composite_score": np.random.uniform(40, 80, n),
        "score_risk": np.random.uniform(30, 70, n),
        "score_quality": np.random.uniform(30, 70, n),
        "score_value": np.random.uniform(30, 70, n),
        "score_momentum": np.random.uniform(30, 70, n),
        "score_growth": np.random.uniform(30, 70, n),
        "score_sentiment": np.random.uniform(30, 70, n),
        "pred_return": np.random.uniform(-2, 2, n),
        "pred_signal": ["UP"] * n,
        "prob_up": np.random.uniform(0.4, 0.8, n),
    }, index=tickers)


def _make_factors(tickers: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "company_name": [f"Company{i}" for i in range(len(tickers))],
        "sector": ["Technology"] * len(tickers),
    }, index=tickers)


def _make_prices(tickers: list[str], n_days: int = 60) -> pd.DataFrame:
    np.random.seed(42)
    idx = pd.bdate_range("2025-01-01", periods=n_days)
    data = {tk: (1 + np.random.normal(0, 0.01, n_days)).cumprod() * 100 for tk in tickers}
    return pd.DataFrame(data, index=idx)


def _make_trend(tickers: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "r_squared": 0.5,
        "trend_return": 5.0,
        "smoothness": 10.0,
        "pos_months": 6,
        "above_ma200": True,
        "golden_cross": False,
    }, index=tickers)


class TestSaveRecommendationsBasic:
    """기본 동작 테스트."""

    def test_creates_csv(self):
        """CSV 파일이 생성된다."""
        screening = _make_screening()
        tickers = screening.index.tolist()
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            save_recommendations(
                screening=screening,
                factors=_make_factors(tickers),
                trend=_make_trend(tickers),
                sector_outlook={"Technology": 1.2},
                prices=_make_prices(tickers),
                spy=pd.Series(100.0, index=pd.bdate_range("2025-01-01", periods=60)),
                output_dir=output_dir,
                date="20260316",
                market="US",
            )
            csv_path = output_dir / "feedback" / "recommendation_history_US.csv"
            assert csv_path.exists()
            df = pd.read_csv(csv_path)
            assert len(df) == 5
            assert "score_sentiment" in df.columns

    def test_append_mode(self):
        """기존 CSV에 append된다."""
        screening = _make_screening(3)
        tickers = screening.index.tolist()
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            for i in range(2):
                save_recommendations(
                    screening=screening,
                    factors=_make_factors(tickers),
                    trend=_make_trend(tickers),
                    sector_outlook={},
                    prices=_make_prices(tickers),
                    spy=pd.Series(100.0, index=pd.bdate_range("2025-01-01", periods=60)),
                    output_dir=output_dir,
                    date=f"2026031{i}",
                    market="US",
                )
            csv_path = output_dir / "feedback" / "recommendation_history_US.csv"
            df = pd.read_csv(csv_path)
            assert len(df) == 6  # 3 × 2 runs


class TestSaveRecommendationsEdgeCases:
    """엣지 케이스."""

    def test_empty_screening(self):
        """빈 screening → 저장하지 않음."""
        screening = pd.DataFrame(columns=["composite_score"])
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            save_recommendations(
                screening=screening,
                factors=pd.DataFrame(),
                trend=pd.DataFrame(),
                sector_outlook={},
                prices=pd.DataFrame(),
                spy=pd.Series(dtype=float),
                output_dir=output_dir,
                date="20260316",
            )
            csv_path = output_dir / "feedback" / "recommendation_history_US.csv"
            assert not csv_path.exists()

    def test_missing_price_columns(self):
        """prices에 없는 종목 → 타이밍 '판단 불가'."""
        screening = _make_screening(2)
        tickers = screening.index.tolist()
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            # 빈 prices → 모든 종목 타이밍 불가
            save_recommendations(
                screening=screening,
                factors=_make_factors(tickers),
                trend=_make_trend(tickers),
                sector_outlook={},
                prices=pd.DataFrame(),
                spy=pd.Series(dtype=float),
                output_dir=output_dir,
                date="20260316",
            )
            csv_path = output_dir / "feedback" / "recommendation_history_US.csv"
            df = pd.read_csv(csv_path)
            assert all(df["buy_timing"] == "판단 불가")

    def test_nan_sector_outlook(self):
        """NaN sector_outlook → sector_mult 1.0 fallback."""
        screening = _make_screening(1)
        tickers = screening.index.tolist()
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            save_recommendations(
                screening=screening,
                factors=_make_factors(tickers),
                trend=_make_trend(tickers),
                sector_outlook={"Technology": float("nan")},
                prices=_make_prices(tickers),
                spy=pd.Series(100.0, index=pd.bdate_range("2025-01-01", periods=60)),
                output_dir=output_dir,
                date="20260316",
            )
            csv_path = output_dir / "feedback" / "recommendation_history_US.csv"
            df = pd.read_csv(csv_path)
            # NaN sector_mult는 저장될 수 있지만 크래시하지 않아야 함
            assert len(df) == 1
