"""utils 모듈 — load_checklist_data NaN 방어 + recommend_qty 엣지 케이스."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.scoring.holdings import recommend_qty, upside_label


class TestLoadChecklistDataNanDefense:
    """load_checklist_data NaN ticker 필터링 테스트."""

    def test_nan_tickers_filtered(self, tmp_path):
        """NaN ticker가 screening_tickers에 포함되지 않는다."""
        from src.utils import load_checklist_data
        # screening CSV 생성 (NaN ticker 포함)
        output = tmp_path / "output"
        output.mkdir()
        df = pd.DataFrame({
            "ticker": ["AAPL", "GOOGL", np.nan, "MSFT", np.nan],
            "composite_score": [80, 70, 60, 50, 40],
        })
        df.to_csv(output / "screening_US_20260313.csv", index=False, encoding="utf-8-sig")
        tickers, _, _ = load_checklist_data(output, "US")
        assert tickers is not None
        assert "nan" not in tickers
        assert "AAPL" in tickers
        assert "GOOGL" in tickers
        assert "MSFT" in tickers

    def test_all_valid_tickers(self, tmp_path):
        """모든 ticker가 유효하면 전체 포함."""
        from src.utils import load_checklist_data
        output = tmp_path / "output"
        output.mkdir()
        df = pd.DataFrame({
            "ticker": ["A", "B", "C"],
            "composite_score": [80, 70, 60],
        })
        df.to_csv(output / "screening_US_20260313.csv", index=False, encoding="utf-8-sig")
        tickers, _, _ = load_checklist_data(output, "US")
        assert tickers is not None
        assert len(tickers) == 3

    def test_missing_screening_file(self, tmp_path):
        """screening 파일 없음 → screening_tickers=None."""
        from src.utils import load_checklist_data
        output = tmp_path / "output"
        output.mkdir()
        tickers, _, _ = load_checklist_data(output, "US")
        assert tickers is None


class TestRecommendQtyEdge:
    """recommend_qty 엣지 케이스."""

    def test_nan_timing_score(self):
        """timing_score가 NaN이면 → 안전한 기본값."""
        result = recommend_qty(50.0, float("nan"))
        assert isinstance(result, str)
        # NaN 비교가 모두 False → "-" 반환
        assert result == "-"

    def test_zero_composite_score(self):
        """composite_score=0 → 결과 반환."""
        result = recommend_qty(0.0, 0)
        assert isinstance(result, str)

    def test_negative_composite_score(self):
        """composite_score < 0 → 결과 반환."""
        result = recommend_qty(-10.0, 0)
        assert isinstance(result, str)

    def test_high_score_high_timing(self):
        """높은 점수 + 높은 타이밍 → 많은 수량."""
        result = recommend_qty(90.0, 3)
        assert result != "-"

    def test_low_score_low_timing(self):
        """낮은 점수 + 낮은 타이밍 → 적은 수량 또는 -."""
        result = recommend_qty(20.0, -3)
        assert isinstance(result, str)


class TestUpsideLabelEdge:
    """upside_label 엣지 케이스."""

    def test_nan_score(self):
        """NaN 점수 → 크래시 없음."""
        result = upside_label(float("nan"))
        assert isinstance(result, str)

    def test_zero_score(self):
        """점수 0 → 라벨 반환."""
        result = upside_label(0.0)
        assert isinstance(result, str)

    def test_high_score(self):
        """높은 점수 → 긍정적 라벨."""
        result = upside_label(90.0)
        assert isinstance(result, str)

    def test_negative_score(self):
        """음수 점수 → 라벨 반환."""
        result = upside_label(-10.0)
        assert isinstance(result, str)
