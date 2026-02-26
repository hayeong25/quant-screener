"""포트폴리오 구성 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.portfolio.constructor import PortfolioConstructor


@pytest.fixture
def constructor():
    """테스트용 PortfolioConstructor (top_n=5)."""
    pc = object.__new__(PortfolioConstructor)
    pc._top_n = 5
    return pc


@pytest.fixture
def scored_df():
    """10종목 스코어링 결과."""
    tickers = [f"TICK{i}" for i in range(10)]
    return pd.DataFrame(
        {
            "composite_score": [90, 85, 80, 75, 70, 60, 50, 40, 30, 20],
            "rank": list(range(1, 11)),
        },
        index=tickers,
    )


class TestEqualWeight:
    def test_top_n_selected(self, constructor, scored_df):
        result = constructor.equal_weight(scored_df)
        assert len(result) == 5

    def test_equal_weights_sum_to_one(self, constructor, scored_df):
        result = constructor.equal_weight(scored_df)
        assert result["weight"].sum() == pytest.approx(1.0)

    def test_all_weights_equal(self, constructor, scored_df):
        result = constructor.equal_weight(scored_df)
        assert all(w == pytest.approx(0.2) for w in result["weight"])

    def test_empty_input(self, constructor):
        empty = pd.DataFrame({"composite_score": pd.Series(dtype=float), "rank": pd.Series(dtype=int)})
        result = constructor.equal_weight(empty)
        assert result.empty


class TestScoreWeight:
    def test_weights_proportional_to_score(self, constructor, scored_df):
        result = constructor.score_weight(scored_df)
        # 높은 점수 종목이 더 높은 비중
        assert result["weight"].iloc[0] > result["weight"].iloc[-1]

    def test_weights_sum_to_one(self, constructor, scored_df):
        result = constructor.score_weight(scored_df)
        assert result["weight"].sum() == pytest.approx(1.0)

    def test_zero_total_score_fallback(self, constructor):
        """모든 종목 점수가 0이면 동일 비중 fallback."""
        df = pd.DataFrame(
            {"composite_score": [0.0, 0.0, 0.0], "rank": [1, 2, 3]},
            index=["A", "B", "C"],
        )
        result = constructor.score_weight(df)
        assert result["weight"].sum() == pytest.approx(1.0)
        assert all(w == pytest.approx(1 / 3) for w in result["weight"])


class TestConvictionWeight:
    def test_low_vol_gets_higher_weight(self, constructor, scored_df):
        """낮은 변동성 종목이 더 높은 비중을 받는지 확인."""
        np.random.seed(42)
        dates = pd.bdate_range("2024-01-01", periods=60)
        prices = pd.DataFrame(index=dates)
        # TICK0: 낮은 변동성, TICK1: 높은 변동성, 점수는 TICK0이 더 높음
        for i in range(5):
            vol = 0.01 if i == 0 else 0.05
            prices[f"TICK{i}"] = 100 * np.exp(np.cumsum(np.random.normal(0, vol, 60)))
        result = constructor.conviction_weight(scored_df, prices)
        assert result["weight"].iloc[0] > result["weight"].iloc[1]

    def test_no_prices_fallback(self, constructor, scored_df):
        """가격 데이터 없으면 score_weight fallback."""
        result = constructor.conviction_weight(scored_df, prices=None)
        expected = constructor.score_weight(scored_df)
        pd.testing.assert_frame_equal(result, expected)

    def test_insufficient_data_fallback(self, constructor, scored_df):
        """가격 데이터 20일 미만이면 score_weight fallback."""
        dates = pd.bdate_range("2024-01-01", periods=10)
        prices = pd.DataFrame(
            {f"TICK{i}": np.linspace(100, 110, 10) for i in range(5)},
            index=dates,
        )
        result = constructor.conviction_weight(scored_df, prices)
        expected = constructor.score_weight(scored_df)
        pd.testing.assert_frame_equal(result, expected)


class TestApplyConstraints:
    def test_max_position_reduced(self, constructor):
        """개별 종목 비중이 클리핑 후 재정규화됨."""
        df = pd.DataFrame(
            {"weight": [0.5, 0.3, 0.2], "composite_score": [90, 80, 70]},
            index=["A", "B", "C"],
        )
        result = constructor.apply_constraints(df, max_position=0.4)
        # 재정규화 후 비중 합 = 1
        assert result["weight"].sum() == pytest.approx(1.0)
        # 클리핑 전보다는 최대 비중이 줄어듦
        assert result["weight"].max() < 0.5

    def test_sector_weight_reduced(self, constructor):
        """섹터 비중이 제한 후 재정규화됨."""
        df = pd.DataFrame(
            {"weight": [0.4, 0.3, 0.2, 0.1], "composite_score": [90, 85, 80, 75]},
            index=["A", "B", "C", "D"],
        )
        sector_map = pd.Series(["Tech", "Tech", "Health", "Health"], index=["A", "B", "C", "D"])
        result = constructor.apply_constraints(
            df, max_position=1.0, max_sector_weight=0.5, sector_map=sector_map,
        )
        # 재정규화 후 비중 합 = 1
        assert result["weight"].sum() == pytest.approx(1.0)
        # Tech 비중이 원래(0.7)보다 줄어듦
        tech_weight = result.loc[["A", "B"], "weight"].sum()
        assert tech_weight < 0.7

    def test_weights_renormalized(self, constructor):
        """제약 적용 후 비중 합이 1인지 확인."""
        df = pd.DataFrame(
            {"weight": [0.8, 0.15, 0.05], "composite_score": [90, 80, 70]},
            index=["A", "B", "C"],
        )
        result = constructor.apply_constraints(df, max_position=0.3)
        assert result["weight"].sum() == pytest.approx(1.0)
