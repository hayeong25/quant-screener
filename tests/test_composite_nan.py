"""CompositeScorer NaN 카테고리 처리 및 가중치 재분배 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.composite import CompositeScorer
from src.factors.registry import FactorRegistry


class TestCompositeScoreNaNCategory:
    """score_sentiment 부분 NaN 시에도 composite_score가 유효해야 한다."""

    def _make_scorer(self):
        return CompositeScorer(FactorRegistry("config/factors_conservative.yaml"))

    def _make_data(self, n=20, nan_sentiment_start=None):
        """테스트용 팩터 DataFrame 생성.

        nan_sentiment_start: 이 인덱스부터 sentiment 팩터를 NaN으로 설정.
        """
        np.random.seed(42)
        reg = FactorRegistry("config/factors_conservative.yaml")
        factor_names = reg.all_factor_names()
        data = {f: np.random.uniform(10, 90, n) for f in factor_names}
        if nan_sentiment_start is not None:
            sent_factors = [f.name for f in reg.get_category("sentiment").factors]
            for f in sent_factors:
                if f in data:
                    data[f][nan_sentiment_start:] = np.nan
        df = pd.DataFrame(data, index=[f"T{i}" for i in range(n)])
        df["sector"] = "Tech"
        return df

    def test_partial_sentiment_nan_composite_not_nan(self):
        """일부 종목의 sentiment 팩터가 NaN이어도 composite_score는 유효."""
        scorer = self._make_scorer()
        df = self._make_data(n=20, nan_sentiment_start=15)
        result = scorer.score(df)
        assert result["composite_score"].notna().all(), "composite should NOT be NaN"

    def test_no_nan_sentiment(self):
        """sentiment 팩터가 모두 유효하면 score_sentiment도 유효."""
        scorer = self._make_scorer()
        df = self._make_data(n=20)
        result = scorer.score(df)
        assert result["composite_score"].notna().all()
        assert result["score_sentiment"].notna().all()

    def test_composite_score_in_valid_range(self):
        """composite_score는 항상 0~100 범위."""
        scorer = self._make_scorer()
        df = self._make_data()
        result = scorer.score(df)
        valid = result["composite_score"].dropna()
        assert valid.min() >= -1, f"composite too low: {valid.min()}"
        assert valid.max() <= 101, f"composite too high: {valid.max()}"

    def test_rank_no_nan(self):
        """rank에 NaN이 없어야 한다."""
        scorer = self._make_scorer()
        df = self._make_data(n=20, nan_sentiment_start=15)
        result = scorer.score(df)
        assert result["rank"].notna().all()

    def test_single_ticker(self):
        """단일 종목 스코어링."""
        scorer = self._make_scorer()
        df = self._make_data(n=1)
        result = scorer.score(df)
        assert len(result) == 1
        assert result["composite_score"].notna().all()

    def test_all_same_values(self):
        """모든 종목의 팩터 값이 동일해도 crash 없음."""
        scorer = self._make_scorer()
        reg = FactorRegistry("config/factors_conservative.yaml")
        factor_names = reg.all_factor_names()
        data = {f: [50.0] * 10 for f in factor_names}
        df = pd.DataFrame(data, index=[f"T{i}" for i in range(10)])
        df["sector"] = "Tech"
        result = scorer.score(df)
        assert result["composite_score"].notna().all()
