"""스코어링 모듈 테스트."""

import pandas as pd
import pytest

from src.scoring.normalizer import Normalizer


class TestNormalizer:
    def setup_method(self):
        self.normalizer = Normalizer()
        self.sample = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])

    def test_zscore_mean_zero(self):
        result = self.normalizer.zscore(self.sample)
        assert result.mean() == pytest.approx(0.0, abs=1e-10)

    def test_percentile_rank_range(self):
        result = self.normalizer.percentile_rank(self.sample)
        assert result.min() > 0
        assert result.max() <= 100

    def test_minmax_range(self):
        result = self.normalizer.minmax(self.sample)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)

    def test_winsorize_clips_extremes(self):
        extreme = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 1000])
        result = self.normalizer.winsorize(extreme, lower=0.1, upper=0.9)
        assert result.max() < 1000
