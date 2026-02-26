"""스코어링 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.normalizer import Normalizer
from src.scoring.holdings import compute_holding_score, assess_holding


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


class TestHoldingsScoring:
    """보유종목 평가 회귀 테스트."""

    def _make_ts(self, start, end, n=60):
        return pd.Series(np.linspace(start, end, n))

    def test_pnl_score_monotonically_decreases(self):
        """손실이 커질수록 점수는 단조 감소해야 한다."""
        ts = self._make_ts(100, 100)  # flat price
        fund = {}  # 펀더멘탈 없이 PnL만 테스트

        scores = []
        for pnl in [10, 0, -3, -5, -10, -15, -25, -30]:
            score = compute_holding_score(ts, pnl, fund)
            scores.append(score)

        # -5% 이하부터는 점수가 감소해야 함
        for i in range(3, len(scores) - 1):
            assert scores[i] >= scores[i + 1], (
                f"Score at pnl={[10,0,-3,-5,-10,-15,-25,-30][i]}% "
                f"({scores[i]}) < score at pnl={[10,0,-3,-5,-10,-15,-25,-30][i+1]}% "
                f"({scores[i+1]})"
            )

    def test_stop_loss_threshold_no_buy_bonus(self):
        """-5% 손절 기준에서 추가 매수 보너스(+1)가 없어야 한다."""
        ts = self._make_ts(100, 100)
        fund = {}
        score_at_minus5 = compute_holding_score(ts, -5.0, fund)
        score_at_minus3 = compute_holding_score(ts, -3.0, fund)
        # -5%는 -3%보다 점수가 낮아야 함 (bonus가 아닌 penalty)
        assert score_at_minus5 <= score_at_minus3

    def test_nan_fundamentals_dont_crash(self):
        """NaN 펀더멘탈 값이 있어도 크래시하지 않아야 한다."""
        ts = self._make_ts(100, 100)
        fund = {
            "returnOnEquity": float("nan"),
            "profitMargins": float("nan"),
            "debtToEquity": float("nan"),
            "revenueGrowth": float("nan"),
            "earningsGrowth": float("nan"),
            "forwardPE": float("nan"),
        }
        score = compute_holding_score(ts, 0.0, fund)
        assert isinstance(score, int)

    def test_deep_loss_not_recommend_buy(self):
        """-30% 손실에서 '적극 추가 매수'를 추천하면 안 된다."""
        ts = self._make_ts(100, 100)
        fund = {}
        buy_rec, _, _ = assess_holding(ts, -30.0, fund)
        assert buy_rec != "적극 추가 매수", (
            f"Should not recommend buying at -30% loss, got: {buy_rec}"
        )
