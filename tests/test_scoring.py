"""스코어링 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.normalizer import Normalizer
from src.scoring.holdings import compute_holding_score, assess_holding
from src.factors.registry import FactorDef, CategoryDef, FactorRegistry
from src.scoring.composite import CompositeScorer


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


class TestCompositeScorer:
    """복합 점수 계산 테스트."""

    @pytest.fixture
    def mini_registry(self):
        """최소 팩터 레지스트리 (2 카테고리 × 2 팩터)."""
        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(
                name="value", weight=0.5,
                factors=[
                    FactorDef(name="pe_ratio", category="value", weight=0.5, direction="asc"),
                    FactorDef(name="fcf_yield", category="value", weight=0.5, direction="desc"),
                ],
            ),
            CategoryDef(
                name="quality", weight=0.5,
                factors=[
                    FactorDef(name="roe", category="quality", weight=0.5, direction="desc"),
                    FactorDef(name="debt_to_equity", category="quality", weight=0.5, direction="asc"),
                ],
            ),
        ]
        return reg

    def test_score_returns_rank_column(self, mini_registry):
        scorer = CompositeScorer(mini_registry)
        df = pd.DataFrame({
            "pe_ratio": [10, 20, 30, 40, 50],
            "fcf_yield": [0.08, 0.06, 0.04, 0.02, 0.01],
            "roe": [0.20, 0.15, 0.10, 0.05, 0.02],
            "debt_to_equity": [30, 50, 80, 120, 200],
        }, index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        assert "composite_score" in result.columns
        assert "rank" in result.columns
        assert result["rank"].iloc[0] == 1  # best rank first

    def test_best_stock_ranks_first(self, mini_registry):
        """저PE, 고FCF, 고ROE, 저부채 종목이 1위여야 한다."""
        scorer = CompositeScorer(mini_registry)
        df = pd.DataFrame({
            "pe_ratio": [5, 50],  # A: 저평가
            "fcf_yield": [0.10, 0.01],  # A: 고수익
            "roe": [0.25, 0.03],  # A: 고품질
            "debt_to_equity": [20, 300],  # A: 저부채
        }, index=["A", "B"])
        result = scorer.score(df)
        assert result.loc["A", "rank"] == 1

    def test_nan_factor_redistributes_weight(self, mini_registry):
        """NaN 팩터가 있을 때 나머지 팩터로 가중치가 재분배되어야 한다."""
        scorer = CompositeScorer(mini_registry)
        df = pd.DataFrame({
            "pe_ratio": [10, 20, 30],
            "fcf_yield": [float("nan"), 0.06, 0.04],  # A: NaN
            "roe": [0.20, 0.15, 0.10],
            "debt_to_equity": [30, 50, 80],
        }, index=["A", "B", "C"])
        result = scorer.score(df)
        # A의 composite_score가 NaN이 아니어야 함 (나머지 팩터로 계산)
        assert pd.notna(result.loc["A", "composite_score"])

    def test_all_nan_returns_nan_score(self, mini_registry):
        """모든 팩터가 NaN이면 composite_score도 NaN이어야 한다."""
        scorer = CompositeScorer(mini_registry)
        df = pd.DataFrame({
            "pe_ratio": [float("nan")],
            "fcf_yield": [float("nan")],
            "roe": [float("nan")],
            "debt_to_equity": [float("nan")],
        }, index=["A"])
        result = scorer.score(df)
        assert pd.isna(result.loc["A", "composite_score"])

    def test_direction_asc_inverts_score(self, mini_registry):
        """direction='asc' 팩터는 낮은 값이 높은 점수를 받아야 한다."""
        scorer = CompositeScorer(mini_registry)
        # PE만 다름 (asc: 낮을수록 좋음), 나머지 동일
        df = pd.DataFrame({
            "pe_ratio": [5, 50],
            "fcf_yield": [0.05, 0.05],
            "roe": [0.15, 0.15],
            "debt_to_equity": [50, 50],
        }, index=["LOW_PE", "HIGH_PE"])
        result = scorer.score(df)
        assert result.loc["LOW_PE", "score_value"] > result.loc["HIGH_PE", "score_value"]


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

    def test_stop_loss_veto_no_buy(self):
        """-5% 손절 기준 도달 시 추가 매수를 추천하면 안 된다."""
        ts = self._make_ts(100, 100)
        # 강한 펀더멘탈이라도 -5% 이하면 매수 veto
        fund = {"returnOnEquity": 0.25, "profitMargins": 0.20}
        rec, action, qty = assess_holding(ts, -5.0, fund)
        assert rec != "적극 추가 매수", f"At -5% loss, got: {rec}"
        assert rec != "추가 매수 괜찮음", f"At -5% loss, got: {rec}"
        assert qty == "-", f"At -5% loss, qty should be '-', got: {qty}"
        assert "손절" in action, f"At -5% loss, action should mention 손절, got: {action}"

    def test_above_stop_loss_allows_buy(self):
        """-4.9% 손실은 손절 기준 미달이므로 매수 가능."""
        ts = self._make_ts(100, 100)
        fund = {"returnOnEquity": 0.25, "profitMargins": 0.20}
        rec, _, _ = assess_holding(ts, -4.9, fund)
        # -4.9%는 손절 미달이므로 veto 안 됨, 결과는 score에 따라 다름
        assert "손절 권장" not in rec  # 매수 비추가 아닌 이상

    def test_high_3m_uses_recent_window(self):
        """3개월 고점은 최근 63거래일 기준이어야 한다 (전체 기간이 아님)."""
        # 200일 시리즈: 처음 100일 200→150, 이후 100일 100→110
        prices_old = np.linspace(200, 150, 100)
        prices_recent = np.linspace(100, 110, 100)
        ts = pd.Series(np.concatenate([prices_old, prices_recent]))
        fund = {}
        # 전체 max=200이면 (110/200-1)*100=-45% → score -= 2
        # 3개월 max=110이면 (110/110-1)*100=0% → penalty 없음
        score_long = compute_holding_score(ts, 0.0, fund)
        # 최근 63일만 사용하는 짧은 시리즈
        ts_short = pd.Series(prices_recent[-63:])
        score_short = compute_holding_score(ts_short, 0.0, fund)
        # 긴 시리즈와 짧은 시리즈의 점수가 같아야 (3개월 윈도우 적용)
        assert score_long == score_short, (
            f"Long series score ({score_long}) != Short series score ({score_short}). "
            f"high_3m should use 63-day window, not all-time max."
        )
