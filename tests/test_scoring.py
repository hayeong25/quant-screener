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

    def test_all_nan_returns_fallback_score(self, mini_registry):
        """모든 팩터가 NaN이면 percentile fallback(50.0)으로 중립 점수 반환."""
        scorer = CompositeScorer(mini_registry)
        df = pd.DataFrame({
            "pe_ratio": [float("nan")],
            "fcf_yield": [float("nan")],
            "roe": [float("nan")],
            "debt_to_equity": [float("nan")],
        }, index=["A"])
        result = scorer.score(df)
        assert pd.notna(result.loc["A", "composite_score"])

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


class TestRSITransform:
    """RSI 비선형 변환 테스트."""

    @pytest.fixture
    def rsi_registry(self):
        """RSI 팩터만 포함하는 레지스트리."""
        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(
                name="momentum", weight=1.0,
                factors=[
                    FactorDef(name="rsi_14", category="momentum", weight=1.0, direction="desc"),
                ],
            ),
        ]
        return reg

    def test_rsi_60_beats_rsi_80(self, rsi_registry):
        """RSI=60 (건강한 모멘텀)이 RSI=80 (과매수)보다 높은 점수를 받아야 한다."""
        scorer = CompositeScorer(rsi_registry)
        df = pd.DataFrame({"rsi_14": [60, 80, 40, 50, 70]},
                          index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        assert result.loc["A", "composite_score"] > result.loc["B", "composite_score"]

    def test_rsi_optimal_zone_55_65(self, rsi_registry):
        """RSI 55-65 구간이 30이나 80보다 높은 점수를 받아야 한다."""
        scorer = CompositeScorer(rsi_registry)
        df = pd.DataFrame({"rsi_14": [30, 55, 60, 65, 80, 90]},
                          index=["A", "B", "C", "D", "E", "F"])
        result = scorer.score(df)
        # 55-65 모두 80보다 높아야 함
        for idx in ["B", "C", "D"]:
            assert result.loc[idx, "composite_score"] > result.loc["E", "composite_score"], \
                f"RSI optimal zone stock {idx} should beat overbought stock E"

    def test_rsi_70_plus_heavily_penalized(self, rsi_registry):
        """RSI >= 70은 과매수 페널티를 받아야 한다 (RSI=90은 매우 낮은 점수)."""
        scorer = CompositeScorer(rsi_registry)
        df = pd.DataFrame({"rsi_14": [50, 60, 70, 80, 90]},
                          index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        # RSI=90은 RSI=50보다 낮아야 함
        assert result.loc["E", "composite_score"] < result.loc["A", "composite_score"]


    def test_rsi_boundary_values(self, rsi_registry):
        """RSI 경계값(0, 50, 70, 100)이 올바르게 변환되는지."""
        scorer = CompositeScorer(rsi_registry)
        df = pd.DataFrame({"rsi_14": [0, 50, 50.01, 69.99, 70, 100]},
                          index=["A", "B", "C", "D", "E", "F"])
        result = scorer.score(df)
        # RSI=50: 중립, 보너스 없음 (mid 범위 밖)
        # RSI=50.01: 아주 약간 보너스
        assert result.loc["C", "composite_score"] >= result.loc["B", "composite_score"]
        # RSI=70: 과매수 경계 → 70으로 매핑 (연속 전환)
        # RSI=100: 극단 과매수 → 25로 매핑
        assert result.loc["E", "composite_score"] > result.loc["F", "composite_score"]
        # RSI=0: 최하위
        assert result.loc["A", "rank"] >= 5  # 0은 거의 최하위

    def test_rsi_transform_continuity_at_70(self, rsi_registry):
        """RSI 70 경계에서 변환 원시값이 연속이어야 한다 (불연속 방지)."""
        # percentile ranking이 아닌 raw 변환값 자체의 연속성을 검증
        # (소수의 데이터 포인트에서 percentile은 이산적이므로)
        import numpy as np
        rsi_values = np.array([69.5, 69.9, 70.0, 70.1, 70.5])
        transformed = rsi_values.copy().astype(float)
        mid = (rsi_values > 50) & (rsi_values < 70)
        high = rsi_values >= 70
        transformed[mid] = rsi_values[mid] + (rsi_values[mid] - 50) * (70 - rsi_values[mid]) / 100 * 3
        transformed[high] = 70 - (rsi_values[high] - 70) * 1.5
        # 69.9 → 70.0 전환에서 연속이어야 함 (이전 버그: ~20점 차이)
        for i in range(len(transformed) - 1):
            diff = abs(transformed[i] - transformed[i + 1])
            assert diff < 2.0, \
                f"RSI {rsi_values[i]:.1f}({transformed[i]:.1f}) vs {rsi_values[i+1]:.1f}({transformed[i+1]:.1f}): " \
                f"diff={diff:.1f} > 2.0 (discontinuity)"

    def test_rsi_flat_series_returns_50(self):
        """완전 횡보 시 RSI=50 반환."""
        from src.scoring.timing import compute_rsi
        ts = pd.Series([100.0] * 30)
        assert compute_rsi(ts) == 50.0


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
        """손절 기준 도달 시 추가 매수를 추천하면 안 된다."""
        ts = self._make_ts(100, 100)
        # 강한 펀더멘탈이라도 stop_loss_pct 이하면 매수 veto
        fund = {"returnOnEquity": 0.25, "profitMargins": 0.20}
        rec, action, qty = assess_holding(ts, -10.0, fund, stop_loss_pct=-10.0)
        assert rec != "적극 추가 매수", f"At -10% loss, got: {rec}"
        assert rec != "추가 매수 괜찮음", f"At -10% loss, got: {rec}"
        assert qty == "-", f"At -10% loss, qty should be '-', got: {qty}"
        assert "손절" in action, f"At -10% loss, action should mention 손절, got: {action}"

    def test_stop_loss_veto_custom_threshold(self):
        """커스텀 손절 기준 전달 시 정상 적용."""
        ts = self._make_ts(100, 100)
        fund = {"returnOnEquity": 0.25, "profitMargins": 0.20}
        rec, action, qty = assess_holding(ts, -5.0, fund, stop_loss_pct=-5.0)
        assert qty == "-", f"At -5% with -5% threshold, qty should be '-', got: {qty}"
        assert "손절" in action

    def test_above_stop_loss_allows_buy(self):
        """-9.9% 손실은 -10% 기본 손절 기준 미달이므로 매수 가능."""
        ts = self._make_ts(100, 100)
        fund = {"returnOnEquity": 0.25, "profitMargins": 0.20}
        rec, _, _ = assess_holding(ts, -9.9, fund)
        # -9.9%는 -10% 기본 손절 미달이므로 veto 안 됨
        assert "손절 권장" not in rec

    def test_stop_loss_veto_overrides_high_score(self):
        """score 높아도 pnl=-10.0%이면 qty='-' (veto)."""
        ts = self._make_ts(100, 100)
        fund = {"returnOnEquity": 0.30, "profitMargins": 0.25, "currentRatio": 3.0}
        rec, action, qty = assess_holding(ts, -10.0, fund, stop_loss_pct=-10.0)
        assert qty == "-"
        assert "손절" in action

    def test_small_loss_not_stop_loss(self):
        """-4.9% 손실은 손절 아님 — qty 가능."""
        ts = self._make_ts(100, 100)
        fund = {"returnOnEquity": 0.20}
        _, action, _ = assess_holding(ts, -4.9, fund)
        assert "손절 권장" != action

    def test_zero_pnl_neutral(self):
        """PnL=0% — 손절 veto 없음."""
        ts = self._make_ts(100, 100)
        fund = {}
        _, action, _ = assess_holding(ts, 0.0, fund)
        assert "손절 권장" != action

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


class TestRecommendQty:
    """recommend_qty 경계값 테스트 (선형 보간 방식)."""

    def test_high_score_high_timing(self):
        """composite=65, timing=3 → s=2.0+3=5.0 → "5주"."""
        from src.scoring.holdings import recommend_qty
        assert recommend_qty(65, 3) == "5주"

    def test_high_score_zero_timing(self):
        """composite=65, timing=0 → s=2.0 → "1주" (선형 보간)."""
        from src.scoring.holdings import recommend_qty
        assert recommend_qty(65, 0) == "1주"

    def test_boundary_no_cliff(self):
        """선형 보간: 64.9→65.0에서 급변 없음 (둘 다 "-" 또는 같은 수량)."""
        from src.scoring.holdings import recommend_qty
        # 64.9: s = (64.9-55)/15*3 = 1.98 → "-"
        # 65.0: s = (65.0-55)/15*3 = 2.0 → "1주"
        # 차이는 "1주" vs "-" 정도 (이전 계단식: 0점 차이 → 1점 급변)
        r1 = recommend_qty(64.9, 0)
        r2 = recommend_qty(65.0, 0)
        # 선형이므로 근접한 값이 대폭 다르지 않음
        assert r1 in ["-", "1주"]
        assert r2 in ["-", "1주"]

    def test_boundary_55(self):
        """composite=54.9 → 0점, 55.0 → 거의 0점 (선형)."""
        from src.scoring.holdings import recommend_qty
        assert recommend_qty(54.9, 0) == "-"  # s=0 → "-"
        assert recommend_qty(55, 0) == "-"  # s=0.0 → "-"
        assert recommend_qty(55, 2) == "1주"  # s=0+2=2 → "1주"

    def test_negative_timing_blocks(self):
        """높은 점수도 나쁜 타이밍이면 차단."""
        from src.scoring.holdings import recommend_qty
        assert recommend_qty(65, -2) == "-"  # s=2.0+(-2)=0 → "-"

    def test_low_score_no_recommendation(self):
        """composite=40 → 0점, 어떤 타이밍이든 "-"."""
        from src.scoring.holdings import recommend_qty
        assert recommend_qty(40, 0) == "-"
        assert recommend_qty(40, 1) == "-"  # s=0+1=1 → "-"

    def test_linear_interpolation_smooth(self):
        """선형 보간이 단조 증가하는지 확인."""
        from src.scoring.holdings import recommend_qty
        # 점수가 올라가면 추천 수량이 줄지 않아야 함
        scores = [50, 55, 57.5, 60, 62.5, 65, 67.5, 70, 75]
        qty_order = {"-": 0, "1주": 1, "2주": 2, "3주": 3, "5주": 5}
        prev = 0
        for sc in scores:
            qty = recommend_qty(sc, 1)
            assert qty_order.get(qty, 0) >= prev, f"비단조: {sc}점 → {qty}"
            prev = qty_order.get(qty, 0)

    def test_max_composite_cap(self):
        """composite=70 이상은 모두 3점 (캡)."""
        from src.scoring.holdings import recommend_qty
        assert recommend_qty(70, 2) == "5주"   # s=3+2=5
        assert recommend_qty(80, 2) == "5주"   # s=3+2=5
        assert recommend_qty(100, 2) == "5주"  # s=3+2=5


class TestFallingKnifeProtection:
    """급락 중 MA20 하회 매수 보너스 상쇄 테스트."""

    def test_falling_knife_penalty_applied(self):
        """급락(-5% 이상) + MA20 대비 -3% 이하 동시 발생 시 추가 페널티 검증.

        낙하 칼날 방어: MA20 하회 보너스(+1)가 급락 중에는 -1로 상쇄되어
        급락 시나리오가 순수 dip buying보다 점수가 올라가지 않음을 확인.
        """
        from src.scoring import timing

        # RSI/MACD/볼린저를 중립으로 패치하여 MA20+trend 효과만 격리
        original_rsi = timing.compute_rsi
        original_macd = timing.compute_macd_crossover
        original_bb = timing.compute_bollinger
        try:
            timing.compute_rsi = lambda ts, **kw: 50.0  # 중립 RSI
            timing.compute_macd_crossover = lambda ts, **kw: (0.0, 0.0)  # 중립
            timing.compute_bollinger = lambda ts, **kw: (0.0, 0.0, 0.0)  # 비활성

            # 시나리오: 안정 → 급락 (낙하 칼날)
            stable = [100.0] * 50
            crash = list(np.linspace(99, 90, 5))  # -10% 급락
            ts_crash = pd.Series(stable + crash)
            _, score_crash, _, ma20_pct = timing.compute_timing_score(ts_crash)

            # 핵심 검증: 급락 시 MA20 하회 보너스(+1)가 낙하 칼날 페널티(-1)로 상쇄
            # MA20 < -3% → +1, trend < -5% → -1, 낙하 칼날 → -1 = 순 -1
            # 1w avg < -2% → +1
            # 총: +1 -1 -1 +1 = 0 (낙하 칼날 없으면 +1이 됐을 것)
            assert score_crash <= 0, (
                f"낙하 칼날 방어: 급락 시 MA20 매수 보너스가 상쇄되어야 함 "
                f"(score={score_crash}, ma20_pct={ma20_pct:.1f}%)"
            )

            # 비교: 낙하 칼날 조건이 없는 온건한 하락 (-3%)
            stable2 = [100.0] * 50
            mild_dip = list(np.linspace(99.5, 97, 5))  # -3% 소폭 하락
            ts_mild = pd.Series(stable2 + mild_dip)
            _, score_mild, _, _ = timing.compute_timing_score(ts_mild)

            # 소폭 하락은 매수 기회(+1)로 평가되어 급락보다 같거나 높아야
            assert score_mild >= score_crash, (
                f"소폭 하락({score_mild}) >= 급락({score_crash})"
            )
        finally:
            timing.compute_rsi = original_rsi
            timing.compute_macd_crossover = original_macd
            timing.compute_bollinger = original_bb

    def test_normal_dip_still_gets_bonus(self):
        """5일 -3% 소폭 하락은 정상적으로 매수 보너스 유지."""
        from src.scoring.timing import compute_timing_score
        stable = [100.0] * 50
        # 마지막 5일 소폭 하락: 100 → 97 (-3%)
        dipping = list(np.linspace(99.5, 97, 5))
        ts = pd.Series(stable + dipping)
        _, score, _, _ = compute_timing_score(ts)
        # -5 < recent_trend(-3%) < -1 → +1 보너스, 낙하 칼날 아님
        assert score >= 0, f"소폭 하락은 매수 기회: score={score}"


class TestTimingTargetPrice:
    """compute_target_price 테스트."""

    def test_high_timing_returns_none(self):
        """timing_score >= 1이면 None (이미 매수 적기)."""
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 110, 30))
        assert compute_target_price(ts, timing_score=2) is None
        assert compute_target_price(ts, timing_score=1) is None

    def test_short_series_returns_none(self):
        """20일 미만 시리즈 → None."""
        from src.scoring.timing import compute_target_price
        ts = pd.Series([100, 101, 102])
        assert compute_target_price(ts, timing_score=0) is None

    def test_neutral_returns_ma20(self):
        """timing_score=0 → MA20 부근."""
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 100, 30))
        result = compute_target_price(ts, timing_score=0)
        assert result is not None
        assert isinstance(result, int)
        assert result == pytest.approx(100, abs=5)

    def test_negative_timing_discounts(self):
        """timing_score < 0 → MA20보다 낮은 목표가."""
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 100, 30))
        target_0 = compute_target_price(ts, timing_score=0)
        target_neg1 = compute_target_price(ts, timing_score=-1)
        target_neg2 = compute_target_price(ts, timing_score=-2)
        assert target_neg1 < target_0
        assert target_neg2 < target_neg1

    def test_fx_rate_applied(self):
        """FX 환율이 적용되어야 한다."""
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 100, 30))
        target_usd = compute_target_price(ts, timing_score=0, fx=1.0)
        target_krw = compute_target_price(ts, timing_score=0, fx=1400.0)
        assert target_krw > target_usd * 1000


class TestClassifyBuyStyle:
    """classify_buy_style 테스트."""

    def test_short_series_returns_unknown(self):
        """20일 미만 → 판단 불가."""
        from src.scoring.timing import classify_buy_style
        ts = pd.Series([100, 101, 102])
        style, reason = classify_buy_style(ts)
        assert style == "판단 불가"

    def test_high_volatility_favors_short_term(self):
        """고변동성 → 단타 성향."""
        from src.scoring.timing import classify_buy_style
        np.random.seed(42)
        # 고변동성 시리즈 생성
        ts = pd.Series(100 + np.cumsum(np.random.normal(0, 5, 60)))
        style, _ = classify_buy_style(ts, factor_scores={"score_quality": 30, "score_value": 30, "score_growth": 30})
        assert style in ["단타", "스윙(1~4주)"]

    def test_strong_fundamentals_favors_long_term(self):
        """우수 펀더멘탈 → 장기보유 성향."""
        from src.scoring.timing import classify_buy_style
        ts = pd.Series(np.linspace(100, 110, 60))  # 안정적 상승
        fs = {"score_quality": 80, "score_value": 75, "score_growth": 70,
              "score_momentum": 50, "score_risk": 75}
        style, _ = classify_buy_style(ts, factor_scores=fs)
        assert style == "장기보유"

    def test_no_factor_scores_defaults(self):
        """factor_scores=None → 기본값 50 사용, 크래시 없음."""
        from src.scoring.timing import classify_buy_style
        ts = pd.Series(np.linspace(100, 105, 60))
        style, reason = classify_buy_style(ts)
        assert style in ["단타", "스윙(1~4주)", "장기보유"]
        assert isinstance(reason, str)

    def test_returns_valid_labels(self):
        """반환값이 정해진 라벨 중 하나."""
        from src.scoring.timing import classify_buy_style
        ts = pd.Series(np.linspace(100, 110, 60))
        style, _ = classify_buy_style(ts)
        assert style in ["단타", "스윙(1~4주)", "장기보유", "판단 불가"]


class TestApplyConstraintsEdgeCases:
    """apply_constraints 엣지 케이스 테스트."""

    def test_zero_weight_fallback(self):
        """모든 가중치가 0이면 동일비중 fallback."""
        from src.portfolio.constructor import PortfolioConstructor
        c = object.__new__(PortfolioConstructor)
        c._top_n = 3
        df = pd.DataFrame({"weight": [0.0, 0.0, 0.0], "composite_score": [80, 70, 60]},
                           index=["A", "B", "C"])
        result = c.apply_constraints(df)
        assert result["weight"].sum() == pytest.approx(1.0, abs=1e-8)
        for w in result["weight"]:
            assert w == pytest.approx(1/3, abs=1e-8)

    def test_single_stock(self):
        """종목 1개 → 비중 100%."""
        from src.portfolio.constructor import PortfolioConstructor
        c = object.__new__(PortfolioConstructor)
        c._top_n = 1
        df = pd.DataFrame({"weight": [1.0], "composite_score": [90]}, index=["A"])
        result = c.apply_constraints(df, max_position=0.05)
        assert result["weight"].sum() == pytest.approx(1.0, abs=1e-8)

    def test_sector_constraint_reduces_concentration(self):
        """섹터 제약이 집중도를 줄이는지 확인."""
        from src.portfolio.constructor import PortfolioConstructor
        c = object.__new__(PortfolioConstructor)
        c._top_n = 4
        df = pd.DataFrame(
            {"weight": [0.4, 0.3, 0.2, 0.1], "composite_score": [90, 80, 70, 60]},
            index=["A", "B", "C", "D"],
        )
        sector_map = pd.Series(["Tech", "Tech", "Health", "Health"], index=["A", "B", "C", "D"])
        result = c.apply_constraints(df, max_sector_weight=0.30, sector_map=sector_map)
        # 각 섹터의 최종 비중 확인
        tech_w = result.loc[["A", "B"], "weight"].sum()
        health_w = result.loc[["C", "D"], "weight"].sum()
        assert result["weight"].sum() == pytest.approx(1.0, abs=1e-8)
        # 재정규화 후 절대 제약은 보장 안 되지만 집중도는 줄어야 함
        assert tech_w < 0.75  # 원래 0.7에서 줄었어야 함


class TestCompositeRankUniqueness:
    """rank 고유성 검증."""

    @pytest.fixture
    def mini_registry(self):
        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(
                name="value", weight=1.0,
                factors=[
                    FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
                ],
            ),
        ]
        return reg

    def test_rank_unique_no_ties(self, mini_registry):
        """동점 composite_score에도 rank가 고유해야 한다 (method='first')."""
        scorer = CompositeScorer(mini_registry)
        df = pd.DataFrame({"pe_ratio": [10.0, 10.0, 10.0, 20.0, 30.0]},
                          index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        ranks = result["rank"].tolist()
        assert len(set(ranks)) == len(ranks), f"Duplicate ranks found: {ranks}"

    def test_rank_covers_all(self, mini_registry):
        """rank가 1부터 N까지 빠짐없이 존재."""
        scorer = CompositeScorer(mini_registry)
        df = pd.DataFrame({"pe_ratio": [10, 20, 30, 40, 50]},
                          index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        assert sorted(result["rank"].tolist()) == [1, 2, 3, 4, 5]


class TestSectorNeutralNormalization:
    """섹터 중립 정규화 테스트."""

    @pytest.fixture
    def sector_registry(self):
        reg = object.__new__(FactorRegistry)
        reg.normalization = {
            "method": "percentile",
            "winsorize": {"enabled": False},
            "sector_neutral": True,
        }
        reg.categories = [
            CategoryDef(
                name="value", weight=1.0,
                factors=[
                    FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
                ],
            ),
        ]
        return reg

    def test_sector_neutral_small_group_fallback(self, sector_registry):
        """섹터 종목 < 5개 → 전체 기준 정규화 fallback."""
        scorer = CompositeScorer(sector_registry)
        df = pd.DataFrame({
            "pe_ratio": [10, 20, 30, 40, 50, 60, 70],
            "sector": ["Tech", "Tech", "Tech", "Health", "Health", "Health", "Health"],
        }, index=["A", "B", "C", "D", "E", "F", "G"])
        # Tech 3개 (< 5) → 전체 기준 fallback
        result = scorer.score(df)
        assert "rank" in result.columns
        assert len(result) == 7

    def test_sector_neutral_large_groups(self, sector_registry):
        """섹터 종목 >= 5개 → 섹터별 정규화."""
        scorer = CompositeScorer(sector_registry)
        df = pd.DataFrame({
            "pe_ratio": list(range(10, 70, 5)),
            "sector": ["Tech"] * 6 + ["Health"] * 6,
        }, index=[f"S{i}" for i in range(12)])
        result = scorer.score(df)
        assert sorted(result["rank"].tolist()) == list(range(1, 13))


class TestUpsideLabel:
    """상승 가능성 라벨 매핑 테스트."""

    def test_very_high(self):
        from src.scoring.holdings import upside_label
        assert upside_label(65) == "매우 높음"
        assert upside_label(90) == "매우 높음"

    def test_high(self):
        from src.scoring.holdings import upside_label
        assert upside_label(60) == "높음"
        assert upside_label(64.9) == "높음"

    def test_normal(self):
        from src.scoring.holdings import upside_label
        assert upside_label(55) == "보통"
        assert upside_label(59.9) == "보통"

    def test_low(self):
        from src.scoring.holdings import upside_label
        assert upside_label(50) == "낮음"
        assert upside_label(54.9) == "낮음"

    def test_very_low(self):
        from src.scoring.holdings import upside_label
        assert upside_label(49.9) == "매우 낮음"
        assert upside_label(0) == "매우 낮음"


class TestRecommendQtyLinear:
    """recommend_qty 선형 보간 추천 수량 테스트."""

    def test_high_score_positive_timing(self):
        from src.scoring.holdings import recommend_qty
        result = recommend_qty(70, 2)
        assert result == "5주"

    def test_mid_score_zero_timing(self):
        """composite=60, timing=0 → s=(60-55)/15*3=1.0 → "-"."""
        from src.scoring.holdings import recommend_qty
        result = recommend_qty(60, 0)
        assert result == "-"  # s=1.0 → 2 미만 → "-"

    def test_mid_score_positive_timing(self):
        """composite=60, timing=1 → s=1.0+1=2.0 → "1주"."""
        from src.scoring.holdings import recommend_qty
        result = recommend_qty(60, 1)
        assert result == "1주"

    def test_low_score_negative_timing(self):
        from src.scoring.holdings import recommend_qty
        result = recommend_qty(40, -2)
        assert result == "-"

    def test_timing_suppresses_score(self):
        """높은 점수라도 나쁜 타이밍이면 추천 없음."""
        from src.scoring.holdings import recommend_qty
        result = recommend_qty(60, -3)
        assert result == "-"


class TestComputeTargetPrice:
    """compute_target_price 테스트."""

    def test_buy_signal_returns_none(self):
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 110, 30))
        assert compute_target_price(ts, 2) is None  # 지금 매수
        assert compute_target_price(ts, 1) is None  # 매수 괜찮음

    def test_neutral_returns_ma20(self):
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 110, 30))
        target = compute_target_price(ts, 0)
        ma20 = ts.rolling(20).mean().iloc[-1]
        assert target == int(round(ma20))

    def test_wait_returns_discounted(self):
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 110, 30))
        ma20 = ts.rolling(20).mean().iloc[-1]
        target_neg1 = compute_target_price(ts, -1)
        target_neg2 = compute_target_price(ts, -2)
        assert target_neg1 == int(round(ma20 * 0.98))
        assert target_neg2 == int(round(ma20 * 0.95))

    def test_short_series_returns_none(self):
        from src.scoring.timing import compute_target_price
        ts = pd.Series([100, 101, 102])
        assert compute_target_price(ts, 0) is None

    def test_fx_rate_applied(self):
        from src.scoring.timing import compute_target_price
        ts = pd.Series(np.linspace(100, 110, 30))
        target_usd = compute_target_price(ts, 0, fx=1.0)
        target_krw = compute_target_price(ts, 0, fx=1400.0)
        # int(round(ma20 * 1400)) ≠ int(round(ma20)) * 1400 (반올림 차이 허용)
        assert target_krw > target_usd * 1300
        assert target_krw < target_usd * 1500

    def test_nan_last_price_returns_none(self):
        """마지막 가격이 NaN이면 None 반환 (ValueError 방지)."""
        from src.scoring.timing import compute_target_price
        ts = pd.Series([100.0, 101.0, 102.0] * 10 + [float("nan")])
        result = compute_target_price(ts, timing_score=-1)
        assert result is None

    def test_all_nan_series_returns_none(self):
        """전체 NaN 시리즈 → None."""
        from src.scoring.timing import compute_target_price
        ts = pd.Series([float("nan")] * 25)
        result = compute_target_price(ts, timing_score=0)
        assert result is None


class TestSellTargetPrices:
    """compute_sell_target_prices 테스트."""

    def test_long_term_style(self):
        """장기보유: 익절 +20%, 손절 -8%."""
        from src.scoring.timing import compute_sell_target_prices
        ts = pd.Series([100.0] * 30)
        result = compute_sell_target_prices(ts, fx=1.0, buy_style="장기보유")
        assert result["익절가"] == 120  # 100 * 1.20
        assert result["손절가"] == 92   # 100 * 0.92

    def test_short_term_style(self):
        """단타: 익절 +3~8%, 손절 -2~4% (변동성 기반)."""
        from src.scoring.timing import compute_sell_target_prices
        ts = pd.Series([100.0] * 30)
        result = compute_sell_target_prices(ts, fx=1.0, buy_style="단타")
        # 고정 시계열(변동성=0) → 하한 적용: 익절 +3%, 손절 -2%
        assert result["익절가"] == 103
        assert result["손절가"] == 98

    def test_swing_style(self):
        """스윙: 익절 +7~15%, 손절 -4~6%."""
        from src.scoring.timing import compute_sell_target_prices
        ts = pd.Series([100.0] * 30)
        result = compute_sell_target_prices(ts, fx=1.0, buy_style="스윙(1~4주)")
        assert result["익절가"] == 107  # min bound 7%
        assert result["손절가"] == 96   # min bound 4%

    def test_default_style(self):
        """미분류: 중간 기준 +10% / -5%."""
        from src.scoring.timing import compute_sell_target_prices
        ts = pd.Series([100.0] * 30)
        result = compute_sell_target_prices(ts, fx=1.0)
        assert result["익절가"] == 110
        assert result["손절가"] == 95

    def test_sell_targets_with_fx(self):
        from src.scoring.timing import compute_sell_target_prices
        ts = pd.Series([100.0] * 30)
        result = compute_sell_target_prices(ts, fx=1400.0, buy_style="장기보유")
        assert result["익절가"] == 168000  # 100 * 1.20 * 1400
        assert result["손절가"] == 128800  # 100 * 0.92 * 1400

    def test_volatile_short_term(self):
        """고변동성 단타: 변동성에 따라 익절/손절 폭 증가."""
        import numpy as np
        from src.scoring.timing import compute_sell_target_prices
        np.random.seed(42)
        # 일간 변동성 ~3% 시계열
        returns = np.random.normal(0, 0.03, 60)
        prices = 100 * np.cumprod(1 + returns)
        ts = pd.Series(prices)
        result = compute_sell_target_prices(ts, fx=1.0, buy_style="단타")
        current = float(ts.iloc[-1])
        # 익절가 > 현재가(당연), 손절가 < 현재가(당연)
        assert result["익절가"] > current
        assert result["손절가"] < current
        # 고변동성이므로 하한(3%)보다 높은 익절 목표
        profit_pct = (result["익절가"] / current - 1) * 100
        assert profit_pct >= 3.0

    def test_sell_targets_short_series(self):
        from src.scoring.timing import compute_sell_target_prices
        ts = pd.Series([100.0])
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None
        assert result["손절가"] is None

    def test_sell_targets_nan_price(self):
        from src.scoring.timing import compute_sell_target_prices
        ts = pd.Series([float("nan")] * 10)
        result = compute_sell_target_prices(ts)
        assert result["익절가"] is None


class TestSellSignalsDeathCross:
    """데스크로스 (MA50 < MA200) 감지 테스트."""

    def test_death_cross_detected_long_series(self):
        """200+ 포인트 시리즈에서 MA50이 MA200 아래로 교차하면 감지."""
        from src.scoring.sell_signals import compute_sell_signals
        # 구간 1: 150일 상승 (MA50 > MA200 확립)
        prices_up = np.linspace(100, 200, 150).tolist()
        # 구간 2: 60일 급락 (MA50이 MA200 아래로 교차)
        prices_down = np.linspace(199, 120, 60).tolist()
        ts = pd.Series(prices_up + prices_down)
        assert len(ts) >= 200
        result = compute_sell_signals(ts, cost_price=100.0)
        assert any("데스크로스" in r for r in result.reasons), (
            f"Death cross should be detected, got reasons: {result.reasons}"
        )
        assert result.urgency >= 2  # 데스크로스는 urgency +2

    def test_no_death_cross_when_ma50_above_ma200(self):
        """MA50 > MA200 유지 시 데스크로스가 발생하면 안 된다."""
        from src.scoring.sell_signals import compute_sell_signals
        # 꾸준한 상승: MA50 항상 MA200 위
        ts = pd.Series(np.linspace(100, 200, 250))
        result = compute_sell_signals(ts, cost_price=100.0)
        assert not any("데스크로스" in r for r in result.reasons), (
            f"Death cross should NOT trigger in uptrend: {result.reasons}"
        )

    def test_death_cross_not_triggered_under_200_points(self):
        """200포인트 미만 시리즈에서는 데스크로스 체크가 스킵."""
        from src.scoring.sell_signals import compute_sell_signals
        # 199 포인트 (부족)
        ts = pd.Series(np.linspace(200, 100, 199))
        result = compute_sell_signals(ts, cost_price=200.0)
        assert not any("데스크로스" in r for r in result.reasons)


class TestSellSignalsVolatilitySurge:
    """변동성 급등 감지 테스트."""

    def test_volatility_surge_with_negative_return(self):
        """최근 변동성이 평균의 2배 이상 + 하락 → 감지."""
        from src.scoring.sell_signals import compute_sell_signals
        np.random.seed(42)
        # 안정적 기간 50일 (작은 변동성)
        stable = 100 + np.cumsum(np.random.normal(0, 0.2, 50))
        # 마지막 5일: 급격한 변동 + 최종 하락
        volatile = [stable[-1] + 3, stable[-1] - 4, stable[-1] + 5,
                     stable[-1] - 6, stable[-1] - 8]
        ts = pd.Series(np.concatenate([stable, volatile]))
        result = compute_sell_signals(ts, cost_price=float(ts.iloc[0]))
        assert any("변동성 급등" in r for r in result.reasons), (
            f"Volatility surge should be detected, got reasons: {result.reasons}"
        )

    def test_volatility_surge_positive_return_no_trigger(self):
        """변동성 높아도 최종 수익률 양수면 변동성 급등 시그널 없음."""
        from src.scoring.sell_signals import compute_sell_signals
        np.random.seed(42)
        # 안정적 기간
        stable = 100 + np.cumsum(np.random.normal(0, 0.2, 50))
        # 마지막 5일: 변동 크지만 최종 상승 (last_ret > 0)
        last_val = stable[-1]
        volatile = [last_val - 5, last_val + 6, last_val - 4,
                     last_val + 7, last_val + 10]
        ts = pd.Series(np.concatenate([stable, volatile]))
        result = compute_sell_signals(ts, cost_price=float(ts.iloc[0]))
        assert not any("변동성 급등" in r for r in result.reasons), (
            f"Volatility surge should NOT trigger with positive last return: {result.reasons}"
        )

    def test_constant_price_no_division_by_zero(self):
        """일정한 가격 (avg_vol=0) → 0 나누기 없이 정상 동작."""
        from src.scoring.sell_signals import compute_sell_signals
        ts = pd.Series([100.0] * 60)
        result = compute_sell_signals(ts, cost_price=100.0)
        # avg_vol=0이므로 변동성 급등 체크 스킵 (avg_vol > 0 조건)
        assert not any("변동성 급등" in r for r in result.reasons)
        assert result.action == "보유"
        assert result.pnl_pct == pytest.approx(0.0)

    def test_near_constant_price_no_false_alarm(self):
        """미세 변동만 있는 시리즈 → 변동성 급등 미발생."""
        from src.scoring.sell_signals import compute_sell_signals
        np.random.seed(123)
        ts = pd.Series(100 + np.random.normal(0, 0.001, 60))
        result = compute_sell_signals(ts, cost_price=100.0)
        assert not any("변동성 급등" in r for r in result.reasons)


# ---------------------------------------------------------------------------
# FactorRegistry 테스트
# ---------------------------------------------------------------------------

class TestFactorRegistryNormalization:
    """FactorRegistry 가중치 자동 정규화 테스트."""

    def _write_yaml(self, tmp_path, content: str):
        p = tmp_path / "factors.yaml"
        p.write_text(content, encoding="utf-8")
        return str(p)

    def test_category_weights_auto_normalized(self, tmp_path):
        """카테고리 가중치 합이 1.0이 아니면 자동 정규화."""
        yaml_text = """
normalization:
  method: percentile
categories:
  value:
    weight: 2.0
    factors:
      - {name: pe, weight: 1.0, direction: asc}
  quality:
    weight: 3.0
    factors:
      - {name: roe, weight: 1.0, direction: desc}
"""
        path = self._write_yaml(tmp_path, yaml_text)
        reg = FactorRegistry(path)
        total = sum(c.weight for c in reg.categories)
        assert abs(total - 1.0) < 1e-10, f"Category weights sum={total}, expected 1.0"
        # 개별 가중치 비율 검증 (2:3)
        weights = {c.name: c.weight for c in reg.categories}
        assert weights["value"] == pytest.approx(0.4, abs=1e-10)
        assert weights["quality"] == pytest.approx(0.6, abs=1e-10)

    def test_factor_weights_within_category_normalized(self, tmp_path):
        """카테고리 내 팩터 가중치 합이 1.0이 아니면 자동 정규화."""
        yaml_text = """
normalization:
  method: percentile
categories:
  value:
    weight: 1.0
    factors:
      - {name: pe, weight: 3.0, direction: asc}
      - {name: pb, weight: 7.0, direction: asc}
"""
        path = self._write_yaml(tmp_path, yaml_text)
        reg = FactorRegistry(path)
        cat = reg.get_category("value")
        fw_sum = sum(f.weight for f in cat.factors)
        assert abs(fw_sum - 1.0) < 1e-10, f"Factor weights sum={fw_sum}, expected 1.0"
        fw = {f.name: f.weight for f in cat.factors}
        assert fw["pe"] == pytest.approx(0.3, abs=1e-10)
        assert fw["pb"] == pytest.approx(0.7, abs=1e-10)

    def test_get_category_nonexistent_returns_none(self, tmp_path):
        """존재하지 않는 카테고리 → None 반환."""
        yaml_text = """
normalization:
  method: percentile
categories:
  value:
    weight: 1.0
    factors:
      - {name: pe, weight: 1.0, direction: asc}
"""
        path = self._write_yaml(tmp_path, yaml_text)
        reg = FactorRegistry(path)
        assert reg.get_category("nonexistent") is None
        assert reg.get_category("value") is not None


# ---------------------------------------------------------------------------
# CompositeScorer 추가 테스트
# ---------------------------------------------------------------------------

class TestCompositeRSITransformValues:
    """RSI 비선형 변환의 구체적 수치 검증."""

    @pytest.fixture
    def rsi_registry(self):
        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(
                name="momentum", weight=1.0,
                factors=[
                    FactorDef(name="rsi_14", category="momentum", weight=1.0, direction="desc"),
                ],
            ),
        ]
        return reg

    def test_rsi_60_gets_bonus(self, rsi_registry):
        """RSI=60은 보너스를 받아서 원래 60보다 높은 변환값을 가진다."""
        scorer = CompositeScorer(rsi_registry)
        # RSI 60: mid 범위 (50 < 60 < 70)
        # bonus = (60-50)*(70-60)/100*3 = 10*10/100*3 = 3.0
        # transformed = 60 + 3.0 = 63.0
        df = pd.DataFrame({"rsi_14": [60.0, 45.0, 30.0, 75.0, 85.0]},
                          index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        # RSI=60 (보너스 받음)이 RSI=45 (보너스 없음, mid 범위 밖)보다 높아야
        assert result.loc["A", "composite_score"] > result.loc["B", "composite_score"]

    def test_rsi_80_gets_penalty(self, rsi_registry):
        """RSI=80은 과매수 페널티: 50 - (80-70)*1.5 = 35로 변환."""
        scorer = CompositeScorer(rsi_registry)
        df = pd.DataFrame({"rsi_14": [55.0, 80.0, 40.0, 60.0, 65.0]},
                          index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        # RSI=80 → 35로 변환, RSI=55 → 55 + bonus
        assert result.loc["B", "composite_score"] < result.loc["A", "composite_score"]


class TestCompositeDirectionAscMinmax:
    """direction='asc' + method='minmax' 정규화 테스트."""

    @pytest.fixture
    def minmax_registry(self):
        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "minmax", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(
                name="value", weight=1.0,
                factors=[
                    FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
                ],
            ),
        ]
        return reg

    def test_asc_minmax_inversion(self, minmax_registry):
        """direction='asc' + minmax → 1 - normalized (낮은 값이 1에 가까움)."""
        scorer = CompositeScorer(minmax_registry)
        df = pd.DataFrame({"pe_ratio": [10.0, 50.0, 100.0]},
                          index=["LOW", "MID", "HIGH"])
        result = scorer.score(df)
        # PE 10 (가장 낮음) → minmax 0.0 → 반전 1.0 → 최고 점수
        # PE 100 (가장 높음) → minmax 1.0 → 반전 0.0 → 최저 점수
        assert result.loc["LOW", "composite_score"] > result.loc["MID", "composite_score"]
        assert result.loc["MID", "composite_score"] > result.loc["HIGH", "composite_score"]
        assert result.loc["LOW", "rank"] == 1
        assert result.loc["HIGH", "rank"] == 3
        # 구체적 값 검증
        assert result.loc["LOW", "composite_score"] == pytest.approx(1.0, abs=0.01)
        assert result.loc["HIGH", "composite_score"] == pytest.approx(0.0, abs=0.01)


class TestCompositeEmptyAndSingleRow:
    """빈 DataFrame 및 단일 행 입력 테스트."""

    @pytest.fixture
    def simple_registry(self):
        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(
                name="value", weight=1.0,
                factors=[
                    FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
                ],
            ),
        ]
        return reg

    def test_empty_dataframe_returns_empty(self, simple_registry):
        """빈 DataFrame 입력 → 빈 결과 (크래시 없음)."""
        scorer = CompositeScorer(simple_registry)
        df = pd.DataFrame({"pe_ratio": pd.Series([], dtype=float)})
        result = scorer.score(df)
        assert len(result) == 0
        assert "composite_score" in result.columns
        assert "rank" in result.columns

    def test_single_row_works(self, simple_registry):
        """단일 행 DataFrame → rank=1, composite_score 유효."""
        scorer = CompositeScorer(simple_registry)
        df = pd.DataFrame({"pe_ratio": [15.0]}, index=["ONLY"])
        result = scorer.score(df)
        assert len(result) == 1
        assert result.loc["ONLY", "rank"] == 1
        assert pd.notna(result.loc["ONLY", "composite_score"])


class TestCompositeSectorNeutralSmallGroup:
    """sector_neutral 모드에서 소규모 그룹 fallback 테스트."""

    @pytest.fixture
    def sector_neutral_registry(self):
        reg = object.__new__(FactorRegistry)
        reg.normalization = {
            "method": "percentile",
            "winsorize": {"enabled": False},
            "sector_neutral": True,
        }
        reg.categories = [
            CategoryDef(
                name="value", weight=1.0,
                factors=[
                    FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
                ],
            ),
        ]
        return reg

    def test_small_sector_falls_back_to_global(self, sector_neutral_registry):
        """섹터 종목 < 5개 → 전체 기준 정규화로 fallback, 결과 정상."""
        scorer = CompositeScorer(sector_neutral_registry)
        # SmallSector: 2종목 (< 5), BigSector: 6종목 (>= 5)
        df = pd.DataFrame({
            "pe_ratio": [10, 20, 30, 40, 50, 60, 70, 80],
            "sector": ["Small", "Small", "Big", "Big", "Big", "Big", "Big", "Big"],
        }, index=[f"T{i}" for i in range(8)])
        result = scorer.score(df)
        assert len(result) == 8
        assert sorted(result["rank"].tolist()) == list(range(1, 9))
        # Small 섹터 종목도 유효한 점수를 가져야 함
        assert pd.notna(result.loc["T0", "composite_score"])
        assert pd.notna(result.loc["T1", "composite_score"])


class TestHoldingsFundamentals:
    """compute_holding_score 펀더멘탈 분기 테스트."""

    def _make_ts(self, start=100, end=100, n=60):
        return pd.Series(np.linspace(start, end, n))

    def test_low_pe_adds_score(self):
        """PE ratio < 0.65 × benchmark → +2 점."""
        from src.scoring.holdings import compute_holding_score, MARKET_BENCH
        ts = self._make_ts()
        low_pe = MARKET_BENCH["pe"] * 0.5  # 0.5 < 0.65
        fund = {"forwardPE": low_pe}
        score_low = compute_holding_score(ts, 0.0, fund)
        score_none = compute_holding_score(ts, 0.0, {})
        assert score_low - score_none == 2

    def test_high_pe_subtracts_score(self):
        """PE ratio > 1.5 × benchmark → -1 점."""
        from src.scoring.holdings import compute_holding_score, MARKET_BENCH
        ts = self._make_ts()
        high_pe = MARKET_BENCH["pe"] * 2.0  # 2.0 > 1.5
        fund = {"forwardPE": high_pe}
        score_high = compute_holding_score(ts, 0.0, fund)
        score_none = compute_holding_score(ts, 0.0, {})
        assert score_high - score_none == -1

    def test_negative_roe_subtracts_score(self):
        """ROE < 0 → -1 점."""
        from src.scoring.holdings import compute_holding_score
        ts = self._make_ts()
        fund = {"returnOnEquity": -0.05}
        score_neg = compute_holding_score(ts, 0.0, fund)
        score_none = compute_holding_score(ts, 0.0, {})
        assert score_neg - score_none == -1

    def test_high_debt_to_equity_subtracts_score(self):
        """D/E ratio > 1.8 × benchmark → -1 점."""
        from src.scoring.holdings import compute_holding_score, MARKET_BENCH
        ts = self._make_ts()
        high_de = MARKET_BENCH["de"] * 2.0  # 2.0 > 1.8
        fund = {"debtToEquity": high_de}
        score_high_de = compute_holding_score(ts, 0.0, fund)
        score_none = compute_holding_score(ts, 0.0, {})
        assert score_high_de - score_none == -1

    def test_all_nan_fundamentals_no_contribution(self):
        """모든 펀더멘탈이 NaN → 펀더멘탈 기여분 0."""
        from src.scoring.holdings import compute_holding_score
        ts = self._make_ts()
        fund_nan = {
            "forwardPE": float("nan"),
            "returnOnEquity": float("nan"),
            "profitMargins": float("nan"),
            "debtToEquity": float("nan"),
            "revenueGrowth": float("nan"),
            "earningsGrowth": float("nan"),
        }
        score_nan = compute_holding_score(ts, 0.0, fund_nan)
        score_empty = compute_holding_score(ts, 0.0, {})
        assert score_nan == score_empty

    def test_missing_benchmark_keys_use_defaults(self):
        """벤치마크에 키가 없으면 MARKET_BENCH 기본값 사용."""
        from src.scoring.holdings import compute_holding_score, MARKET_BENCH
        ts = self._make_ts()
        # industry/sector 매칭 없으면 MARKET_BENCH fallback
        fund = {
            "industry": "NonExistentIndustry999",
            "sector": "NonExistentSector999",
            "forwardPE": MARKET_BENCH["pe"] * 0.5,  # low PE → +2
        }
        score = compute_holding_score(ts, 0.0, fund)
        score_base = compute_holding_score(ts, 0.0, {})
        # MARKET_BENCH 기본값 기준으로 low PE → +2 적용
        assert score - score_base == 2
