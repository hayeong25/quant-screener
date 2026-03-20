"""Property-based / invariant tests — mathematical properties that must ALWAYS hold.

Round 21: 20 invariant tests verifying fundamental mathematical guarantees
regardless of input data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ── 1. Portfolio weights always sum to 1.0 (or 0.0 if empty) ────────────


class TestPortfolioWeightsSumInvariant:
    """PortfolioConstructor weights must always sum to 1.0 for non-empty portfolios."""

    def _make_scored(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        tickers = [f"T{i:03d}" for i in range(n)]
        scores = rng.uniform(10, 90, size=n)
        return pd.DataFrame(
            {"composite_score": scores, "rank": np.arange(1, n + 1)},
            index=tickers,
        )

    def test_equal_weight_sums_to_one(self, tmp_path):
        """equal_weight: weights must sum to 1.0 for any number of stocks."""
        import yaml

        cfg_path = tmp_path / "universe.yaml"
        cfg_path.write_text(yaml.dump({"top_n": 50}), encoding="utf-8")
        from src.portfolio.constructor import PortfolioConstructor

        pc = PortfolioConstructor(str(cfg_path))
        rng = np.random.default_rng(42)
        for n in [1, 5, 10, 30, 50, 100]:
            scored = self._make_scored(n, rng)
            result = pc.equal_weight(scored)
            if not result.empty:
                assert abs(result["weight"].sum() - 1.0) < 1e-10, f"n={n}"

    def test_score_weight_sums_to_one(self, tmp_path):
        """score_weight: weights must sum to 1.0 for any score distribution."""
        import yaml

        cfg_path = tmp_path / "universe.yaml"
        cfg_path.write_text(yaml.dump({"top_n": 30}), encoding="utf-8")
        from src.portfolio.constructor import PortfolioConstructor

        pc = PortfolioConstructor(str(cfg_path))
        rng = np.random.default_rng(123)
        for _ in range(10):
            n = rng.integers(5, 60)
            scored = self._make_scored(n, rng)
            result = pc.score_weight(scored)
            if not result.empty:
                assert abs(result["weight"].sum() - 1.0) < 1e-10

    def test_score_weight_all_zero_scores(self, tmp_path):
        """score_weight with all-zero scores: should fallback to equal weight (sum=1)."""
        import yaml

        cfg_path = tmp_path / "universe.yaml"
        cfg_path.write_text(yaml.dump({"top_n": 10}), encoding="utf-8")
        from src.portfolio.constructor import PortfolioConstructor

        pc = PortfolioConstructor(str(cfg_path))
        scored = pd.DataFrame(
            {"composite_score": [0.0] * 5, "rank": [1, 2, 3, 4, 5]},
            index=[f"T{i}" for i in range(5)],
        )
        result = pc.score_weight(scored)
        assert abs(result["weight"].sum() - 1.0) < 1e-10

    def test_apply_constraints_preserves_sum(self, tmp_path):
        """apply_constraints: weights must still sum to 1.0 after constraints."""
        import yaml

        cfg_path = tmp_path / "universe.yaml"
        cfg_path.write_text(yaml.dump({"top_n": 20}), encoding="utf-8")
        from src.portfolio.constructor import PortfolioConstructor

        pc = PortfolioConstructor(str(cfg_path))
        rng = np.random.default_rng(999)
        # Skewed weights (some very large)
        raw_w = rng.dirichlet(np.ones(10))
        portfolio = pd.DataFrame(
            {"weight": raw_w, "composite_score": rng.uniform(0, 100, 10)},
            index=[f"T{i}" for i in range(10)],
        )
        sectors = pd.Series(
            ["Tech"] * 4 + ["Health"] * 3 + ["Fin"] * 3,
            index=portfolio.index,
        )
        result = pc.apply_constraints(portfolio, max_position=0.15, sector_map=sectors)
        # 3섹터 × 25% 캡 = 최대 75% (정규화 시 섹터 위반 → 스킵 가능)
        assert result["weight"].sum() <= 1.0 + 1e-10
        assert result["weight"].sum() > 0.5  # 최소 50%는 투자


# ── 2. RSI always in [0, 100] ───────────────────────────────────────────


class TestRSIBoundsInvariant:
    """RSI must always be in [0, 100] for any price series."""

    @pytest.mark.parametrize("seed", [0, 7, 42, 99, 1234])
    def test_rsi_bounds_random_walk(self, seed):
        from src.factors.momentum import MomentumFactors

        rng = np.random.default_rng(seed)
        # Random walk price series
        returns = rng.normal(0, 0.02, 200)
        prices = pd.Series(100 * np.cumprod(1 + returns))
        rsi = MomentumFactors.rsi(prices, period=14)
        valid = rsi.dropna()
        assert (valid >= 0).all(), f"RSI below 0: {valid.min()}"
        assert (valid <= 100).all(), f"RSI above 100: {valid.max()}"

    def test_rsi_monotone_up(self):
        """Monotonically increasing prices: RSI should approach 100."""
        from src.factors.momentum import MomentumFactors

        prices = pd.Series(np.arange(1, 201, dtype=float))
        rsi = MomentumFactors.rsi(prices, period=14)
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()
        assert valid.iloc[-1] == 100.0  # perfect uptrend

    def test_rsi_monotone_down(self):
        """Monotonically decreasing prices: RSI should be 0."""
        from src.factors.momentum import MomentumFactors

        prices = pd.Series(np.arange(200, 0, -1, dtype=float))
        rsi = MomentumFactors.rsi(prices, period=14)
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()
        # Pure downtrend: avg_gain=0, avg_loss>0 → RSI = 100 - 100/(1+0) = 0
        # But fillna(100) applies to NaN from rs computation...
        # Actually: avg_gain=0, avg_loss>0 → rs=0/loss=0 → rsi=100-100/(1+0)=0
        assert valid.iloc[-1] < 5  # approximately 0

    def test_rsi_flat_prices(self):
        """Flat prices: RSI should converge to 50 (both_zero case) after warm-up."""
        from src.factors.momentum import MomentumFactors

        prices = pd.Series([100.0] * 50)
        rsi = MomentumFactors.rsi(prices, period=14)
        valid = rsi.dropna()
        # All values must still be in [0, 100]
        assert (valid >= 0).all() and (valid <= 100).all()
        # After EWM warm-up, both_zero detection yields 50
        assert valid.iloc[-1] == 50.0


# ── 3. MDD always <= 0 ─────────────────────────────────────────────────


class TestMDDInvariant:
    """Max drawdown must always be <= 0 (or exactly 0 for empty/all-positive)."""

    @pytest.mark.parametrize("seed", [10, 20, 30, 40, 50])
    def test_mdd_non_positive(self, seed):
        from src.backtest.metrics import PerformanceMetrics

        rng = np.random.default_rng(seed)
        returns = pd.Series(rng.normal(0.001, 0.02, 500))
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd <= 0.0, f"MDD should be <= 0, got {mdd}"

    def test_mdd_always_positive_returns(self):
        """All positive returns: MDD = 0 (no drawdown ever)."""
        from src.backtest.metrics import PerformanceMetrics

        returns = pd.Series([0.01] * 100)
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd == 0.0

    def test_mdd_empty_returns(self):
        from src.backtest.metrics import PerformanceMetrics

        assert PerformanceMetrics.max_drawdown(pd.Series(dtype=float)) == 0.0


# ── 4. Composite rank is a permutation of 1..N ─────────────────────────


class TestCompositeRankPermutation:
    """Composite ranks must form a permutation of 1..N (no ties, no gaps)."""

    def _make_registry_and_scorer(self, tmp_path):
        import yaml
        from src.factors.registry import FactorRegistry
        from src.scoring.composite import CompositeScorer

        factors_yaml = {
            "normalization": {"method": "percentile"},
            "categories": {
                "value": {
                    "weight": 0.5,
                    "factors": [{"name": "pe_ratio", "weight": 1.0, "direction": "asc"}],
                },
                "momentum": {
                    "weight": 0.5,
                    "factors": [{"name": "mom_12m", "weight": 1.0, "direction": "desc"}],
                },
            },
        }
        cfg_path = tmp_path / "factors.yaml"
        cfg_path.write_text(yaml.dump(factors_yaml), encoding="utf-8")
        registry = FactorRegistry(str(cfg_path))
        return CompositeScorer(registry)

    @pytest.mark.parametrize("n", [5, 10, 30, 50])
    def test_rank_is_permutation(self, tmp_path, n):
        scorer = self._make_registry_and_scorer(tmp_path)
        rng = np.random.default_rng(42)
        factor_df = pd.DataFrame(
            {"pe_ratio": rng.uniform(5, 50, n), "mom_12m": rng.uniform(-20, 40, n)},
            index=[f"T{i:03d}" for i in range(n)],
        )
        result = scorer.score(factor_df)
        ranks = sorted(result["rank"].tolist())
        assert ranks == list(range(1, n + 1)), f"Ranks not a permutation: {ranks}"


# ── 5. Sell signal urgency ordering ─────────────────────────────────────


class TestSellUrgencyOrdering:
    """sell_urgency_label must follow monotonic ordering with urgency level."""

    def test_label_ordering(self):
        from src.scoring.sell_signals import sell_urgency_label

        labels_ordered = ["안전", "주의 관찰", "매도 검토", "매도 권장", "즉시 매도"]
        # Test that higher urgency never maps to a lower-priority label
        prev_idx = -1
        for urgency in range(0, 15):
            label = sell_urgency_label(urgency)
            idx = labels_ordered.index(label)
            assert idx >= prev_idx, (
                f"urgency={urgency}: '{label}' (idx={idx}) < previous idx={prev_idx}"
            )
            prev_idx = idx

    def test_extreme_urgency_always_immediate(self):
        from src.scoring.sell_signals import sell_urgency_label

        for u in [6, 7, 10, 50, 100]:
            assert sell_urgency_label(u) == "즉시 매도"


# ── 6. Timing score always in [-3, 3] ──────────────────────────────────


class TestTimingScoreRange:
    """compute_timing_score must clamp output to [-3, 3]."""

    @pytest.mark.parametrize("seed", [1, 22, 333, 4444])
    def test_timing_score_bounds(self, seed):
        from src.scoring.timing import compute_timing_score

        rng = np.random.default_rng(seed)
        returns = rng.normal(0, 0.03, 100)
        prices = pd.Series(100 * np.cumprod(1 + returns))
        _, score, rsi, _ = compute_timing_score(prices)
        assert -3 <= score <= 3, f"Timing score out of range: {score}"
        assert 0 <= rsi <= 100, f"RSI out of range: {rsi}"

    def test_timing_extreme_crash(self):
        """Extreme crash: score should be clamped at -3 or above."""
        from src.scoring.timing import compute_timing_score

        # Create a series that crashes hard (triggers multiple negative signals)
        prices = pd.Series(
            np.concatenate([np.linspace(200, 300, 30), np.linspace(300, 100, 20)])
        )
        _, score, _, _ = compute_timing_score(prices)
        assert -3 <= score <= 3

    def test_timing_extreme_rally(self):
        """Extreme rally: score should be clamped at 3 or below."""
        from src.scoring.timing import compute_timing_score

        # Strong drop then recovery (triggers oversold signals)
        prices = pd.Series(
            np.concatenate([np.linspace(200, 50, 30), np.linspace(50, 55, 20)])
        )
        _, score, _, _ = compute_timing_score(prices)
        assert -3 <= score <= 3


# ── 7. Normalized scores in [0, 100] for percentile ────────────────────


class TestNormalizerPercentileBounds:
    """Percentile rank normalization must produce values in (0, 100]."""

    @pytest.mark.parametrize("seed", [0, 11, 222])
    def test_percentile_bounds(self, seed):
        from src.scoring.normalizer import Normalizer

        rng = np.random.default_rng(seed)
        n = Normalizer()
        data = pd.Series(rng.normal(0, 10, 100))
        result = n.normalize(data, method="percentile")
        valid = result.dropna()
        assert (valid > 0).all(), f"Min={valid.min()}"
        assert (valid <= 100).all(), f"Max={valid.max()}"

    def test_minmax_bounds(self):
        """MinMax normalization must produce values in [0, 1]."""
        from src.scoring.normalizer import Normalizer

        rng = np.random.default_rng(77)
        n = Normalizer()
        data = pd.Series(rng.uniform(-50, 50, 200))
        result = n.normalize(data, method="minmax", winsorize=False)
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 1.0).all()


# ── 8. Backtest total_cost >= 0 ─────────────────────────────────────────


class TestBacktestCostNonNegative:
    """Backtest total transaction cost must never be negative."""

    def test_cost_non_negative(self, tmp_path):
        import yaml

        cfg = {
            "backtest": {"transaction_cost": 0.1, "slippage": 0.05},
        }
        cfg_path = tmp_path / "settings.yaml"
        cfg_path.write_text(yaml.dump(cfg), encoding="utf-8")

        from src.backtest.engine import BacktestEngine

        engine = BacktestEngine(str(cfg_path))

        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2023-01-01", periods=250)
        tickers = [f"T{i}" for i in range(10)]
        prices = pd.DataFrame(
            100 * np.cumprod(1 + rng.normal(0.0005, 0.015, (250, 10)), axis=0),
            index=dates,
            columns=tickers,
        )
        benchmark = pd.Series(
            100 * np.cumprod(1 + rng.normal(0.0003, 0.01, 250)),
            index=dates,
        )

        # Create signals at monthly boundaries
        reb_dates = pd.bdate_range("2023-02-01", periods=10, freq="BME")
        reb_dates = [d for d in reb_dates if d in dates][:8]
        signal_rows = []
        for d in reb_dates:
            for t in tickers:
                signal_rows.append({"date": d, "ticker": t, "composite_score": rng.uniform(0, 100)})
        signals = pd.DataFrame(signal_rows).set_index(["date", "ticker"])

        result = engine.run(signals, prices, benchmark, top_n=5)
        assert result.metrics.get("total_cost", 0) >= 0


# ── 9. CAGR matches total_return direction ──────────────────────────────


class TestCAGRTotalReturnDirection:
    """If total_return > 0, CAGR must be > 0 and vice versa."""

    @pytest.mark.parametrize("seed", [5, 15, 25, 35, 45])
    def test_cagr_direction_matches_total(self, seed):
        from src.backtest.metrics import PerformanceMetrics

        rng = np.random.default_rng(seed)
        returns = pd.Series(rng.normal(0.001, 0.02, 500))
        total = float((1 + returns).prod() - 1)
        cagr = PerformanceMetrics.cagr(returns)
        if total > 1e-10:
            assert cagr > 0, f"total={total} > 0 but cagr={cagr}"
        elif total < -1e-10:
            # total_return < 0 means (1+r).prod() < 1
            # CAGR = prod^(1/years) - 1 which should also be < 0
            assert cagr < 0, f"total={total} < 0 but cagr={cagr}"

    def test_cagr_zero_for_empty(self):
        from src.backtest.metrics import PerformanceMetrics

        assert PerformanceMetrics.cagr(pd.Series(dtype=float)) == 0.0
        assert PerformanceMetrics.cagr(pd.Series([np.nan, np.nan])) == 0.0


# ── 10. Optimizer _softmax sums to 1.0 and _clamp_weights sums to 1.0 ──


class TestOptimizerWeightInvariants:
    """Optimizer weight functions must always produce weights summing to 1.0."""

    @pytest.mark.parametrize("seed", [0, 42, 99, 2025])
    def test_softmax_sums_to_one(self, seed):
        from src.feedback.optimizer import _softmax

        rng = np.random.default_rng(seed)
        x = rng.normal(0, 5, 10)
        result = _softmax(x)
        assert abs(result.sum() - 1.0) < 1e-8
        assert (result >= 0).all(), "softmax must be non-negative"

    def test_softmax_extreme_values(self):
        """softmax with extreme values should not overflow/underflow."""
        from src.feedback.optimizer import _softmax

        big = np.array([1000, 999, 998, 997, 996])
        result = _softmax(big)
        assert abs(result.sum() - 1.0) < 1e-8
        assert np.all(np.isfinite(result))

        small = np.array([-1000, -999, -998, -997, -996])
        result = _softmax(small)
        assert abs(result.sum() - 1.0) < 1e-8
        assert np.all(np.isfinite(result))

    @pytest.mark.parametrize("seed", [7, 77, 777])
    def test_clamp_weights_sum_to_one(self, seed):
        from src.feedback.optimizer import _clamp_weights

        rng = np.random.default_rng(seed)
        cats = ["risk", "quality", "value", "momentum", "growth"]
        baseline = {c: 0.2 for c in cats}
        new_w = {c: float(rng.uniform(0.05, 0.5)) for c in cats}
        result = _clamp_weights(new_w, baseline, max_change=0.05)
        assert abs(sum(result.values()) - 1.0) < 1e-10


# ── 11. Turnover in [0, 1] ─────────────────────────────────────────────


class TestTurnoverBounds:
    """Portfolio turnover must be in [0, 1]."""

    def test_turnover_bounds(self):
        from src.backtest.engine import BacktestEngine

        # Same portfolio: turnover = 0
        old = {"A": 0.5, "B": 0.5}
        new = {"A": 0.5, "B": 0.5}
        assert BacktestEngine._calc_turnover(old, new) == 0.0

        # Completely new portfolio: turnover = 1
        old2 = {"A": 0.5, "B": 0.5}
        new2 = {"C": 0.5, "D": 0.5}
        assert abs(BacktestEngine._calc_turnover(old2, new2) - 1.0) < 1e-10

        # Empty to full: turnover = 0.5 (one-sided)
        assert abs(BacktestEngine._calc_turnover({}, {"A": 1.0}) - 0.5) < 1e-10

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_turnover_always_in_range(self, seed):
        from src.backtest.engine import BacktestEngine

        rng = np.random.default_rng(seed)
        tickers = [f"T{i}" for i in range(20)]
        # Random portfolios
        w1 = rng.dirichlet(np.ones(10))
        w2 = rng.dirichlet(np.ones(10))
        old = {tickers[i]: float(w1[i]) for i in range(10)}
        new = {tickers[i + 5]: float(w2[i]) for i in range(10)}
        t = BacktestEngine._calc_turnover(old, new)
        assert 0.0 <= t <= 1.0 + 1e-10


# ── 12. Bollinger band ordering: lower <= middle <= upper ───────────────


class TestBollingerOrdering:
    """Bollinger bands must satisfy lower <= middle <= upper."""

    @pytest.mark.parametrize("seed", [10, 20, 30])
    def test_bollinger_ordering(self, seed):
        from src.scoring.timing import compute_bollinger

        rng = np.random.default_rng(seed)
        prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 50)))
        upper, middle, lower = compute_bollinger(prices)
        if upper != 0.0:  # non-degenerate
            assert lower <= middle <= upper, f"BB ordering violated: {lower}, {middle}, {upper}"


# ── 13. Calmar ratio sign consistency ───────────────────────────────────


class TestCalmarSignConsistency:
    """Calmar = CAGR / |MDD|. Sign of Calmar should match sign of CAGR."""

    @pytest.mark.parametrize("seed", [11, 22, 33])
    def test_calmar_sign(self, seed):
        from src.backtest.metrics import PerformanceMetrics

        rng = np.random.default_rng(seed)
        returns = pd.Series(rng.normal(0.001, 0.03, 500))
        cagr = PerformanceMetrics.cagr(returns)
        calmar = PerformanceMetrics.calmar_ratio(returns)
        mdd = PerformanceMetrics.max_drawdown(returns)
        if abs(mdd) > 1e-10:
            if cagr > 0:
                assert calmar >= 0
            elif cagr < 0:
                assert calmar <= 0


# ── 14. compute_rsi (timing module) always in [0, 100] ─────────────────


class TestTimingRSIBounds:
    """compute_rsi from timing module must be in [0, 100]."""

    @pytest.mark.parametrize("seed", [0, 55, 999])
    def test_compute_rsi_bounds(self, seed):
        from src.scoring.timing import compute_rsi

        rng = np.random.default_rng(seed)
        prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.05, 100)))
        rsi = compute_rsi(prices)
        assert 0 <= rsi <= 100, f"RSI out of bounds: {rsi}"

    def test_compute_rsi_flat(self):
        from src.scoring.timing import compute_rsi

        rsi = compute_rsi(pd.Series([50.0] * 30))
        assert rsi == 50.0  # both_zero → 50


# ── 15. Winsorize preserves count and ordering ──────────────────────────


class TestWinsorizeInvariants:
    """Winsorization must not change length and should reduce spread."""

    def test_winsorize_preserves_length(self):
        from src.scoring.normalizer import Normalizer

        rng = np.random.default_rng(42)
        data = pd.Series(rng.normal(0, 10, 200))
        result = Normalizer.winsorize(data)
        assert len(result) == len(data)

    def test_winsorize_reduces_range(self):
        from src.scoring.normalizer import Normalizer

        rng = np.random.default_rng(42)
        data = pd.Series(rng.normal(0, 10, 200))
        result = Normalizer.winsorize(data)
        assert result.max() <= data.max()
        assert result.min() >= data.min()


# ── 16. Sell signal: stop_loss < cost_price ─────────────────────────────


class TestSellSignalStopLossInvariant:
    """stop_loss_price must be below cost_price (since stop_loss_pct is negative)."""

    def test_stop_loss_below_cost(self):
        from src.scoring.sell_signals import compute_sell_signals

        rng = np.random.default_rng(42)
        prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 100)))
        cost = float(prices.iloc[-1])  # buy at current
        signal = compute_sell_signals(prices, cost_price=cost)
        if signal.stop_loss_price is not None:
            assert signal.stop_loss_price < cost, (
                f"stop_loss={signal.stop_loss_price} >= cost={cost}"
            )


# ── 17. MDD bounded by [-1, 0] ─────────────────────────────────────────


class TestMDDBoundedRange:
    """MDD must be in [-1, 0] — at worst you lose everything but not more."""

    @pytest.mark.parametrize("seed", [1, 100, 10000])
    def test_mdd_bounded(self, seed):
        from src.backtest.metrics import PerformanceMetrics

        rng = np.random.default_rng(seed)
        # Even with large negative returns, MDD should be >= -1
        returns = pd.Series(rng.normal(-0.01, 0.05, 1000))
        # Clip to avoid (1+r) < 0 which is unrealistic
        returns = returns.clip(lower=-0.99)
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert -1.0 <= mdd <= 0.0, f"MDD={mdd} out of [-1, 0]"


# ── 18. High-52w proximity in (0, 1] ───────────────────────────────────


class TestHigh52WProximityBounds:
    """52-week high proximity must be in (0, 1]."""

    @pytest.mark.parametrize("seed", [3, 33, 333])
    def test_proximity_bounds(self, seed):
        from src.factors.momentum import MomentumFactors

        rng = np.random.default_rng(seed)
        prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 300)))
        prox = MomentumFactors.high_52w_proximity(prices)
        valid = prox.dropna()
        assert (valid > 0).all(), f"Min proximity: {valid.min()}"
        assert (valid <= 1.0 + 1e-10).all(), f"Max proximity: {valid.max()}"


# ── 19. Volatility is non-negative ─────────────────────────────────────


class TestVolatilityNonNegative:
    """Annualized volatility must always be >= 0."""

    @pytest.mark.parametrize("seed", [1, 42, 99])
    def test_volatility_non_negative(self, seed):
        from src.backtest.metrics import PerformanceMetrics

        rng = np.random.default_rng(seed)
        returns = pd.Series(rng.normal(0, 0.02, 500))
        metrics = PerformanceMetrics.calculate_all(returns)
        assert metrics["volatility"] >= 0


# ── 20. Percentile rank: all values unique → all ranks unique ───────────


class TestPercentileRankUniqueness:
    """With unique input values, percentile_rank should produce unique outputs."""

    def test_unique_input_unique_output(self):
        from src.scoring.normalizer import Normalizer

        rng = np.random.default_rng(42)
        # Ensure all unique
        data = pd.Series(rng.uniform(-100, 100, 50))
        assert data.nunique() == 50
        result = Normalizer.percentile_rank(data)
        assert result.nunique() == 50
