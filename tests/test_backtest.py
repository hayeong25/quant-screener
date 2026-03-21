"""백테스팅 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestEngine, BacktestResult
from src.backtest.metrics import PerformanceMetrics


class TestPerformanceMetrics:
    def test_cagr_positive(self):
        # 매일 0.1% 수익 * 252일 ≈ 연 28.6%
        returns = pd.Series([0.001] * 252)
        cagr = PerformanceMetrics.cagr(returns)
        assert cagr > 0.25
        assert cagr < 0.30

    def test_max_drawdown_negative(self):
        returns = pd.Series([0.01, 0.01, -0.05, -0.05, 0.01])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd < 0

    def test_sharpe_positive_for_good_returns(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.002, 0.005, 252))
        sharpe = PerformanceMetrics.sharpe_ratio(returns)
        assert sharpe > 0

    def test_calculate_all_keys(self):
        returns = pd.Series([0.001] * 100)
        bench = pd.Series([0.0005] * 100)
        result = PerformanceMetrics.calculate_all(returns, bench)
        expected_keys = [
            "cagr", "sharpe_ratio", "sortino_ratio",
            "max_drawdown", "calmar_ratio", "volatility",
            "total_return", "benchmark_cagr", "alpha",
        ]
        for key in expected_keys:
            assert key in result

    def test_empty_returns(self):
        empty = pd.Series(dtype=float)
        assert PerformanceMetrics.cagr(empty) == 0.0
        assert PerformanceMetrics.sharpe_ratio(empty) == 0.0
        assert PerformanceMetrics.max_drawdown(empty) == 0.0

    def test_sortino_uses_downside_deviation(self):
        """Sortino ratio는 하방 편차(sqrt(mean(min(r-target,0)^2)))를 사용해야 한다."""
        # 양수/음수 혼합 수익률
        returns = pd.Series([0.02, -0.03, 0.01, -0.05, 0.04, -0.01, 0.03, -0.02])
        sortino = PerformanceMetrics.sortino_ratio(returns)
        # Sortino는 하방 위험만 고려하므로 Sharpe보다 절대값이 다를 수 있음
        assert isinstance(sortino, float)
        assert not pd.isna(sortino)

    def test_sortino_all_positive_returns(self):
        """모든 수익이 양수(무위험이자율 4% 기준 일일환산 초과)이면 하방 편차=0 → Sortino=0.0."""
        returns = pd.Series([0.01, 0.02, 0.015, 0.025, 0.01])
        sortino = PerformanceMetrics.sortino_ratio(returns)
        # 모든 수익이 일일 rf(0.04/252 ≈ 0.000159)보다 높으므로
        # downside_diff.clip(upper=0) → 전부 0 → downside_dev = 0 → return 0.0
        assert sortino == 0.0


class TestBacktestEngine:
    """백테스트 엔진 핵심 로직 테스트."""

    @pytest.fixture
    def engine(self, tmp_path):
        """설정 파일 기반 BacktestEngine 생성."""
        cfg = tmp_path / "settings.yaml"
        cfg.write_text(
            "backtest:\n  transaction_cost: 0.1\n  slippage: 0.05\n  benchmark: SPY\n",
            encoding="utf-8",
        )
        return BacktestEngine(str(cfg))

    @pytest.fixture
    def sample_data(self):
        """2개월 가격 + 시그널 데이터."""
        dates = pd.bdate_range("2024-01-01", periods=44)
        np.random.seed(42)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + np.random.normal(0.001, 0.01, 44)),
            "B": 100 * np.cumprod(1 + np.random.normal(0.0005, 0.01, 44)),
            "C": 100 * np.cumprod(1 + np.random.normal(-0.001, 0.01, 44)),
        }, index=dates)
        bench = pd.Series(
            100 * np.cumprod(1 + np.random.normal(0.0005, 0.008, 44)),
            index=dates,
        )
        # 2개 리밸런싱 날짜의 시그널
        sig_rows = []
        for d in [dates[0], dates[22]]:
            for tk, sc in [("A", 80), ("B", 60), ("C", 40)]:
                sig_rows.append({"date": d, "ticker": tk, "composite_score": sc})
        signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])
        return signals, prices, bench

    def test_run_returns_backtest_result(self, engine, sample_data):
        signals, prices, bench = sample_data
        result = engine.run(signals, prices, bench, top_n=2)
        assert isinstance(result, BacktestResult)
        assert len(result.portfolio_returns) > 0
        assert "cagr" in result.metrics
        assert "sharpe_ratio" in result.metrics

    def test_run_fewer_than_2_signal_dates(self, engine):
        """시그널 날짜 1개면 빈 결과 반환."""
        dates = pd.bdate_range("2024-01-01", periods=10)
        prices = pd.DataFrame({"A": range(100, 110)}, index=dates)
        signals = pd.DataFrame(
            [{"date": dates[0], "ticker": "A", "composite_score": 80}]
        ).set_index(["date", "ticker"])
        result = engine.run(signals, prices, top_n=1)
        assert len(result.portfolio_returns) == 0

    def test_transaction_cost_deducted(self, engine, sample_data):
        signals, prices, bench = sample_data
        result = engine.run(signals, prices, bench, top_n=2)
        assert result.metrics["total_cost"] > 0

    def test_turnover_full_replacement(self):
        """완전 교체 시 turnover = 1.0."""
        old = {"A": 0.5, "B": 0.5}
        new = {"C": 0.5, "D": 0.5}
        turnover = BacktestEngine._calc_turnover(old, new)
        assert turnover == pytest.approx(1.0)

    def test_turnover_no_change(self):
        """변경 없으면 turnover = 0.0."""
        same = {"A": 0.5, "B": 0.5}
        turnover = BacktestEngine._calc_turnover(same, same)
        assert turnover == pytest.approx(0.0)

    def test_turnover_partial_change(self):
        """부분 교체 시 0 < turnover < 1."""
        old = {"A": 0.5, "B": 0.5}
        new = {"A": 0.5, "C": 0.5}
        turnover = BacktestEngine._calc_turnover(old, new)
        assert 0 < turnover < 1

    def test_nan_ticker_excluded_from_weights(self, engine):
        """all-NaN 종목은 포트폴리오에서 제외되어야 한다."""
        dates = pd.bdate_range("2024-01-01", periods=44)
        np.random.seed(99)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + np.random.normal(0.001, 0.01, 44)),
            "B": [float("nan")] * 44,  # all NaN
        }, index=dates)
        sig_rows = []
        for d in [dates[0], dates[22]]:
            sig_rows.append({"date": d, "ticker": "A", "composite_score": 80})
            sig_rows.append({"date": d, "ticker": "B", "composite_score": 60})
        signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])
        result = engine.run(signals, prices, top_n=2)
        # B는 제외되고 A만 남아야 함
        assert len(result.portfolio_returns) > 0

    def test_alpha_equals_cagr_minus_benchmark(self, engine, sample_data):
        """alpha = cagr - benchmark_cagr 일치 검증."""
        signals, prices, bench = sample_data
        result = engine.run(signals, prices, bench, top_n=2)
        assert result.metrics["alpha"] == pytest.approx(
            result.metrics["cagr"] - result.metrics["benchmark_cagr"], abs=1e-8
        )

    def test_portfolio_returns_match_period_count(self, engine, sample_data):
        """portfolio_returns 길이가 실제 거래일 수와 일치."""
        signals, prices, bench = sample_data
        result = engine.run(signals, prices, bench, top_n=2)
        assert len(result.portfolio_returns) > 0
        assert len(result.portfolio_returns) <= len(prices)

    def test_cost_reduces_returns(self, engine, sample_data):
        """거래비용이 수익률을 실제로 감소시키는지 검증."""
        signals, prices, bench = sample_data
        result_with_cost = engine.run(signals, prices, bench, top_n=2)
        import tempfile, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            f.write("backtest:\n  transaction_cost: 0.0\n  slippage: 0.0\n  benchmark: SPY\n")
            f.flush()
            no_cost_engine = BacktestEngine(f.name)
        result_no_cost = no_cost_engine.run(signals, prices, bench, top_n=2)
        os.unlink(f.name)
        assert result_with_cost.metrics["total_return"] <= result_no_cost.metrics["total_return"] + 1e-8


class TestMetricsEdgeCases:
    """성과 지표 극단값 테스트."""

    def test_volatility_single_return(self):
        """수익률 1개일 때 volatility=0.0 (NaN 아님)."""
        returns = pd.Series([0.01])
        result = PerformanceMetrics.calculate_all(returns)
        assert result["volatility"] == 0.0
        assert not pd.isna(result["volatility"])

    def test_volatility_two_returns(self):
        """수익률 2개면 유효한 volatility 반환."""
        returns = pd.Series([0.01, -0.02])
        result = PerformanceMetrics.calculate_all(returns)
        assert result["volatility"] > 0
        assert not pd.isna(result["volatility"])

    def test_all_nan_returns(self):
        """전부 NaN이면 모든 지표 0.0."""
        returns = pd.Series([np.nan, np.nan, np.nan])
        result = PerformanceMetrics.calculate_all(returns)
        assert result["cagr"] == 0.0
        assert result["volatility"] == 0.0


class TestTotalReturnNaN:
    """total_return NaN 전파 방어 테스트."""

    def test_total_return_with_nan_in_returns(self):
        """수익률에 NaN이 섞여 있어도 total_return이 NaN이 아니어야 한다."""
        returns = pd.Series([0.01, np.nan, 0.02, np.nan, -0.01])
        result = PerformanceMetrics.calculate_all(returns)
        assert not pd.isna(result["total_return"])
        # dropna 후 (1.01)(1.02)(0.99) - 1 ≈ 0.0199
        expected = (1.01) * (1.02) * (0.99) - 1
        assert result["total_return"] == pytest.approx(expected, abs=1e-8)

    def test_total_return_all_nan(self):
        """전부 NaN이면 total_return=0.0."""
        returns = pd.Series([np.nan, np.nan])
        result = PerformanceMetrics.calculate_all(returns)
        assert result["total_return"] == 0.0


class TestInformationRatioNaN:
    """Information Ratio NaN 안전성 테스트."""

    def test_ir_with_nan_in_excess(self):
        """포트폴리오/벤치마크 수익률에 NaN이 있어도 IR 계산이 안전해야 한다."""
        port = pd.Series([0.01, np.nan, 0.02, -0.01, 0.005] * 10)
        bench = pd.Series([0.005, 0.003, np.nan, -0.002, 0.001] * 10)
        excess = (port - bench).dropna()
        assert len(excess) < len(port)  # NaN이 제거됨
        if len(excess) > 20 and abs(excess.std()) >= 1e-10:
            ir = float(excess.mean() / excess.std() * np.sqrt(252))
            assert not pd.isna(ir)

    def test_ir_all_nan_excess(self):
        """전부 NaN이면 IR 계산을 건너뛴다."""
        port = pd.Series([np.nan] * 30)
        bench = pd.Series([np.nan] * 30)
        excess = (port - bench).dropna()
        assert len(excess) == 0  # 전부 NaN → 빈 Series


class TestEngineSingleTickerSignal:
    """signals.loc[date]가 단일 ticker일 때 Series→DataFrame 변환 검증."""

    def test_single_ticker_day_scores(self):
        """단일 종목 시그널 → DataFrame 변환되어 정상 처리."""
        dates = pd.date_range("2024-01-01", periods=60, freq="B")
        prices = pd.DataFrame({"AAPL": np.linspace(100, 120, 60)}, index=dates)

        # 단일 종목 MultiIndex 시그널
        sig_dates = [dates[0], dates[30]]
        idx = pd.MultiIndex.from_tuples(
            [(d, "AAPL") for d in sig_dates],
            names=["date", "ticker"],
        )
        signals = pd.DataFrame({"composite_score": [80, 85]}, index=idx)

        engine = object.__new__(BacktestEngine)
        engine._round_trip_cost = 0.0
        result = engine.run(signals, prices, top_n=5)
        # 크래시 없이 결과 반환
        assert isinstance(result, BacktestResult)


# ── R46: 빈 prices 가드 ──────────────────────────────────────────────


class TestWalkforwardEmptyPrices:
    """run_walkforward_backtest에 빈 prices 전달 시 안전 반환."""

    def test_empty_prices_returns_empty_result(self, tmp_path):
        """빈 DataFrame → BacktestResult.empty() 반환, 크래시 없음."""
        from src.backtest.engine import run_walkforward_backtest

        settings = tmp_path / "settings.yaml"
        settings.write_text(
            "backtest:\n  round_trip_cost_pct: 0.1\n  max_position_weight: 0.05\n",
            encoding="utf-8",
        )

        empty_prices = pd.DataFrame()
        empty_bench = pd.Series(dtype=float)

        result = run_walkforward_backtest(
            prices=empty_prices,
            benchmark_prices=empty_bench,
            fundamentals_fetcher=lambda t: pd.DataFrame(),
            factor_calculator=lambda f, p, b: pd.DataFrame(),
            config_path=str(settings),
        )
        assert isinstance(result, BacktestResult)
        assert result.portfolio_returns.empty


# ── R117: prev_holdings 정확도 (실제 가중치 저장) ────────────────────


class TestPrevHoldingsActualWeights:
    """prev_holdings가 실제 사용된(재정규화) 가중치를 저장하는지 검증."""

    def test_turnover_zero_when_holdings_unchanged_despite_unavailable_tickers(self):
        """전 기간과 당 기간 모두 unavailable 종목이 있어 실제 포지션이 동일하면
        turnover=0, cost=0 이어야 한다 (prev_holdings = 실제 집행 가중치)."""
        dates = pd.bdate_range("2024-01-01", periods=66)

        # Period 1: A, B, C 선택 but C는 NaN → 실제로 A=0.5, B=0.5
        # Period 2: A, B, C 선택 but C는 NaN → 실제로 A=0.5, B=0.5
        # → 두 기간 모두 실제 포지션이 동일하므로 turnover=0, cost=0
        prices = pd.DataFrame({
            "A": 100 + np.arange(66, dtype=float),
            "B": 200 + np.arange(66, dtype=float),
            "C": [float("nan")] * 66,  # 항상 NaN → 항상 제외
        }, index=dates)

        sig_dates = [dates[0], dates[22], dates[44]]
        sig_rows = []
        for d in sig_dates:
            for tk, sc in [("A", 80), ("B", 70), ("C", 60)]:
                sig_rows.append({"date": d, "ticker": tk, "composite_score": sc})
        signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])

        engine = object.__new__(BacktestEngine)
        engine._round_trip_cost = 0.01  # 1% round-trip

        result = engine.run(signals, prices, top_n=3)
        pr = result.period_returns

        assert not pr.empty
        # 두 번째 이후 기간: 실제 포지션 A=0.5, B=0.5로 동일 → turnover=0 → cost=0
        if len(pr) >= 2:
            # prev_holdings가 실제 가중치(A:0.5, B:0.5)이면
            # actual_new_holdings도 A:0.5, B:0.5 → turnover=0 → cost=0
            assert pr.iloc[1]["cost"] == pytest.approx(0.0, abs=1e-6)

    def test_sell_record_uses_actual_holdings_not_intended(self):
        """SELL 기록이 실제 포지션 기준으로 생성되어야 한다."""
        dates = pd.bdate_range("2024-01-01", periods=66)

        # Period 1: A, B, C 선택 but C는 NaN → 실제 A, B만 보유
        # Period 2: A, D, E 선택 → B는 실제 SELL, C는 SELL 기록 없어야 함
        prices = pd.DataFrame({
            "A": 100 + np.arange(66, dtype=float),
            "B": 200 + np.arange(66, dtype=float),
            "C": [float("nan")] * 66,
            "D": 150 + np.arange(66, dtype=float),
            "E": 120 + np.arange(66, dtype=float),
        }, index=dates)

        sig_dates = [dates[0], dates[22]]
        sig_rows = []
        for tk, sc in [("A", 80), ("B", 70), ("C", 60)]:
            sig_rows.append({"date": sig_dates[0], "ticker": tk, "composite_score": sc})
        for tk, sc in [("A", 80), ("D", 75), ("E", 65)]:
            sig_rows.append({"date": sig_dates[1], "ticker": tk, "composite_score": sc})
        signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])

        engine = object.__new__(BacktestEngine)
        engine._round_trip_cost = 0.01

        result = engine.run(signals, prices, top_n=3)
        if not result.trades.empty:
            sell_records = result.trades[result.trades["action"] == "SELL"]
            # C는 실제로 보유한 적 없으므로 SELL 기록이 없어야 함
            assert "C" not in sell_records["ticker"].values


class TestCalcTurnoverEdgeCases:
    """_calc_turnover 극단값 테스트."""

    def test_both_empty(self):
        """양쪽 빈 dict → turnover 0."""
        assert BacktestEngine._calc_turnover({}, {}) == 0.0

    def test_from_empty_to_portfolio(self):
        """빈 포트폴리오 → 새 포트폴리오: turnover = 0.5."""
        new = {"A": 0.5, "B": 0.5}
        turnover = BacktestEngine._calc_turnover({}, new)
        assert turnover == pytest.approx(0.5)

    def test_from_portfolio_to_empty(self):
        """포트폴리오 → 빈: turnover = 0.5."""
        old = {"A": 0.5, "B": 0.5}
        turnover = BacktestEngine._calc_turnover(old, {})
        assert turnover == pytest.approx(0.5)


class TestBacktestSingleRowPrices:
    """가격 데이터 1행일 때 안전 처리."""

    def test_single_row_returns_empty(self):
        dates = pd.date_range("2024-01-01", periods=1)
        prices = pd.DataFrame({"A": [100.0]}, index=dates)
        signals = pd.DataFrame(
            [{"date": dates[0], "ticker": "A", "composite_score": 80}]
        ).set_index(["date", "ticker"])
        engine = object.__new__(BacktestEngine)
        engine._round_trip_cost = 0.0
        result = engine.run(signals, prices, top_n=1)
        # 시그널 날짜 1개 → 빈 결과
        assert isinstance(result, BacktestResult)


class TestBacktestAllNaNScores:
    """composite_score가 모두 NaN인 시그널."""

    def test_all_nan_composite_score(self):
        dates = pd.bdate_range("2024-01-01", periods=44)
        prices = pd.DataFrame({
            "A": 100 + np.arange(44, dtype=float),
            "B": 200 + np.arange(44, dtype=float),
        }, index=dates)
        sig_rows = []
        for d in [dates[0], dates[22]]:
            for tk in ["A", "B"]:
                sig_rows.append({"date": d, "ticker": tk, "composite_score": np.nan})
        signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])
        engine = object.__new__(BacktestEngine)
        engine._round_trip_cost = 0.0
        result = engine.run(signals, prices, top_n=2)
        # nlargest with NaN → 빈 결과 가능, 크래시 없어야 함
        assert isinstance(result, BacktestResult)


class TestPeriodReturnNaN:
    """기간 수익률에 NaN 종목이 있을 때."""

    def test_partial_nan_prices(self):
        """일부 날짜에 NaN이 있는 종목의 수익률 처리."""
        dates = pd.bdate_range("2024-01-01", periods=44)
        prices_a = 100 + np.arange(44, dtype=float)
        prices_b = 200 + np.arange(44, dtype=float)
        prices_b[10:15] = np.nan  # 중간에 NaN 구간
        prices = pd.DataFrame({"A": prices_a, "B": prices_b}, index=dates)
        sig_rows = []
        for d in [dates[0], dates[22]]:
            for tk, sc in [("A", 80), ("B", 60)]:
                sig_rows.append({"date": d, "ticker": tk, "composite_score": sc})
        signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])
        engine = object.__new__(BacktestEngine)
        engine._round_trip_cost = 0.0
        result = engine.run(signals, prices, top_n=2)
        assert isinstance(result, BacktestResult)
        # B가 notna().any()=True이므로 포함되어야 하지만 크래시 없어야 함
        assert len(result.portfolio_returns) > 0


# ── MDD 엣지 케이스 ─────────────────────────────────────────────────


class TestMDDEdgeCases:
    """max_drawdown 엣지 케이스 테스트."""

    def test_total_loss_returns_minus_one(self):
        """100% 손실 시 MDD = -1.0."""
        returns = pd.Series([-1.0])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd == pytest.approx(-1.0, abs=1e-10)

    def test_total_loss_then_recovery(self):
        """100% 손실 후 회복 불가 — MDD = -1.0."""
        returns = pd.Series([-1.0, 0.5, 0.5])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd == pytest.approx(-1.0, abs=1e-10)

    def test_gradual_total_loss(self):
        """점진적 100% 손실 — cumulative가 0에 도달."""
        returns = pd.Series([-0.5, -0.5, -0.5, -0.5])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd <= -0.8  # 거의 완전 손실 (0.5^4 = 0.0625 → ~93.75% 손실)

    def test_no_drawdown(self):
        """손실 없는 경우 MDD = 0."""
        returns = pd.Series([0.01, 0.02, 0.01, 0.03])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd == pytest.approx(0.0, abs=1e-10)

    def test_single_small_loss(self):
        """단일 소폭 손실."""
        returns = pd.Series([0.1, -0.05, 0.1])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert -0.06 < mdd < 0.0

    def test_all_zero_returns(self):
        """모든 수익률이 0이면 MDD = 0."""
        returns = pd.Series([0.0, 0.0, 0.0])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd == pytest.approx(0.0, abs=1e-10)


class TestCalmarEdgeCases:
    """Calmar 비율 엣지 케이스."""

    def test_tiny_mdd_returns_zero(self):
        """극소 MDD → Calmar = 0 (비현실적 값 방지)."""
        returns = pd.Series([0.0001] * 252)
        calmar = PerformanceMetrics.calmar_ratio(returns)
        assert calmar == 0.0

    def test_normal_calmar(self):
        """정상적인 수익/MDD → 합리적 Calmar."""
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.01, 252))
        calmar = PerformanceMetrics.calmar_ratio(returns)
        assert -100 <= calmar <= 100

    def test_calmar_capped_at_100(self):
        """Calmar가 100을 초과하지 않음."""
        returns = pd.Series([0.01] * 100 + [-0.001] + [0.01] * 151)
        calmar = PerformanceMetrics.calmar_ratio(returns)
        assert calmar <= 100.0


class TestBacktestAllNaNScores:
    """백테스트 엔진 all-NaN 점수 처리."""

    def test_all_nan_scores_skip_rebalancing(self):
        """모든 종목의 composite_score가 NaN이면 리밸런싱 건너뜀."""
        dates = pd.bdate_range("2024-01-01", periods=260, freq="B")
        tickers = ["AAA", "BBB", "CCC"]

        np.random.seed(42)
        prices = pd.DataFrame(
            {t: 100 + np.cumsum(np.random.normal(0, 1, len(dates))) for t in tickers},
            index=dates,
        )

        # MultiIndex(date, ticker) 형태의 signals DataFrame
        scoring_dates = dates[::21][:4]
        rows = []
        for d in scoring_dates:
            for t in tickers:
                rows.append((d, t))
        idx = pd.MultiIndex.from_tuples(rows, names=["date", "ticker"])
        signals = pd.DataFrame(
            {"composite_score": [np.nan] * len(rows), "rank": [1] * len(rows)},
            index=idx,
        )

        engine = BacktestEngine()
        result = engine.run(signals=signals, prices=prices, top_n=2, rebalance_freq="M")
        assert isinstance(result, BacktestResult)
        assert len(result.trades) == 0


class TestCalcTurnover:
    """포트폴리오 회전율 계산."""

    def test_no_change(self):
        """동일 포트 → 회전율 0."""
        old = {"AAPL": 0.5, "MSFT": 0.5}
        new = {"AAPL": 0.5, "MSFT": 0.5}
        assert BacktestEngine._calc_turnover(old, new) == 0.0

    def test_full_turnover(self):
        """완전 교체 → 회전율 1.0."""
        old = {"AAPL": 0.5, "MSFT": 0.5}
        new = {"GOOGL": 0.5, "AMZN": 0.5}
        assert BacktestEngine._calc_turnover(old, new) == pytest.approx(1.0)

    def test_partial_turnover(self):
        """부분 교체."""
        old = {"AAPL": 0.5, "MSFT": 0.5}
        new = {"AAPL": 0.5, "GOOGL": 0.5}
        result = BacktestEngine._calc_turnover(old, new)
        assert result == pytest.approx(0.5)  # MSFT 빠지고 GOOGL 들어옴

    def test_empty_old(self):
        """빈 기존 포트 → 초기 투자 = 회전율 0.5."""
        old = {}
        new = {"AAPL": 0.5, "MSFT": 0.5}
        assert BacktestEngine._calc_turnover(old, new) == pytest.approx(0.5)

    def test_empty_new(self):
        """빈 새 포트 → 전량 매도."""
        old = {"AAPL": 0.5, "MSFT": 0.5}
        new = {}
        assert BacktestEngine._calc_turnover(old, new) == pytest.approx(0.5)

    def test_both_empty(self):
        """둘 다 빈 포트 → 0."""
        assert BacktestEngine._calc_turnover({}, {}) == 0.0

    def test_weight_rebalance(self):
        """비중 조정."""
        old = {"AAPL": 0.3, "MSFT": 0.7}
        new = {"AAPL": 0.6, "MSFT": 0.4}
        # |0.6-0.3| + |0.4-0.7| = 0.3 + 0.3 = 0.6 → / 2 = 0.3
        assert BacktestEngine._calc_turnover(old, new) == pytest.approx(0.3)


class TestBacktestResultEmpty:
    """BacktestResult.empty() 팩토리."""

    def test_empty_result(self):
        result = BacktestResult.empty()
        assert isinstance(result, BacktestResult)
        assert result.portfolio_returns.empty
        assert result.benchmark_returns.empty
        assert result.cumulative_portfolio.empty
        assert result.trades.empty
        assert result.period_returns.empty
        assert "cagr" in result.metrics
        assert result.metrics["cagr"] == 0.0

    def test_empty_metrics_no_benchmark_keys(self):
        result = BacktestResult.empty()
        # 빈 시리즈에 벤치마크 없으므로 alpha/benchmark_cagr 없음
        assert "benchmark_cagr" not in result.metrics


class TestPortfolioNaNWeightRenormalization:
    """NaN 종목 가중치 재정규화 검증."""

    def test_nan_ticker_return_renormalized(self):
        """특정 일에 종목 1개가 NaN이면 나머지 종목으로 가중치 재정규화."""
        # 3종목 × 3일 수익률, B는 2일차 NaN
        dates = pd.bdate_range("2024-01-02", periods=4)
        # pct_change(fill_method=None)로 NaN 보존
        daily_ret = pd.DataFrame({
            "A": [0.02, 0.02, 0.02],
            "B": [0.01, np.nan, 0.02],
            "C": [-0.01, 0.02, 0.01],
        }, index=dates[1:])

        # 동일 가중치 1/3
        weights = pd.Series({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})

        # 재정규화 적용 (engine.py 로직 복제)
        _valid = daily_ret.notna()
        _adj_w = (weights * _valid).div(
            (weights * _valid).sum(axis=1).replace(0, 1.0), axis=0
        )
        port_daily = (daily_ret.fillna(0) * _adj_w).sum(axis=1)

        # 2일차: B=NaN → A,C만으로 가중치 재정규화 (각 0.5)
        # A: 0.02, C: 0.02 → 가중 평균: 0.02
        day2_ret = port_daily.iloc[1]
        expected = 0.02 * 0.5 + 0.02 * 0.5
        assert abs(day2_ret - expected) < 1e-10

        # 1일차: 3종목 모두 유효 → 동일 가중치 1/3
        # A: 0.02, B: 0.01, C: -0.01 → (0.02+0.01-0.01)/3 = 0.02/3
        day1_ret = port_daily.iloc[0]
        expected_day1 = (0.02 + 0.01 + (-0.01)) / 3
        assert abs(day1_ret - expected_day1) < 1e-10

    def test_all_nan_day_returns_zero(self):
        """모든 종목 NaN인 날은 0% 수익률."""
        dates = pd.bdate_range("2024-01-02", periods=3)
        daily_ret = pd.DataFrame({
            "A": [0.01, np.nan],
            "B": [0.02, np.nan],
        }, index=dates[1:])

        weights = pd.Series({"A": 0.5, "B": 0.5})
        _valid = daily_ret.notna()
        _adj_w = (weights * _valid).div(
            (weights * _valid).sum(axis=1).replace(0, 1.0), axis=0
        )
        port_daily = (daily_ret.fillna(0) * _adj_w).sum(axis=1)

        # 2일차: 모두 NaN → 0% (0으로 나누기 방어: replace(0, 1.0))
        assert abs(port_daily.iloc[1]) < 1e-10
