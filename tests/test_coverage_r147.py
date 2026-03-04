"""R147 커버리지 보강 — engine.py 미커버 경로 + optimizer.py 컬럼 가드."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── 1) engine.run() 미커버 분기 ───────────────────────────────────

class TestEngineUncoveredBranches:
    """engine.run() 내부의 continue 분기 직접 테스트."""

    def _make_engine(self):
        from src.backtest.engine import BacktestEngine
        eng = BacktestEngine.__new__(BacktestEngine)
        eng._round_trip_cost = 0.002
        return eng

    def _build_signals(self, dates, tickers, scores):
        """MultiIndex signals DataFrame 생성."""
        idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
        return pd.DataFrame({"composite_score": scores}, index=idx)

    def test_composite_score_column_missing(self):
        """시그널에 composite_score 컬럼 없으면 해당 기간 건너뜀."""
        eng = self._make_engine()
        dates = pd.to_datetime(["2024-01-02", "2024-01-09", "2024-01-16"])
        tickers = ["A", "B"]
        idx = pd.MultiIndex.from_product([dates, tickers])
        # composite_score 대신 다른 컬럼
        signals = pd.DataFrame({"other_col": [1.0] * 6}, index=idx)

        prices = pd.DataFrame(
            {"A": np.linspace(100, 110, 15), "B": np.linspace(100, 105, 15)},
            index=pd.bdate_range("2024-01-02", periods=15),
        )
        bench = pd.Series(np.linspace(100, 108, 15), index=prices.index)
        result = eng.run(signals, prices, bench, top_n=2)
        # 모든 기간 건너뛰므로 empty 결과
        assert result.portfolio_returns.empty

    def test_top_stocks_all_nan_scores_no_crash(self):
        """composite_score가 전부 NaN → 크래시 없이 결과 반환."""
        eng = self._make_engine()
        dates = pd.to_datetime(["2024-01-02", "2024-01-09", "2024-01-16"])
        tickers = ["A", "B"]
        signals = self._build_signals(dates, tickers, [np.nan] * 6)

        prices = pd.DataFrame(
            {"A": np.linspace(100, 110, 15), "B": np.linspace(100, 105, 15)},
            index=pd.bdate_range("2024-01-02", periods=15),
        )
        bench = pd.Series(np.linspace(100, 108, 15), index=prices.index)
        result = eng.run(signals, prices, bench, top_n=2)
        assert result.metrics is not None

    def test_benchmark_none_uses_zero(self):
        """benchmark_prices=None → bench_ret=0.0으로 처리."""
        eng = self._make_engine()
        dates = pd.to_datetime(["2024-01-02", "2024-01-09", "2024-01-16"])
        tickers = ["A", "B"]
        signals = self._build_signals(dates, tickers, [90, 80, 85, 75, 88, 82])

        prices = pd.DataFrame(
            {"A": np.linspace(100, 120, 15), "B": np.linspace(100, 115, 15)},
            index=pd.bdate_range("2024-01-02", periods=15),
        )
        result = eng.run(signals, prices, benchmark_prices=None, top_n=2)
        # 크래시 없이 결과 반환
        assert result.metrics is not None
        assert "information_ratio" in result.metrics

    def test_ir_zero_when_excess_short(self):
        """excess returns가 20개 이하면 IR=0.0."""
        eng = self._make_engine()
        # 매우 짧은 기간 — 3일간의 거래만
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        tickers = ["A"]
        signals = self._build_signals(dates, tickers, [90, 85, 80])

        prices = pd.DataFrame(
            {"A": [100.0, 101.0, 102.0, 103.0]},
            index=pd.bdate_range("2024-01-02", periods=4),
        )
        bench = pd.Series([100.0, 100.5, 101.0, 101.5], index=prices.index)
        result = eng.run(signals, prices, bench, top_n=1)
        assert result.metrics.get("information_ratio", 0.0) == 0.0

    def test_ir_handles_near_zero_excess(self):
        """excess returns 계산이 크래시 없이 수행됨."""
        eng = self._make_engine()
        dates = pd.to_datetime(["2024-01-02", "2024-03-01"])
        tickers = ["A"]
        signals = self._build_signals(dates, tickers, [90, 85])

        n = 60
        price_arr = np.linspace(100, 130, n)
        idx = pd.bdate_range("2024-01-02", periods=n)
        prices = pd.DataFrame({"A": price_arr}, index=idx)
        bench = pd.Series(price_arr, index=idx)
        result = eng.run(signals, prices, bench, top_n=1)
        # IR이 유한 값이어야 함 (inf/nan 아님)
        ir = result.metrics.get("information_ratio", 0.0)
        assert np.isfinite(ir)


# ── 2) optimizer.py 컬럼 가드 ─────────────────────────────────────

class TestOptimizerColumnGuard:
    """optimizer.py의 필수 컬럼 존재 검증."""

    def _make_csv(self, tmp_path, columns: dict):
        """테스트용 accuracy CSV 생성."""
        feedback_dir = tmp_path / "feedback"
        feedback_dir.mkdir(exist_ok=True)
        csv = feedback_dir / "accuracy_report_US.csv"
        df = pd.DataFrame(columns)
        df.to_csv(csv, index=False)
        return tmp_path

    def test_missing_excess_return_pct_skips(self, tmp_path):
        """excess_return_pct 컬럼 없으면 최적화 건너뜀."""
        from pathlib import Path
        from src.feedback.optimizer import maybe_optimize_weights

        out = self._make_csv(tmp_path, {
            "rec_date": pd.date_range("2024-01-01", periods=50, freq="B").strftime("%Y-%m-%d"),
            "ticker": ["A"] * 50,
            "horizon_days": [7] * 50,
            "score_value": range(50),
            "score_quality": range(50),
            "score_momentum": range(50),
            "score_stability": range(50),
            "score_growth": range(50),
            # excess_return_pct 누락!
        })
        # 크래시 없이 건너뛰어야 함
        maybe_optimize_weights(Path(out), "config", "US")

    def test_missing_rec_date_skips(self, tmp_path):
        """rec_date 컬럼 없으면 최적화 건너뜀."""
        from pathlib import Path
        from src.feedback.optimizer import maybe_optimize_weights

        out = self._make_csv(tmp_path, {
            "ticker": ["A"] * 50,
            "horizon_days": [7] * 50,
            "score_value": range(50),
            "score_quality": range(50),
            "score_momentum": range(50),
            "score_stability": range(50),
            "score_growth": range(50),
            "excess_return_pct": np.random.randn(50),
            # rec_date 누락!
        })
        maybe_optimize_weights(Path(out), "config", "US")


# ── 3) period_ret.empty 분기 ──────────────────────────────────────

class TestEnginePeriodRetEmpty:
    """연속 리밸런싱 날짜로 period_ret이 빈 경우."""

    def test_consecutive_reb_dates_no_crash(self):
        """같은 날 연속 리밸런싱 시그널 → period_ret.empty → 건너뜀."""
        from src.backtest.engine import BacktestEngine

        eng = BacktestEngine.__new__(BacktestEngine)
        eng._round_trip_cost = 0.002

        # 두 시그널 날짜가 연속 (사이에 거래일 없음)
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-10"])
        tickers = ["A"]
        idx = pd.MultiIndex.from_product([dates, tickers])
        signals = pd.DataFrame({"composite_score": [90, 85, 80]}, index=idx)

        prices = pd.DataFrame(
            {"A": np.linspace(100, 110, 10)},
            index=pd.bdate_range("2024-01-02", periods=10),
        )
        bench = pd.Series(np.linspace(100, 108, 10), index=prices.index)
        result = eng.run(signals, prices, bench, top_n=1)
        # 크래시 없이 결과 반환
        assert result.metrics is not None
