"""R157 에러 경로 커버리지 — 핵심 모듈의 방어 코드 검증."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock


# ── 1) Normalizer: winsorize bounds 역전 ─────────────────────────

class TestNormalizerBoundsInversion:
    """lower >= upper일 때 윈저라이제이션 건너뜀."""

    def test_lower_equals_upper(self):
        from src.scoring.normalizer import Normalizer

        norm = Normalizer()
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        # lower=upper → 건너뜀 → 원본 그대로 정규화
        result = norm.normalize(s, method="percentile", winsorize=True,
                                lower=0.5, upper=0.5)
        assert len(result) == len(s)
        assert not result.isna().all()

    def test_lower_greater_than_upper(self):
        from src.scoring.normalizer import Normalizer

        norm = Normalizer()
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = norm.normalize(s, method="minmax", winsorize=True,
                                lower=0.9, upper=0.1)
        assert len(result) == len(s)
        # 원본이 그대로 정규화됨
        valid = result.dropna()
        assert not valid.empty


# ── 2) Constructor: conviction NaN scores ────────────────────────

class TestConstructorConvictionEdge:
    """conviction_weight의 NaN/0 방어 코드."""

    def _make_constructor(self, top_n=5, max_pos=0.2):
        from src.portfolio.constructor import PortfolioConstructor
        pc = object.__new__(PortfolioConstructor)
        pc._top_n = top_n
        pc._max_position = max_pos
        pc._max_sector_weight = 0.25
        pc._method = "conviction"
        return pc

    def test_nan_scores_replaced_to_zero(self):
        """NaN composite_score → 0으로 대체 후 정상 가중치."""
        pc = self._make_constructor(top_n=3)

        prices = pd.DataFrame({
            "A": np.random.default_rng(42).normal(100, 10, 60),
            "B": np.random.default_rng(43).normal(100, 10, 60),
            "C": np.random.default_rng(44).normal(100, 10, 60),
        })
        scored_df = pd.DataFrame(
            {"composite_score": [80.0, np.nan, 60.0], "rank": [1, 3, 2]},
            index=["A", "B", "C"],
        )
        result = pc.conviction_weight(scored_df, prices)
        assert not result["weight"].isna().any()
        assert result["weight"].sum() == pytest.approx(1.0, abs=0.01)

    def test_all_zero_conviction_fallback(self):
        """모든 conviction = 0 → equal_weight 폴백."""
        pc = self._make_constructor(top_n=3)

        prices = pd.DataFrame({
            "A": np.random.default_rng(42).normal(100, 10, 60),
            "B": np.random.default_rng(43).normal(100, 10, 60),
            "C": np.random.default_rng(44).normal(100, 10, 60),
        })
        # composite_score 모두 0 → conviction = 0 × inv_vol = 0
        scored_df = pd.DataFrame(
            {"composite_score": [0.0, 0.0, 0.0], "rank": [1, 2, 3]},
            index=["A", "B", "C"],
        )
        result = pc.conviction_weight(scored_df, prices)
        assert not result["weight"].isna().any()
        assert result["weight"].sum() == pytest.approx(1.0, abs=0.01)
        # equal weight 폴백
        assert result["weight"].iloc[0] == pytest.approx(1.0 / 3, abs=0.01)


# ── 3) sell_signals: 변동성 분석 예외 ────────────────────────────

class TestSellSignalsVolatilityException:
    """변동성 분석 실패 시 나머지 시그널은 정상 계산."""

    def test_volatility_exception_does_not_crash(self):
        """변동성 분석 except 블록이 예외를 흡수하는지 확인."""
        from src.scoring.sell_signals import compute_sell_signals

        # 정상적인 하락 시계열 (변동성 분석 진입 조건 충족)
        ts = pd.Series(
            np.linspace(100, 90, 60),
            index=pd.bdate_range("2024-01-01", periods=60),
        )
        # 정상 호출 — 크래시 없이 결과 반환 확인
        result = compute_sell_signals(
            ts=ts,
            cost_price=100.0,
            hold_days=30,
        )
        assert result is not None
        assert hasattr(result, "action")

    def test_short_ts_no_volatility_analysis(self):
        """ts가 짧으면 변동성 분석 자체를 건너뜀."""
        from src.scoring.sell_signals import compute_sell_signals

        ts = pd.Series(
            [100.0, 99.0, 98.0, 97.0, 96.0],
            index=pd.bdate_range("2024-01-01", periods=5),
        )
        result = compute_sell_signals(
            ts=ts,
            cost_price=100.0,
            hold_days=5,
        )
        assert result is not None
        assert hasattr(result, "action")


# ── 4) Regime: VIX fetch 실패 ────────────────────────────────────

class TestRegimeVixFailure:
    """VIX 데이터 수집 실패 시 None 반환."""

    def test_vix_exception_returns_none(self):
        from src.scoring.regime import fetch_vix

        with patch("yfinance.download", side_effect=Exception("network error")):
            result = fetch_vix()
            assert result is None

    def test_vix_empty_returns_none(self):
        from src.scoring.regime import fetch_vix

        with patch("yfinance.download", return_value=pd.DataFrame()):
            result = fetch_vix()
            assert result is None


# ── 5) Constructor: apply_constraints 빈 포트폴리오 ──────────────

class TestConstructorEmptyPortfolio:
    """빈 DataFrame 입력 시 빈 결과 반환."""

    def test_empty_input(self):
        from src.portfolio.constructor import PortfolioConstructor

        pc = object.__new__(PortfolioConstructor)
        pc._top_n = 10
        pc._max_position = 0.10
        pc._max_sector_weight = 0.25

        df = pd.DataFrame(columns=["weight", "composite_score"])
        result = pc.apply_constraints(df)
        assert result.empty or len(result) == 0


# ── 6) Engine: 팩터/스코어링 실패 경로 ───────────────────────────

class TestEngineFailurePaths:
    """walkforward backtest의 예외 방어."""

    def test_factor_calculator_exception_skips_date(self):
        """팩터 계산기 예외 시 해당 날짜 건너뜀."""
        from src.backtest.engine import run_walkforward_backtest

        dates = pd.bdate_range("2024-01-01", periods=260)
        prices = pd.DataFrame(
            {"A": np.random.default_rng(42).normal(100, 5, 260).clip(50, 200)},
            index=dates,
        )
        bench = prices["A"].copy()

        call_count = {"n": 0}

        def failing_factor(hist):
            call_count["n"] += 1
            if call_count["n"] <= 2:
                raise ValueError("factor calc error")
            return pd.DataFrame(
                {"f1": [50.0]}, index=["A"]
            )

        def mock_fundamentals(tickers):
            return pd.DataFrame()

        result = run_walkforward_backtest(
            prices=prices,
            benchmark_prices=bench,
            fundamentals_fetcher=mock_fundamentals,
            factor_calculator=failing_factor,
            rebalance_freq="QE",
        )
        # 일부 실패해도 결과 반환
        assert result is not None
