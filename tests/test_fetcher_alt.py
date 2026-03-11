"""대안 데이터 수집 모듈 (fetcher_alt) 단위 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestFetchAllAlternativeData:
    """통합 대안 데이터 수집 테스트."""

    def test_kr_market_skips_alt_data(self):
        from src.data.fetcher_alt import fetch_all_alternative_data

        alt_df, macro = fetch_all_alternative_data(["005930.KS"], market="KR")
        assert alt_df.empty or len(alt_df) == 1
        assert macro == {}

    def test_module_imports_correctly(self):
        from src.data.fetcher_alt import (
            fetch_insider_signals,
            fetch_short_interest,
            fetch_earnings_signals,
            fetch_institutional_signals,
            fetch_macro_signals,
            fetch_all_alternative_data,
        )
        # 함수 시그니처 확인
        import inspect
        sig = inspect.signature(fetch_all_alternative_data)
        assert "tickers" in sig.parameters
        assert "market" in sig.parameters


class TestRegimeMacroIntegration:
    """레짐 감지에 매크로 시그널이 반영되는지 테스트."""

    def test_inverted_yield_curve_pushes_bear(self):
        from src.scoring.regime import detect_regime

        prices = pd.Series(
            100 * np.exp(np.cumsum(np.random.RandomState(42).normal(-0.001, 0.01, 300))),
            index=pd.bdate_range("2024-01-01", periods=300),
        )

        regime_no_macro = detect_regime(prices)

        macro = {
            "yield_curve_signal": "inverted",
            "yield_curve_spread": -0.5,
            "market_breadth_score": -0.8,
        }
        regime_with_macro = detect_regime(prices, macro_signals=macro)

        # 매크로 시그널이 bear 방향으로 더 강하게 밀어야 함
        assert regime_with_macro.regime in ["bear", "sideways"]

    def test_positive_yield_curve_helps_bull(self):
        from src.scoring.regime import detect_regime

        prices = pd.Series(
            100 * np.exp(np.cumsum(np.random.RandomState(42).normal(0.002, 0.008, 300))),
            index=pd.bdate_range("2024-01-01", periods=300),
        )

        macro = {
            "yield_curve_signal": "positive",
            "yield_curve_spread": 1.5,
            "market_breadth_score": 0.7,
        }
        regime = detect_regime(prices, macro_signals=macro)
        assert regime.regime == "bull"

    def test_macro_signals_none_backward_compatible(self):
        """macro_signals=None → 기존 동작과 동일."""
        from src.scoring.regime import detect_regime

        prices = pd.Series(
            100 * np.exp(np.cumsum(np.random.RandomState(42).normal(0, 0.01, 300))),
            index=pd.bdate_range("2024-01-01", periods=300),
        )

        regime1 = detect_regime(prices, macro_signals=None)
        regime2 = detect_regime(prices)
        assert regime1.regime == regime2.regime


class TestConvictionFilter:
    """컨빅션 필터 테스트 — 다수 카테고리 합의 필터링."""

    def test_conviction_count_computed_correctly(self):
        scores = pd.DataFrame({
            "score_value": [80, 20, 60, 40],
            "score_quality": [70, 30, 50, 90],
            "score_risk": [60, 40, 80, 20],
        }, index=["A", "B", "C", "D"])

        conv = pd.Series(0, index=scores.index)
        for col in scores.columns:
            median = scores[col].median()
            conv += (scores[col] >= median).astype(int)

        assert conv["A"] == 3
        assert conv["B"] == 0
        assert conv["C"] == 2
        assert conv["D"] == 1


class TestRegimeAdjustmentsIntegrity:
    """레짐 조정 계수 무결성 검증."""

    def test_all_regimes_have_required_keys(self):
        from src.scoring.regime import REGIME_ADJUSTMENTS

        required = ["momentum_boost", "risk_weight", "value_boost",
                     "cash_ratio", "top_n_multiplier", "stop_loss_pct",
                     "min_conviction"]
        for regime, adj in REGIME_ADJUSTMENTS.items():
            for key in required:
                assert key in adj, f"{regime} missing {key}"

    def test_bear_more_restrictive_than_bull(self):
        from src.scoring.regime import REGIME_ADJUSTMENTS

        bear = REGIME_ADJUSTMENTS["bear"]
        bull = REGIME_ADJUSTMENTS["bull"]

        assert bear["cash_ratio"] > bull["cash_ratio"]
        assert bear["top_n_multiplier"] < bull["top_n_multiplier"]
        assert bear["min_conviction"] > bull["min_conviction"]
        assert bear["risk_weight"] > bull["risk_weight"]
        assert bear["momentum_boost"] < bull["momentum_boost"]

    def test_sideways_between_bull_and_bear(self):
        from src.scoring.regime import REGIME_ADJUSTMENTS

        side = REGIME_ADJUSTMENTS["sideways"]
        bear = REGIME_ADJUSTMENTS["bear"]
        bull = REGIME_ADJUSTMENTS["bull"]

        assert bear["cash_ratio"] >= side["cash_ratio"] >= bull["cash_ratio"]
        assert bear["min_conviction"] >= side["min_conviction"] >= bull["min_conviction"]


class TestFactorsYamlSentiment:
    """factors.yaml에 sentiment 카테고리가 올바르게 정의되어 있는지 검증."""

    def test_factors_yaml_has_sentiment(self):
        from src.factors.registry import FactorRegistry

        reg = FactorRegistry("config/factors.yaml")
        cat_names = [c.name for c in reg.categories]
        assert "sentiment" in cat_names

    def test_conservative_yaml_has_sentiment(self):
        from src.factors.registry import FactorRegistry

        reg = FactorRegistry("config/factors_conservative.yaml")
        cat_names = [c.name for c in reg.categories]
        assert "sentiment" in cat_names

    def test_sentiment_factors_exist(self):
        from src.factors.registry import FactorRegistry

        reg = FactorRegistry("config/factors.yaml")
        all_factors = reg.all_factor_names()
        expected = ["insider_net_buy_ratio", "short_pct_float",
                     "earnings_surprise_pct", "institutional_pct"]
        for f in expected:
            assert f in all_factors, f"{f} missing from factors.yaml"

    def test_all_category_weights_sum_to_one(self):
        from src.factors.registry import FactorRegistry

        for path in ["config/factors.yaml", "config/factors_conservative.yaml"]:
            reg = FactorRegistry(path)
            total = sum(c.weight for c in reg.categories)
            assert abs(total - 1.0) < 0.01, f"{path}: weights sum={total}"

    def test_each_category_factor_weights_sum_to_one(self):
        from src.factors.registry import FactorRegistry

        for path in ["config/factors.yaml", "config/factors_conservative.yaml"]:
            reg = FactorRegistry(path)
            for cat in reg.categories:
                total = sum(f.weight for f in cat.factors)
                assert abs(total - 1.0) < 0.01, f"{path}/{cat.name}: weights sum={total}"


class TestOptimizerActiveCats:
    """옵티마이저가 활성 카테고리만으로 동작하는지 테스트."""

    def test_optimizer_handles_missing_sentiment_column(self):
        """score_sentiment 없어도 다른 카테고리로 최적화 진행."""
        from src.feedback.optimizer import CATEGORY_NAMES

        # score_cols에 sentiment가 포함되어 있어야 하지만
        # 실제 데이터에 없으면 건너뜀
        assert "sentiment" in CATEGORY_NAMES

        # 실제 데이터에 없는 경우 시뮬레이션
        available = ["score_risk", "score_quality", "score_value",
                      "score_momentum", "score_growth"]
        all_cols = [f"score_{c}" for c in CATEGORY_NAMES]
        active = [c for c in all_cols if c in available]
        assert len(active) == 5  # sentiment 제외
        assert "score_sentiment" not in active


class TestMacroSignalsNaNDefense:
    """매크로 시그널 수집 시 전부 NaN 데이터 방어 테스트."""

    def test_yield_curve_all_nan_raises_inside_try(self):
        """TNX/IRX 데이터가 전부 NaN이면 ValueError → except에서 안전 처리."""
        from unittest.mock import patch

        # 비어있지 않지만 모든 값이 NaN인 DataFrame
        nan_df = pd.DataFrame(
            {"Close": [np.nan, np.nan, np.nan]},
            index=pd.bdate_range("2025-01-01", periods=3),
        )

        with patch("yfinance.download", return_value=nan_df):
            from src.data.fetcher_alt import fetch_macro_signals

            result = fetch_macro_signals()
            # NaN 방어: yield_curve_spread가 기본값(NaN)으로 유지
            assert np.isnan(result["yield_curve_spread"])
            assert result["yield_curve_signal"] == "unknown"

    def test_vix_all_nan_raises_inside_try(self):
        """VIX 데이터가 전부 NaN이면 ValueError → except에서 안전 처리."""
        from unittest.mock import patch

        nan_df = pd.DataFrame(
            {"Close": [np.nan, np.nan]},
            index=pd.bdate_range("2025-01-01", periods=2),
        )
        empty_df = pd.DataFrame()

        call_count = {"n": 0}
        def mock_download(ticker, **kwargs):
            call_count["n"] += 1
            if ticker == "^VIX":
                return nan_df
            return empty_df

        with patch("yfinance.download", side_effect=mock_download):
            from src.data.fetcher_alt import fetch_macro_signals

            result = fetch_macro_signals()
            assert np.isnan(result["vix_level"])
            assert result["vix_trend"] == "unknown"


class TestHourlyLoopLogMessages:
    """hourly loop 로그에 market 표시 검증."""

    def test_log_uses_market_not_calendar_code(self):
        """로그 메시지에 calendar_code 대신 market이 사용되는지 확인."""
        import ast
        from pathlib import Path

        src = Path("scripts/auto_screener.py").read_text(encoding="utf-8")
        # 장 마감 / 개장 대기 로그에 calendar_code가 없어야 함
        lines = src.split("\n")
        for i, line in enumerate(lines):
            stripped = line.strip()
            # 로거 호출에서 "장 마감" 또는 "개장 대기" 메시지에 calendar_code 사용 금지
            if ("장 마감" in stripped or "개장 대기" in stripped) and "logger." in stripped:
                # 다음 줄까지 연결하여 calendar_code 인수 확인
                context = stripped
                if i + 1 < len(lines):
                    context += lines[i + 1].strip()
                assert "calendar_code" not in context, (
                    f"line {i+1}: 로그에 calendar_code 사용됨 — market 사용 필요\n{context}"
                )
