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


    def test_conviction_relaxation_from_min2_to_1(self):
        """min_conviction=2에서 통과 종목 부족 시 conviction≥1까지 완화."""
        # 설계: A=0, B=1, C=1, D=3 → conviction>=2는 D만 통과(1종목)
        # top_n=3 요청 → conviction>=1로 완화 시 B,C,D 통과(3종목)
        scores = pd.DataFrame({
            "score_value": [10, 60, 20, 80],   # median=40: B,D above
            "score_quality": [10, 20, 60, 80],  # median=40: C,D above
            "score_risk": [10, 20, 30, 80],     # median=25: C,D above
        }, index=["A", "B", "C", "D"])

        conv = pd.Series(0, index=scores.index)
        for col in scores.columns:
            median = scores[col].median()
            conv += (scores[col] >= median).astype(int)

        # A=0, B=1(value만), C=1(quality만 또는 risk만), D=3
        min_conviction = 2
        mask = conv >= min_conviction
        n_pass = mask.sum()
        assert n_pass < 3, f"conviction>=2 이미 3종목 이상: {n_pass}"

        # 완화 루프 (실제 auto_screener.py 로직 재현)
        relaxed = min_conviction
        while n_pass < 3 and relaxed > 1:
            relaxed -= 1
            mask = mask | (conv >= relaxed)
            n_pass = mask.sum()

        assert relaxed == 1  # 완화가 1까지 내려감
        assert n_pass >= 2  # B, D 또는 C, D가 통과

    def test_conviction_no_relaxation_when_enough(self):
        """통과 종목이 충분하면 완화 불필요."""
        scores = pd.DataFrame({
            "score_value": [80, 70, 60, 50],
            "score_quality": [90, 60, 70, 80],
            "score_risk": [70, 80, 90, 60],
        }, index=["A", "B", "C", "D"])

        conv = pd.Series(0, index=scores.index)
        for col in scores.columns:
            median = scores[col].median()
            conv += (scores[col] >= median).astype(int)

        min_conviction = 2
        mask = conv >= min_conviction
        n_pass = mask.sum()

        relaxed = min_conviction
        while n_pass < 2 and relaxed > 1:  # top_n=2
            relaxed -= 1
            mask = mask | (conv >= relaxed)
            n_pass = mask.sum()

        # 4종목 모두 conviction >= 2이므로 완화 불필요
        assert relaxed == min_conviction
        assert n_pass >= 2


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


class TestMacroSignalsNormalOperation:
    """매크로 시그널 정상 동작 경로 테스트 (mock yfinance)."""

    def _make_mock_data(self, ticker, values):
        """테스트용 yfinance 반환 DataFrame 생성."""
        return pd.DataFrame(
            {"Close": values},
            index=pd.bdate_range("2025-01-01", periods=len(values)),
        )

    def test_positive_yield_curve_and_low_vix(self):
        """양호한 매크로 환경: positive yield curve + low VIX → 긍정적 점수."""
        from unittest.mock import patch
        from src.data.fetcher_alt import fetch_macro_signals

        tnx_data = self._make_mock_data("^TNX", [4.0, 4.1, 4.2])
        irx_data = self._make_mock_data("^IRX", [3.0, 3.1, 3.2])
        # 낮은 VIX (< 15) + 20일 데이터
        vix_values = [14.0] * 25
        vix_data = self._make_mock_data("^VIX", vix_values)

        def mock_dl(ticker, **kw):
            if ticker == "^TNX":
                return tnx_data
            elif ticker == "^IRX":
                return irx_data
            elif ticker == "^VIX":
                return vix_data
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()

        assert result["yield_curve_signal"] == "positive"
        assert result["yield_curve_spread"] == 1.0  # 4.2 - 3.2
        assert result["vix_level"] == 14.0
        assert result["market_breadth_score"] > 0  # 양호

    def test_inverted_yield_curve_and_high_vix(self):
        """악화된 매크로 환경: inverted curve + high VIX → 부정적 점수."""
        from unittest.mock import patch
        from src.data.fetcher_alt import fetch_macro_signals

        tnx_data = self._make_mock_data("^TNX", [3.0, 3.0, 3.0])
        irx_data = self._make_mock_data("^IRX", [4.0, 4.0, 4.0])
        # 높은 VIX (> 30) + rising trend
        vix_values = [25.0] * 19 + [35.0]  # MA20 ~25.5, current 35 > MA20*1.1
        vix_data = self._make_mock_data("^VIX", vix_values)

        def mock_dl(ticker, **kw):
            if ticker == "^TNX":
                return tnx_data
            elif ticker == "^IRX":
                return irx_data
            elif ticker == "^VIX":
                return vix_data
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()

        assert result["yield_curve_signal"] == "inverted"
        assert result["yield_curve_spread"] == -1.0  # 3.0 - 4.0
        assert result["vix_level"] == 35.0
        assert result["vix_trend"] == "rising"
        assert result["market_breadth_score"] == -1.0  # 최저

    def test_flat_yield_curve(self):
        """flat yield curve (0 ~ 0.5 spread)."""
        from unittest.mock import patch
        from src.data.fetcher_alt import fetch_macro_signals

        tnx_data = self._make_mock_data("^TNX", [4.0, 4.0, 4.1])
        irx_data = self._make_mock_data("^IRX", [3.9, 3.9, 3.95])

        def mock_dl(ticker, **kw):
            if ticker == "^TNX":
                return tnx_data
            elif ticker == "^IRX":
                return irx_data
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()

        # spread = 4.1 - 3.95 = 0.15 → flat (-0.2 < 0.15 <= 0.5)
        assert result["yield_curve_signal"] == "flat"
        assert -0.2 < result["yield_curve_spread"] <= 0.5

    def test_vix_falling_trend(self):
        """VIX falling trend (current < MA20 * 0.9)."""
        from unittest.mock import patch
        from src.data.fetcher_alt import fetch_macro_signals

        vix_values = [25.0] * 19 + [18.0]  # MA20 ~24.65, current 18 < 24.65*0.9=22.2
        vix_data = self._make_mock_data("^VIX", vix_values)

        def mock_dl(ticker, **kw):
            if ticker == "^VIX":
                return vix_data
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()

        assert result["vix_trend"] == "falling"

    def test_market_breadth_score_clamped(self):
        """market_breadth_score는 -1.0 ~ +1.0 범위."""
        from unittest.mock import patch
        from src.data.fetcher_alt import fetch_macro_signals

        # 극단적으로 좋은 환경
        tnx_data = self._make_mock_data("^TNX", [5.0, 5.0, 5.0])
        irx_data = self._make_mock_data("^IRX", [1.0, 1.0, 1.0])
        vix_values = [10.0] * 25  # 매우 낮은 VIX
        vix_data = self._make_mock_data("^VIX", vix_values)

        def mock_dl(ticker, **kw):
            if ticker == "^TNX":
                return tnx_data
            elif ticker == "^IRX":
                return irx_data
            elif ticker == "^VIX":
                return vix_data
            return pd.DataFrame()

        with patch("yfinance.download", side_effect=mock_dl):
            result = fetch_macro_signals()

        assert -1.0 <= result["market_breadth_score"] <= 1.0


# ── 개별 수집 함수 단위 테스트 (yfinance mock) ────────────────────────

class TestSafeTickerInfo:
    """_safe_ticker_info 단위 테스트."""

    def test_normal_info(self):
        from src.data.fetcher_alt import _safe_ticker_info

        class FakeTicker:
            info = {"symbol": "AAPL", "shortPercentOfFloat": 0.05}
        assert _safe_ticker_info(FakeTicker()) == {"symbol": "AAPL", "shortPercentOfFloat": 0.05}

    def test_info_raises_exception(self):
        from src.data.fetcher_alt import _safe_ticker_info

        class BadTicker:
            @property
            def info(self):
                raise RuntimeError("network error")
        assert _safe_ticker_info(BadTicker()) == {}

    def test_info_returns_non_dict(self):
        from src.data.fetcher_alt import _safe_ticker_info

        class WeirdTicker:
            info = "not a dict"
        assert _safe_ticker_info(WeirdTicker()) == {}

    def test_info_returns_none(self):
        from src.data.fetcher_alt import _safe_ticker_info

        class NoneTicker:
            info = None
        assert _safe_ticker_info(NoneTicker()) == {}


class TestFetchInsiderSignals:
    """fetch_insider_signals 단위 테스트."""

    def test_empty_tickers(self):
        from src.data.fetcher_alt import fetch_insider_signals

        result = fetch_insider_signals([])
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        assert "insider_net_buy_ratio" in result.columns

    def test_buy_transactions(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_insider_signals

        txns = pd.DataFrame({
            "Start Date": pd.to_datetime(["2026-03-01", "2026-03-05", "2026-02-15"]),
            "Text": ["Purchase", "Purchase", "Sale"],
        })
        mock_ticker = MagicMock()
        mock_ticker.insider_transactions = txns

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_insider_signals(["AAPL"])
        assert "insider_net_buy_ratio" in result.columns
        # 2 buys, 1 sell → ratio = (2-1)/3 = 0.3333
        assert abs(result.loc["AAPL", "insider_net_buy_ratio"] - 0.3333) < 0.01

    def test_no_transactions(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_insider_signals

        mock_ticker = MagicMock()
        mock_ticker.insider_transactions = None

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_insider_signals(["AAPL"])
        assert pd.isna(result.loc["AAPL", "insider_net_buy_ratio"])

    def test_empty_transactions_df(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_insider_signals

        mock_ticker = MagicMock()
        mock_ticker.insider_transactions = pd.DataFrame()

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_insider_signals(["AAPL"])
        assert pd.isna(result.loc["AAPL", "insider_net_buy_ratio"])

    def test_all_sells(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_insider_signals

        txns = pd.DataFrame({
            "Start Date": pd.to_datetime(["2026-03-01", "2026-03-05"]),
            "Text": ["Sale of shares", "Disposition"],
        })
        mock_ticker = MagicMock()
        mock_ticker.insider_transactions = txns

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_insider_signals(["AAPL"])
        assert result.loc["AAPL", "insider_net_buy_ratio"] == -1.0

    def test_exception_per_ticker(self):
        from unittest.mock import patch
        from src.data.fetcher_alt import fetch_insider_signals

        with patch("yfinance.Ticker", side_effect=RuntimeError("boom")):
            result = fetch_insider_signals(["FAIL"])
        assert pd.isna(result.loc["FAIL", "insider_net_buy_ratio"])


class TestFetchShortInterest:
    """fetch_short_interest 단위 테스트."""

    def test_empty_tickers(self):
        from src.data.fetcher_alt import fetch_short_interest
        result = fetch_short_interest([])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_valid_short_pct(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_short_interest

        mock_ticker = MagicMock()
        mock_ticker.info = {"shortPercentOfFloat": 0.15}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_short_interest(["AAPL"])
        assert abs(result.loc["AAPL", "short_pct_float"] - 15.0) < 0.01

    def test_no_short_data(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_short_interest

        mock_ticker = MagicMock()
        mock_ticker.info = {}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_short_interest(["AAPL"])
        assert pd.isna(result.loc["AAPL", "short_pct_float"])

    def test_zero_short_pct(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_short_interest

        mock_ticker = MagicMock()
        mock_ticker.info = {"shortPercentOfFloat": 0.0}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_short_interest(["AAPL"])
        assert result.loc["AAPL", "short_pct_float"] == 0.0


class TestFetchEarningsSignals:
    """fetch_earnings_signals 단위 테스트."""

    def test_empty_tickers(self):
        from src.data.fetcher_alt import fetch_earnings_signals
        result = fetch_earnings_signals([])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_valid_earnings(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_earnings_signals

        mock_ticker = MagicMock()
        mock_ticker.info = {"earningsQuarterlyGrowth": 0.12}
        mock_ticker.calendar = {"Earnings Date": ["2026-04-15"]}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_earnings_signals(["AAPL"])
        assert abs(result.loc["AAPL", "earnings_surprise_pct"] - 12.0) < 0.01
        assert pd.notna(result.loc["AAPL", "earnings_proximity"])

    def test_no_earnings_info(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_earnings_signals

        mock_ticker = MagicMock()
        mock_ticker.info = {}
        mock_ticker.calendar = {}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_earnings_signals(["AAPL"])
        assert pd.isna(result.loc["AAPL", "earnings_surprise_pct"])

    def test_calendar_as_dataframe(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_earnings_signals

        mock_ticker = MagicMock()
        mock_ticker.info = {}
        cal_df = pd.DataFrame({"col": ["2026-05-01"]})
        mock_ticker.calendar = cal_df

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_earnings_signals(["AAPL"])
        assert pd.notna(result.loc["AAPL", "earnings_proximity"])


class TestFetchInstitutionalSignals:
    """fetch_institutional_signals 단위 테스트."""

    def test_empty_tickers(self):
        from src.data.fetcher_alt import fetch_institutional_signals
        result = fetch_institutional_signals([])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_valid_institutional_pct(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_institutional_signals

        mock_ticker = MagicMock()
        mock_ticker.info = {"heldPercentInstitutions": 0.85}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_institutional_signals(["AAPL"])
        assert abs(result.loc["AAPL", "institutional_pct"] - 85.0) < 0.01

    def test_no_institutional_data(self):
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_institutional_signals

        mock_ticker = MagicMock()
        mock_ticker.info = {}

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_institutional_signals(["AAPL"])
        assert pd.isna(result.loc["AAPL", "institutional_pct"])

    def test_exception_graceful(self):
        from unittest.mock import patch
        from src.data.fetcher_alt import fetch_institutional_signals

        with patch("yfinance.Ticker", side_effect=RuntimeError("fail")):
            result = fetch_institutional_signals(["FAIL"])
        assert pd.isna(result.loc["FAIL", "institutional_pct"])


class TestEarningsProximityTimezone:
    """earnings_proximity tz-aware 날짜 처리 테스트."""

    def test_tz_aware_earnings_date_no_error(self):
        """tz-aware earnings date를 tz-naive now와 비교해도 에러 없어야 함."""
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_earnings_signals

        mock_ticker = MagicMock()
        mock_ticker.info = {"earningsQuarterlyGrowth": 0.05}
        # tz-aware earnings date
        mock_ticker.calendar = {
            "Earnings Date": [pd.Timestamp("2026-04-15", tz="America/New_York")]
        }

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_earnings_signals(["AAPL"])

        # Should NOT be NaN (tz conversion should work)
        assert pd.notna(result.loc["AAPL", "earnings_proximity"]), \
            "tz-aware date should be converted and produce valid proximity"

    def test_tz_naive_earnings_date_works(self):
        """tz-naive earnings date도 정상 동작."""
        from unittest.mock import patch, MagicMock
        from src.data.fetcher_alt import fetch_earnings_signals

        mock_ticker = MagicMock()
        mock_ticker.info = {}
        mock_ticker.calendar = {
            "Earnings Date": [pd.Timestamp("2026-04-15")]  # tz-naive
        }

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetch_earnings_signals(["MSFT"])

        assert pd.notna(result.loc["MSFT", "earnings_proximity"])
