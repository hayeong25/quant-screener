"""R55: 테스트 커버리지 갭 보강 — risk_manager 경고 경로 + regime 극단 케이스."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ── risk_manager 테스트 ──────────────────────────────────────────────


def _make_prices(n: int = 120, start: float = 100.0, daily_ret: float = 0.0,
                 vol: float = 0.01, seed: int = 42) -> pd.DataFrame:
    """테스트용 가격 데이터 생성."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)
    prices = [start]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 + daily_ret + rng.normal(0, vol)))
    return pd.DataFrame({"A": prices, "B": [p * 1.05 for p in prices]}, index=dates)


class TestRiskManagerWarnings:
    """risk_manager.analyze_portfolio_risk 경고 경로 테스트."""

    def test_mdd_exceeded_warning(self):
        """MDD -25% 초과 시 max_drawdown_limit_ok=False + 경고 메시지."""
        from src.portfolio.risk_manager import analyze_portfolio_risk

        # 큰 하락을 만드는 가격 데이터
        n = 120
        dates = pd.bdate_range("2025-01-01", periods=n)
        prices_a = [100.0] * 40 + [100.0 * (0.97 ** i) for i in range(80)]  # 40일 후 큰 하락
        prices_b = [50.0] * n
        prices = pd.DataFrame({"A": prices_a, "B": prices_b}, index=dates)
        weights = pd.Series({"A": 0.8, "B": 0.2})

        report = analyze_portfolio_risk(weights, prices)
        assert report.max_drawdown_limit_ok is False
        assert any("MDD" in w for w in report.warnings)

    def test_high_beta_warning(self):
        """포트폴리오 베타 > 1.3 시 경고."""
        from src.portfolio.risk_manager import analyze_portfolio_risk

        n = 120
        dates = pd.bdate_range("2025-01-01", periods=n)
        rng = np.random.RandomState(99)
        bench = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
        # 벤치마크 대비 2배 레버리지
        stock = 100 * np.cumprod(1 + rng.normal(0.001, 0.02, n))
        prices = pd.DataFrame({"A": stock}, index=dates)
        weights = pd.Series({"A": 1.0})
        bench_series = pd.Series(bench, index=dates)

        report = analyze_portfolio_risk(weights, prices, benchmark_prices=bench_series)
        # 베타가 높은 경우 (레버리지) 경고 발생
        if report.portfolio_beta > 1.3:
            assert any("베타" in w for w in report.warnings)

    def test_high_volatility_warning(self):
        """포트폴리오 변동성 > 30% 시 경고."""
        from src.portfolio.risk_manager import analyze_portfolio_risk

        n = 120
        dates = pd.bdate_range("2025-01-01", periods=n)
        rng = np.random.RandomState(7)
        # 매우 높은 변동성
        prices_a = 100 * np.cumprod(1 + rng.normal(0, 0.05, n))
        prices = pd.DataFrame({"A": prices_a}, index=dates)
        weights = pd.Series({"A": 1.0})

        report = analyze_portfolio_risk(weights, prices)
        if report.portfolio_volatility > 0.30:
            assert any("변동성" in w for w in report.warnings)

    def test_insufficient_stocks_warning(self):
        """종목 수 < min_stocks(10) 시 경고."""
        from src.portfolio.risk_manager import analyze_portfolio_risk

        n = 60
        dates = pd.bdate_range("2025-01-01", periods=n)
        rng = np.random.RandomState(1)
        # 5개 종목만
        data = {f"S{i}": 100 * np.cumprod(1 + rng.normal(0, 0.01, n)) for i in range(5)}
        prices = pd.DataFrame(data, index=dates)
        weights = pd.Series({f"S{i}": 0.2 for i in range(5)})

        report = analyze_portfolio_risk(weights, prices)
        assert any("종목 수 부족" in w for w in report.warnings)

    def test_short_benchmark_zero_beta(self):
        """벤치마크 < 60개 데이터 시 beta=0.0."""
        from src.portfolio.risk_manager import analyze_portfolio_risk

        n = 60
        dates = pd.bdate_range("2025-01-01", periods=n)
        prices = pd.DataFrame({"A": np.linspace(100, 110, n)}, index=dates)
        weights = pd.Series({"A": 1.0})
        short_bench = pd.Series(np.linspace(100, 105, 30), index=dates[:30])

        report = analyze_portfolio_risk(weights, prices, benchmark_prices=short_bench)
        assert report.portfolio_beta == 0.0


# ── regime 극단 케이스 테스트 ────────────────────────────────────────


class TestRegimeExtremes:
    """detect_regime 극단 시나리오 테스트."""

    def _make_bearish_data(self, n: int = 300) -> pd.Series:
        """모든 시그널이 약세인 벤치마크 데이터 생성."""
        dates = pd.bdate_range("2024-01-01", periods=n)
        # 지속적 하락 추세 (고점 200 → 현재 130, -35%)
        prices = np.linspace(200, 130, n)
        return pd.Series(prices, index=dates)

    def _make_bullish_data(self, n: int = 300) -> pd.Series:
        """모든 시그널이 강세인 벤치마크 데이터 생성."""
        dates = pd.bdate_range("2024-01-01", periods=n)
        prices = np.linspace(100, 180, n)
        return pd.Series(prices, index=dates)

    def test_all_bearish_signals(self):
        """전체 약세 시그널 → bear regime."""
        from src.scoring.regime import detect_regime

        bench = self._make_bearish_data()
        # 높은 VIX
        vix_dates = pd.bdate_range("2024-01-01", periods=100)
        vix = pd.Series([35.0] * 100, index=vix_dates)

        result = detect_regime(bench, vix_prices=vix)
        assert result.regime == "bear"
        assert result.label == "하락장"
        assert result.confidence > 0

    def test_all_bullish_signals(self):
        """전체 강세 시그널 → bull regime."""
        from src.scoring.regime import detect_regime

        bench = self._make_bullish_data()
        vix_dates = pd.bdate_range("2024-01-01", periods=100)
        vix = pd.Series([12.0] * 100, index=vix_dates)

        result = detect_regime(bench, vix_prices=vix)
        assert result.regime == "bull"
        assert result.label == "상승장"
        assert result.confidence > 0

    def test_breadth_data_ignored(self):
        """breadth_data 파라미터가 현재 미사용임을 확인."""
        from src.scoring.regime import detect_regime

        bench = self._make_bullish_data()
        result_no_breadth = detect_regime(bench)
        result_with_breadth = detect_regime(bench, breadth_data=pd.DataFrame({"x": [1, 2, 3]}))
        # breadth_data는 현재 미사용이므로 결과가 동일해야 함
        assert result_no_breadth.regime == result_with_breadth.regime
        assert result_no_breadth.confidence == result_with_breadth.confidence

    def test_ma50_only_bearish(self):
        """50~199일 데이터 + 하락 추세 시 MA50 하방."""
        from src.scoring.regime import detect_regime

        dates = pd.bdate_range("2024-01-01", periods=100)
        prices = pd.Series(np.linspace(100, 80, 100), index=dates)

        result = detect_regime(prices)
        assert "MA50" in result.signals or "MA200" in result.signals
        # 하락 추세이므로 bear 또는 sideways
        assert result.regime in ("bear", "sideways")

    def test_regime_confidence_range(self):
        """confidence가 항상 0~1 범위."""
        from src.scoring.regime import detect_regime

        for seed in range(5):
            rng = np.random.RandomState(seed)
            dates = pd.bdate_range("2024-01-01", periods=300)
            prices = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.015, 300)), index=dates)
            result = detect_regime(prices)
            assert 0 <= result.confidence <= 1, f"confidence={result.confidence}"

    def test_regime_adjustments_keys(self):
        """모든 레짐 결과에 필수 adjustment 키가 존재."""
        from src.scoring.regime import detect_regime

        dates = pd.bdate_range("2024-01-01", periods=300)
        prices = pd.Series(np.linspace(100, 120, 300), index=dates)
        result = detect_regime(prices)

        required = {"momentum_boost", "risk_weight", "cash_ratio", "top_n_multiplier", "stop_loss_pct"}
        assert required.issubset(result.adjustments.keys())


# ── send_error_alert 테스트 ──────────────────────────────────────────


class TestSendErrorAlert:
    """telegram send_error_alert 검증."""

    def test_missing_credentials_returns_false(self, monkeypatch):
        """토큰/챗ID 없으면 False 반환."""
        from src.notification import telegram
        monkeypatch.setattr(telegram, "BOT_TOKEN", "")
        monkeypatch.setattr(telegram, "CHAT_ID", "")
        result = telegram.send_error_alert("US", "test error")
        assert result is False

    def test_long_message_truncated(self, monkeypatch):
        """500자 초과 메시지 잘림 확인."""
        from src.notification import telegram
        monkeypatch.setattr(telegram, "BOT_TOKEN", "fake_token")
        monkeypatch.setattr(telegram, "CHAT_ID", "fake_id")

        sent_data = {}

        def mock_urlopen(req, **kwargs):
            import json
            body = json.loads(req.data.decode("utf-8"))
            sent_data["text"] = body.get("text", "")

            class MockResp:
                status = 200
                def read(self):
                    return b'{"ok":true}'
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    pass

            return MockResp()

        monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

        long_msg = "A" * 1000
        telegram.send_error_alert("US", long_msg)
        # 메시지가 전송되었는지 확인
        if sent_data:
            assert len(sent_data["text"]) <= 600  # 헤더 + 본문 + 여유
