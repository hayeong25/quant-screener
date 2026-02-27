"""run_screener.py 순수 함수 테스트."""

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.run_screener import _safe_float, apply_universe_filter


class TestSafeFloat:
    """_safe_float 변환 테스트."""

    def test_normal_int(self):
        assert _safe_float(123) == 123.0

    def test_normal_float(self):
        assert _safe_float(3.14) == pytest.approx(3.14)

    def test_none_returns_none(self):
        assert _safe_float(None) is None

    def test_nan_returns_none(self):
        assert _safe_float(float("nan")) is None

    def test_np_nan_returns_none(self):
        assert _safe_float(np.nan) is None

    def test_string_number(self):
        assert _safe_float("42.5") == pytest.approx(42.5)

    def test_non_numeric_string(self):
        assert _safe_float("abc") is None

    def test_empty_string(self):
        assert _safe_float("") is None

    def test_zero(self):
        assert _safe_float(0) == 0.0

    def test_negative(self):
        assert _safe_float(-999.99) == pytest.approx(-999.99)

    def test_inf(self):
        result = _safe_float(float("inf"))
        assert result == float("inf")


class TestApplyUniverseFilter:
    """유니버스 필터링 테스트."""

    @pytest.fixture
    def mock_config(self, tmp_path):
        cfg = {
            "filters": {
                "min_market_cap": 1_000_000_000,  # $1B
                "min_price": 5.0,
                "min_listing_days": 60,
                "min_avg_daily_volume": 1_000_000,
            },
            "exclude_types": ["ETF"],
            "exclude_sectors": ["Utilities"],
        }
        path = tmp_path / "universe.yaml"
        with open(path, "w") as f:
            yaml.dump(cfg, f)
        return str(path)

    @pytest.fixture
    def sample_data(self):
        tickers = ["AAPL", "TINY", "PENNY", "SPY_ETF", "UTIL", "NEW"]
        factor_df = pd.DataFrame(
            {"pe_ratio": [15, 25, 10, 12, 20, 30],
             "sector": ["Tech", "Tech", "Finance", "Tech", "Utilities", "Health"]},
            index=tickers,
        )
        fundamentals = pd.DataFrame(
            {"marketCap": [2.8e12, 500e6, 5e9, 50e9, 10e9, 2e9],
             "quoteType": ["EQUITY", "EQUITY", "EQUITY", "ETF", "EQUITY", "EQUITY"],
             "averageVolume": [1e7, 1e5, 1e6, 5e6, 2e6, 500]},
            index=tickers,
        )
        dates = pd.date_range("2024-01-01", periods=100)
        close_prices = pd.DataFrame(
            {t: np.random.uniform(10, 200, 100) for t in tickers},
            index=dates,
        )
        # PENNY: 가격 $3 → min_price 필터 걸림
        close_prices["PENNY"] = 3.0
        # NEW: 30일만 데이터 → min_listing 필터
        close_prices.loc[dates[:70], "NEW"] = np.nan
        return factor_df, fundamentals, close_prices

    def test_market_cap_filter(self, mock_config, sample_data):
        """$1B 미만 시총은 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "TINY" not in result.index  # 500M < 1B

    def test_penny_stock_filter(self, mock_config, sample_data):
        """$5 미만 종목 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "PENNY" not in result.index

    def test_etf_excluded(self, mock_config, sample_data):
        """ETF 유형 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "SPY_ETF" not in result.index

    def test_sector_excluded(self, mock_config, sample_data):
        """Utilities 섹터 제외."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "UTIL" not in result.index

    def test_good_stock_passes(self, mock_config, sample_data):
        """조건 충족 종목은 통과."""
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, mock_config)
        assert "AAPL" in result.index

    def test_empty_config_no_filter(self, tmp_path, sample_data):
        """빈 설정 → 필터 없음."""
        path = tmp_path / "empty.yaml"
        path.write_text("{}", encoding="utf-8")
        factor_df, fundamentals, close_prices = sample_data
        result = apply_universe_filter(factor_df, fundamentals, close_prices, str(path))
        assert len(result) == len(factor_df)

    def test_kr_market_fx_scaling(self, tmp_path, sample_data):
        """KR 시장은 FX 환율 1400 적용."""
        cfg = {"filters": {"min_market_cap": 1_000_000_000}}  # $1B → ₩1.4T
        path = tmp_path / "kr.yaml"
        with open(path, "w") as f:
            yaml.dump(cfg, f)
        factor_df, fundamentals, close_prices = sample_data
        # KR 모드에서 min_mcap = $1B × 1400 = 1.4T → AAPL(2.8T)만 통과
        result = apply_universe_filter(factor_df, fundamentals, close_prices, str(path), market="KR")
        assert "AAPL" in result.index
        assert "TINY" not in result.index  # 500M < 1.4T
