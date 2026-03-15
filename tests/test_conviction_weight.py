"""conviction_weight 엣지 케이스 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.constructor import PortfolioConstructor


def _make_constructor(top_n: int = 5) -> PortfolioConstructor:
    """top_n을 지정한 PortfolioConstructor 생성 (config 파일 우회)."""
    import tempfile, os, yaml
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.dump({"top_n": top_n}, f)
        path = f.name
    try:
        return PortfolioConstructor(config_path=path)
    finally:
        os.unlink(path)


def _make_scored(tickers: list[str], scores: list[float]) -> pd.DataFrame:
    """composite_score + rank가 포함된 DataFrame 생성."""
    df = pd.DataFrame({"composite_score": scores}, index=tickers)
    df["rank"] = df["composite_score"].rank(ascending=False).astype(int)
    return df


def _make_prices(tickers: list[str], n_days: int = 60, vol: float = 0.02) -> pd.DataFrame:
    """테스트용 가격 DataFrame (일별, 정규분포 수익률)."""
    np.random.seed(42)
    idx = pd.bdate_range("2025-01-01", periods=n_days)
    data = {}
    for tk in tickers:
        rets = np.random.normal(0, vol, n_days)
        data[tk] = (1 + rets).cumprod() * 100
    return pd.DataFrame(data, index=idx)


class TestConvictionWeightBasic:
    """기본 동작 테스트."""

    def test_returns_weights_summing_to_one(self):
        tickers = [f"T{i}" for i in range(5)]
        scored = _make_scored(tickers, [80, 70, 60, 50, 40])
        prices = _make_prices(tickers)
        pc = _make_constructor(5)
        result = pc.conviction_weight(scored, prices)
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_higher_score_lower_vol_gets_more_weight(self):
        """높은 점수 + 낮은 변동성 → 높은 비중."""
        tickers = ["HIGH", "LOW"]
        scored = _make_scored(tickers, [90, 30])
        # HIGH: 낮은 변동성, LOW: 높은 변동성
        np.random.seed(42)
        idx = pd.bdate_range("2025-01-01", periods=60)
        prices = pd.DataFrame({
            "HIGH": (1 + np.random.normal(0, 0.005, 60)).cumprod() * 100,
            "LOW": (1 + np.random.normal(0, 0.05, 60)).cumprod() * 100,
        }, index=idx)
        pc = _make_constructor(2)
        result = pc.conviction_weight(scored, prices)
        assert result.loc["HIGH", "weight"] > result.loc["LOW", "weight"]


class TestConvictionWeightFallbacks:
    """fallback 경로 테스트."""

    def test_none_prices_fallback_to_score_weight(self):
        tickers = [f"T{i}" for i in range(3)]
        scored = _make_scored(tickers, [80, 60, 40])
        pc = _make_constructor(3)
        result = pc.conviction_weight(scored, prices=None)
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_empty_prices_fallback(self):
        tickers = [f"T{i}" for i in range(3)]
        scored = _make_scored(tickers, [80, 60, 40])
        pc = _make_constructor(3)
        result = pc.conviction_weight(scored, prices=pd.DataFrame())
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_prices_missing_tickers(self):
        """가격 데이터에 없는 종목 → vol_series 비어서 score_weight fallback."""
        scored = _make_scored(["A", "B"], [80, 60])
        prices = _make_prices(["X", "Y"])  # 관련 없는 티커
        pc = _make_constructor(2)
        result = pc.conviction_weight(scored, prices)
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_short_price_history(self):
        """20일 미만 가격 → vol 계산 불가 → fallback."""
        tickers = ["A", "B"]
        scored = _make_scored(tickers, [80, 60])
        prices = _make_prices(tickers, n_days=10)
        pc = _make_constructor(2)
        result = pc.conviction_weight(scored, prices)
        assert abs(result["weight"].sum() - 1.0) < 1e-6


class TestConvictionWeightEdgeCases:
    """엣지 케이스."""

    def test_nan_composite_score(self):
        """NaN composite_score → 0으로 대체, 크래시 없음."""
        scored = pd.DataFrame(
            {"composite_score": [80, float("nan"), 60]},
            index=["A", "B", "C"],
        )
        scored["rank"] = [1, 3, 2]
        prices = _make_prices(["A", "B", "C"])
        pc = _make_constructor(3)
        result = pc.conviction_weight(scored, prices)
        assert result.loc["B", "weight"] == 0.0 or pd.notna(result.loc["B", "weight"])
        assert abs(result["weight"].sum() - 1.0) < 1e-6

    def test_all_zero_scores(self):
        """모든 점수 0 → equal weight fallback."""
        tickers = ["A", "B", "C"]
        scored = _make_scored(tickers, [0, 0, 0])
        prices = _make_prices(tickers)
        pc = _make_constructor(3)
        result = pc.conviction_weight(scored, prices)
        # equal weight: 각 ~0.333
        for w in result["weight"]:
            assert abs(w - 1/3) < 0.01

    def test_empty_scored(self):
        """빈 scored DataFrame → 빈 결과."""
        scored = pd.DataFrame({"composite_score": pd.Series(dtype=float), "rank": pd.Series(dtype=int)})
        pc = _make_constructor(5)
        result = pc.conviction_weight(scored)
        assert result.empty

    def test_constant_price_vol_clipped(self):
        """상수 가격 → vol=0 → clip(0.05) 적용."""
        tickers = ["A", "B"]
        scored = _make_scored(tickers, [80, 60])
        idx = pd.bdate_range("2025-01-01", periods=60)
        prices = pd.DataFrame({"A": [100.0]*60, "B": [50.0]*60}, index=idx)
        pc = _make_constructor(2)
        result = pc.conviction_weight(scored, prices)
        assert abs(result["weight"].sum() - 1.0) < 1e-6
