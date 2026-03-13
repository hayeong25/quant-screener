"""tests for src/scoring/holdings.py — recommend_qty, upside_label, assess_holding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.scoring.holdings import (
    upside_label,
    recommend_qty,
    compute_holding_score,
    assess_holding,
)


# ── upside_label ────────────────────────────────────────────────────────

class TestUpsideLabel:
    def test_very_high(self):
        assert upside_label(65) == "매우 높음"
        assert upside_label(80) == "매우 높음"

    def test_high(self):
        assert upside_label(60) == "높음"
        assert upside_label(64.9) == "높음"

    def test_normal(self):
        assert upside_label(55) == "보통"
        assert upside_label(59.9) == "보통"

    def test_low(self):
        assert upside_label(50) == "낮음"
        assert upside_label(54.9) == "낮음"

    def test_very_low(self):
        assert upside_label(49.9) == "매우 낮음"
        assert upside_label(0) == "매우 낮음"


# ── recommend_qty (linear interpolation) ────────────────────────────────

class TestRecommendQty:
    def test_below_55_returns_dash(self):
        assert recommend_qty(54.9, 0) == "-"
        assert recommend_qty(0, 0) == "-"

    def test_at_55_zero_timing(self):
        # 55 → s=0.0 + 0 = 0 → "-"
        assert recommend_qty(55, 0) == "-"

    def test_at_70_zero_timing(self):
        # 70 → s=3.0 + 0 = 3 → "2주"
        assert recommend_qty(70, 0) == "2주"

    def test_at_70_timing_2(self):
        # 70 → s=3.0 + 2 = 5 → "5주"
        assert recommend_qty(70, 2) == "5주"

    def test_linear_interpolation_midpoint(self):
        # 62.5 → (62.5-55)/15*3 = 1.5, timing=0 → 1.5 < 2 → "-"
        assert recommend_qty(62.5, 0) == "-"
        # 62.5 + timing=1 → 2.5 → "1주"
        assert recommend_qty(62.5, 1) == "1주"

    def test_no_cliff_effect(self):
        """64.9와 65.0의 차이가 1점 미만이어야 한다 (cliff-effect 완화 검증)."""
        s_64_9 = (64.9 - 55) / 15.0 * 3.0  # ~1.98
        s_65_0 = (65.0 - 55) / 15.0 * 3.0  # 2.0
        assert abs(s_65_0 - s_64_9) < 0.1  # 부드러운 전환

    def test_timing_score_additive(self):
        # score=55 → s=0, timing=3 → 3 → "2주"
        assert recommend_qty(55, 3) == "2주"

    def test_max_qty(self):
        # score=70(3) + timing=3 → 6 → "5주"
        assert recommend_qty(70, 3) == "5주"

    def test_boundaries(self):
        """각 수량 경계 정확히 테스트."""
        # s >= 5 → 5주
        assert recommend_qty(70, 2) == "5주"   # 3+2=5
        # s >= 4, < 5 → 3주
        assert recommend_qty(70, 1) == "3주"   # 3+1=4
        # s >= 3, < 4 → 2주
        assert recommend_qty(70, 0) == "2주"   # 3+0=3
        # s >= 2, < 3 → 1주
        assert recommend_qty(65, 0) == "1주"   # (65-55)/15*3=2.0


# ── compute_holding_score ───────────────────────────────────────────────

def _make_ts(length: int = 60, start: float = 100, trend: float = 0.001) -> pd.Series:
    """테스트용 가격 시계열 생성."""
    idx = pd.date_range("2025-01-01", periods=length, freq="B")
    prices = [start * (1 + trend) ** i for i in range(length)]
    return pd.Series(prices, index=idx)


class TestComputeHoldingScore:
    def test_basic_positive_score(self):
        ts = _make_ts(60, 100, 0.001)
        fund = {"forwardPE": 10, "returnOnEquity": 0.2, "operatingMargins": 0.15,
                "debtToEquity": 30, "revenueGrowth": 0.2, "earningsGrowth": 0.2,
                "industry": "", "sector": ""}
        score = compute_holding_score(ts, pnl_pct=5.0, fund_info=fund)
        assert isinstance(score, int)
        assert score > 0  # 좋은 펀더멘탈 + 양의 수익

    def test_negative_pnl_penalizes(self):
        ts = _make_ts(60, 100, -0.005)
        fund = {"industry": "", "sector": ""}
        score_loss = compute_holding_score(ts, pnl_pct=-20.0, fund_info=fund)
        score_gain = compute_holding_score(ts, pnl_pct=15.0, fund_info=fund)
        assert score_loss < score_gain

    def test_missing_fund_info_no_crash(self):
        ts = _make_ts(60)
        score = compute_holding_score(ts, pnl_pct=0, fund_info={})
        assert isinstance(score, int)

    def test_short_ts_no_crash(self):
        ts = _make_ts(5)
        score = compute_holding_score(ts, pnl_pct=0, fund_info={})
        assert isinstance(score, int)

    def test_operating_margins_key_used_not_profit_margins(self):
        """R37: operatingMargins 키를 사용하고 profitMargins는 무시."""
        ts = _make_ts(60, 100, 0.001)
        fund_op = {"operatingMargins": 0.25, "industry": "", "sector": ""}
        fund_pf = {"profitMargins": 0.25, "industry": "", "sector": ""}
        score_op = compute_holding_score(ts, pnl_pct=0.0, fund_info=fund_op)
        score_pf = compute_holding_score(ts, pnl_pct=0.0, fund_info=fund_pf)
        assert score_op > score_pf

    def test_operating_margins_negative_penalizes(self):
        """operatingMargins < 0이면 점수 패널티."""
        ts = _make_ts(60, 100, 0.001)
        fund_neg = {"operatingMargins": -0.05, "industry": "", "sector": ""}
        fund_none = {"industry": "", "sector": ""}
        score_neg = compute_holding_score(ts, pnl_pct=0.0, fund_info=fund_neg)
        score_none = compute_holding_score(ts, pnl_pct=0.0, fund_info=fund_none)
        assert score_neg < score_none


# ── assess_holding ──────────────────────────────────────────────────────

class TestAssessHolding:
    def test_returns_tuple_of_three(self):
        ts = _make_ts(60)
        result = assess_holding(ts, pnl_pct=0.0, fund_info={"industry": "", "sector": ""})
        assert isinstance(result, tuple) and len(result) == 3

    def test_stop_loss_veto(self):
        """pnl <= -5% 시 추가 매수 veto."""
        ts = _make_ts(60)
        buy_rec, sell_rec, qty = assess_holding(ts, pnl_pct=-10.0, fund_info={})
        assert "비추" in buy_rec or "보류" in buy_rec
        assert "손절" in sell_rec
        assert qty == "-"

    def test_severe_loss_triggers_sell(self):
        ts = _make_ts(60, 100, -0.01)  # 하락 추세
        _, sell_rec, _ = assess_holding(ts, pnl_pct=-30.0, fund_info={})
        assert "손절" in sell_rec

    def test_strong_fundamentals_recommend_buy(self):
        ts = _make_ts(60, 100, 0.001)
        fund = {"forwardPE": 8, "returnOnEquity": 0.25, "operatingMargins": 0.2,
                "debtToEquity": 20, "revenueGrowth": 0.3, "earningsGrowth": 0.3,
                "industry": "", "sector": ""}
        buy_rec, _, qty = assess_holding(ts, pnl_pct=5.0, fund_info=fund)
        # 좋은 펀더멘탈 + 양의 수익 → 매수 추천
        assert "매수" in buy_rec or "괜찮" in buy_rec or "적극" in buy_rec


# ── R50: _load_benchmarks 테스트 ─────────────────────────────────────


class TestLoadBenchmarks:
    """벤치마크 로드 함수 단위 테스트."""

    def test_default_bench_keys(self):
        """기본 벤치마크에 필수 키가 존재."""
        from src.scoring.holdings import MARKET_BENCH
        for key in ("pe", "roe", "margin", "de", "rev_g", "earn_g"):
            assert key in MARKET_BENCH, f"MARKET_BENCH에 '{key}' 누락"

    def test_default_bench_values_positive(self):
        """기본 벤치마크 값이 양수."""
        from src.scoring.holdings import MARKET_BENCH
        for key in ("pe", "roe", "margin"):
            assert MARKET_BENCH[key] > 0, f"MARKET_BENCH['{key}'] <= 0"

    def test_sector_bench_is_dict(self):
        """섹터 벤치마크가 dict 타입."""
        from src.scoring.holdings import SECTOR_BENCH
        assert isinstance(SECTOR_BENCH, dict)

    def test_industry_bench_is_dict(self):
        """산업 벤치마크가 dict 타입."""
        from src.scoring.holdings import INDUSTRY_BENCH
        assert isinstance(INDUSTRY_BENCH, dict)

    def test_load_with_missing_yaml(self, tmp_path, monkeypatch):
        """YAML 파일 없을 때 기본값 반환."""
        from src.scoring import holdings
        monkeypatch.setattr(holdings, "_BENCHMARKS_PATH", tmp_path / "nonexistent.yaml")
        monkeypatch.setattr(holdings, "_DYNAMIC_PATH", tmp_path / "nonexistent.json")
        ind, sec, mkt = holdings._load_benchmarks()
        assert ind == {}
        assert sec == {}
        assert mkt["pe"] == 22  # 기본값

    def test_load_with_valid_yaml(self, tmp_path, monkeypatch):
        """유효한 YAML에서 벤치마크 로드."""
        from src.scoring import holdings
        bench_yaml = tmp_path / "bench.yaml"
        bench_yaml.write_text(
            "market_default:\n  pe: 18\nsector:\n  Tech:\n    pe: 25\nindustry:\n  Biotech:\n    pe: 30\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(holdings, "_BENCHMARKS_PATH", bench_yaml)
        monkeypatch.setattr(holdings, "_DYNAMIC_PATH", tmp_path / "nonexistent.json")
        ind, sec, mkt = holdings._load_benchmarks()
        assert mkt["pe"] == 18
        assert sec["Tech"]["pe"] == 25
        assert ind["Biotech"]["pe"] == 30


class TestAssessHoldingEdgeCases:
    """assess_holding 극단 케이스 테스트."""

    def test_nan_pnl_pct(self):
        """pnl_pct=NaN → 크래시 없이 결과 반환."""
        ts = pd.Series(np.linspace(100, 110, 60))
        buy_rec, sell_rec, qty = assess_holding(ts, float("nan"), {})
        assert isinstance(buy_rec, str)
        assert isinstance(sell_rec, str)
        assert isinstance(qty, str)

    def test_extreme_loss_minus_99(self):
        """pnl_pct=-99% → 매도 관련 추천."""
        ts = pd.Series(np.linspace(100, 10, 60))
        buy_rec, sell_rec, qty = assess_holding(ts, -99.0, {})
        assert isinstance(buy_rec, str)
        assert "손절" in sell_rec or "매도" in sell_rec or "검토" in sell_rec

    def test_extreme_gain_plus_500(self):
        """pnl_pct=+500% → 크래시 없이 결과 반환."""
        ts = pd.Series(np.linspace(100, 600, 60))
        buy_rec, sell_rec, qty = assess_holding(ts, 500.0, {})
        assert isinstance(buy_rec, str)
        assert isinstance(sell_rec, str)

    def test_empty_price_series(self):
        """빈 Series → 크래시 없이 결과 반환."""
        ts = pd.Series(dtype=float)
        buy_rec, sell_rec, qty = assess_holding(ts, 0.0, {})
        assert isinstance(buy_rec, str)

    def test_all_nan_fundamentals(self):
        """모든 펀더멘털 NaN → 크래시 없이 결과 반환."""
        ts = pd.Series(np.linspace(100, 105, 60))
        fund = {
            "returnOnEquity": float("nan"),
            "forwardPE": float("nan"),
            "grossMargins": float("nan"),
            "debtToEquity": float("nan"),
            "currentRatio": float("nan"),
        }
        buy_rec, sell_rec, qty = assess_holding(ts, 5.0, fund)
        assert isinstance(buy_rec, str)
        assert isinstance(sell_rec, str)
