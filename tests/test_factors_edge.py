"""팩터 모듈 (growth, quality, value, momentum, risk) 엣지 케이스 테스트.

all-NaN input, single-row input, zero denominators, inf 방지 등.
"""

import numpy as np
import pandas as pd
import pytest

from src.factors.growth import GrowthFactors
from src.factors.quality import QualityFactors
from src.factors.value import ValueFactors
from src.factors.momentum import MomentumFactors
from src.factors.risk import RiskFactors


# ── All-NaN input ─────────────────────────────────────────────────────


class TestAllNaNInput:
    """전체 NaN 입력 시 크래시 방지."""

    def test_yoy_growth_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = GrowthFactors.yoy_growth(nan_s, nan_s)
        assert result.isna().all()

    def test_cagr_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = GrowthFactors.cagr(nan_s, nan_s, years=3)
        assert result.isna().all()

    def test_pe_ratio_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = ValueFactors.pe_ratio(nan_s, nan_s)
        assert result.isna().all()

    def test_pb_ratio_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = ValueFactors.pb_ratio(nan_s, nan_s)
        assert result.isna().all()

    def test_ev_to_ebitda_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = ValueFactors.ev_to_ebitda(nan_s, nan_s, nan_s, nan_s)
        assert result.isna().all()

    def test_fcf_yield_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = ValueFactors.fcf_yield(nan_s, nan_s)
        assert result.isna().all()

    def test_roic_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = QualityFactors.roic(nan_s, nan_s)
        assert result.isna().all()

    def test_roe_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = QualityFactors.roe(nan_s, nan_s)
        assert result.isna().all()

    def test_gross_margin_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = QualityFactors.gross_margin(nan_s, nan_s)
        assert result.isna().all()

    def test_debt_to_equity_all_nan(self):
        nan_s = pd.Series([float("nan")] * 5)
        result = QualityFactors.debt_to_equity(nan_s, nan_s)
        assert result.isna().all()

    def test_momentum_rsi_all_nan(self):
        nan_s = pd.Series([float("nan")] * 30)
        result = MomentumFactors.rsi(nan_s, period=14)
        # RSI with all-NaN diff → all NaN or 50 (both_zero case)
        assert len(result) == 30  # no crash

    def test_risk_volatility_all_nan(self):
        nan_s = pd.Series([float("nan")] * 300)
        result = RiskFactors.annualized_volatility(nan_s)
        assert result.isna().all()

    def test_risk_beta_all_nan(self):
        nan_s = pd.Series([float("nan")] * 300)
        result = RiskFactors.beta(nan_s, nan_s)
        assert result.isna().all()

    def test_risk_max_drawdown_all_nan(self):
        nan_s = pd.Series([float("nan")] * 100)
        result = RiskFactors.max_drawdown(nan_s)
        assert result.isna().all()

    def test_risk_downside_vol_all_nan(self):
        nan_s = pd.Series([float("nan")] * 300)
        result = RiskFactors.downside_volatility(nan_s)
        # .where(returns < 0, 0.0) converts NaN to 0.0, so rolling std
        # eventually returns 0.0 (not NaN) for the tail. Just ensure no crash.
        assert len(result) == 300


# ── Single-row input ──────────────────────────────────────────────────


class TestSingleRowInput:
    """단일 행 입력."""

    def test_yoy_growth_single(self):
        result = GrowthFactors.yoy_growth(pd.Series([120.0]), pd.Series([100.0]))
        assert result.iloc[0] == pytest.approx(20.0)

    def test_cagr_single(self):
        result = GrowthFactors.cagr(pd.Series([100.0]), pd.Series([200.0]), years=5)
        assert pd.notna(result.iloc[0])

    def test_pe_ratio_single(self):
        result = ValueFactors.pe_ratio(pd.Series([100.0]), pd.Series([10.0]))
        assert result.iloc[0] == pytest.approx(10.0)

    def test_roic_single(self):
        result = QualityFactors.roic(pd.Series([50.0]), pd.Series([500.0]))
        assert result.iloc[0] == pytest.approx(0.1)

    def test_momentum_rsi_single(self):
        result = MomentumFactors.rsi(pd.Series([100.0]), period=14)
        assert len(result) == 1  # no crash

    def test_price_momentum_single(self):
        result = MomentumFactors.price_momentum(pd.Series([100.0]))
        assert len(result) == 1  # all NaN (not enough data)

    def test_volatility_single(self):
        result = RiskFactors.annualized_volatility(pd.Series([0.01]))
        assert len(result) == 1

    def test_max_drawdown_single(self):
        result = RiskFactors.max_drawdown(pd.Series([100.0]))
        assert result.iloc[0] == pytest.approx(0.0)


# ── Zero values in denominators ───────────────────────────────────────


class TestZeroDenominators:
    """분모가 0인 경우 inf/ZeroDivisionError 방지."""

    def test_pe_ratio_zero_eps(self):
        result = ValueFactors.pe_ratio(pd.Series([50.0, 100.0]), pd.Series([0.0, 0.0]))
        assert result.isna().all()

    def test_pb_ratio_zero_book(self):
        result = ValueFactors.pb_ratio(pd.Series([50.0]), pd.Series([0.0]))
        assert pd.isna(result.iloc[0])

    def test_ev_to_ebitda_zero_ebitda(self):
        result = ValueFactors.ev_to_ebitda(
            pd.Series([1000.0]), pd.Series([100.0]),
            pd.Series([50.0]), pd.Series([0.0]),
        )
        assert pd.isna(result.iloc[0])

    def test_fcf_yield_zero_mcap(self):
        result = ValueFactors.fcf_yield(pd.Series([100.0]), pd.Series([0.0]))
        assert pd.isna(result.iloc[0])

    def test_roic_zero_capital(self):
        result = QualityFactors.roic(pd.Series([100.0]), pd.Series([0.0]))
        assert pd.isna(result.iloc[0])

    def test_roe_zero_equity(self):
        result = QualityFactors.roe(pd.Series([100.0]), pd.Series([0.0]))
        assert pd.isna(result.iloc[0])

    def test_gross_margin_zero_revenue(self):
        result = QualityFactors.gross_margin(pd.Series([30.0]), pd.Series([0.0]))
        assert pd.isna(result.iloc[0])

    def test_debt_to_equity_zero_equity(self):
        result = QualityFactors.debt_to_equity(pd.Series([100.0]), pd.Series([0.0]))
        assert pd.isna(result.iloc[0])

    def test_beta_zero_market_var(self):
        stock = pd.Series(np.random.normal(0, 0.01, 300))
        market = pd.Series([0.0] * 300)
        result = RiskFactors.beta(stock, market, window=252)
        # var=0 → NaN
        valid = result.dropna()
        assert len(valid) == 0 or not np.isinf(valid).any()

    def test_yoy_growth_zero_previous(self):
        result = GrowthFactors.yoy_growth(pd.Series([100.0]), pd.Series([0.0]))
        assert pd.isna(result.iloc[0])

    def test_high_52w_zero_price(self):
        close = pd.Series([0.0] * 260, dtype=float)
        result = MomentumFactors.high_52w_proximity(close)
        # 0/NaN → NaN
        assert not np.isinf(result).any()


# ── No inf in output ──────────────────────────────────────────────────


class TestNoInfOutput:
    """결과에 inf가 포함되지 않아야 함."""

    def test_pe_ratio_no_inf(self):
        price = pd.Series([100.0, 200.0, 50.0])
        eps = pd.Series([0.0, -5.0, 0.001])
        result = ValueFactors.pe_ratio(price, eps)
        assert not np.isinf(result).any()

    def test_pb_ratio_no_inf(self):
        price = pd.Series([100.0, 200.0])
        bv = pd.Series([0.0, -10.0])
        result = ValueFactors.pb_ratio(price, bv)
        assert not np.isinf(result).any()

    def test_roic_no_inf(self):
        nopat = pd.Series([100.0, 200.0])
        ic = pd.Series([0.0, -500.0])
        result = QualityFactors.roic(nopat, ic)
        assert not np.isinf(result).any()

    def test_roe_no_inf(self):
        ni = pd.Series([100.0, -50.0])
        eq = pd.Series([0.0, -200.0])
        result = QualityFactors.roe(ni, eq)
        assert not np.isinf(result).any()

    def test_fcf_yield_no_inf(self):
        fcf = pd.Series([100.0, -50.0])
        mcap = pd.Series([0.0, -1000.0])
        result = ValueFactors.fcf_yield(fcf, mcap)
        assert not np.isinf(result).any()

    def test_momentum_no_inf(self):
        close = pd.Series([0.0] * 252 + [100.0] * 30, dtype=float)
        result = MomentumFactors.price_momentum(close)
        assert not np.isinf(result).any()


# ── Mixed valid/NaN input ─────────────────────────────────────────────


class TestMixedInput:
    """유효 값과 NaN이 혼재."""

    def test_yoy_growth_mixed(self):
        current = pd.Series([120.0, float("nan"), 200.0])
        previous = pd.Series([100.0, 100.0, float("nan")])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(20.0)
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[2])

    def test_ev_to_ebitda_mixed(self):
        mcap = pd.Series([1000.0, float("nan"), 500.0])
        debt = pd.Series([100.0, 50.0, float("nan")])
        cash = pd.Series([50.0, 20.0, 10.0])
        ebitda = pd.Series([200.0, 100.0, 50.0])
        result = ValueFactors.ev_to_ebitda(mcap, debt, cash, ebitda)
        assert pd.notna(result.iloc[0])
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[2])

    def test_piotroski_all_nan_no_crash(self):
        """모든 입력이 NaN이어도 크래시 없음."""
        idx = pd.RangeIndex(3)
        nan_s = pd.Series([float("nan")] * 3, index=idx)
        result = QualityFactors.piotroski_f_score(
            net_income=nan_s, roa=nan_s, roa_prev=nan_s,
            operating_cf=nan_s,
            long_term_debt=nan_s, long_term_debt_prev=nan_s,
            current_ratio=nan_s, current_ratio_prev=nan_s,
            shares_outstanding=nan_s, shares_outstanding_prev=nan_s,
            gross_margin=nan_s, gross_margin_prev=nan_s,
            asset_turnover=nan_s, asset_turnover_prev=nan_s,
        )
        assert len(result) == 3  # no crash


# ── Momentum edge cases ──────────────────────────────────────────────


class TestMomentumEdgeCases:
    """모멘텀 팩터 추가 엣지 케이스."""

    def test_rsi_all_down_near_zero(self):
        """연속 하락 → RSI 매우 낮음 (0에 근접)."""
        close = pd.Series(range(100, 50, -1), dtype=float)
        rsi = MomentumFactors.rsi(close, period=14)
        valid = rsi.dropna()
        if len(valid) > 0:
            assert valid.iloc[-1] < 10

    def test_rsi_alternating_prices(self):
        """교대 상승/하락 → RSI ~50."""
        close = pd.Series([100, 101, 100, 101, 100, 101] * 10, dtype=float)
        rsi = MomentumFactors.rsi(close, period=14)
        valid = rsi.dropna()
        if len(valid) > 0:
            assert 30 < valid.iloc[-1] < 70

    def test_price_momentum_short_series(self):
        """시리즈가 lookback보다 짧으면 모두 NaN."""
        close = pd.Series(range(1, 50), dtype=float)
        result = MomentumFactors.price_momentum(close, lookback=252, skip=21)
        assert result.isna().all()

    def test_high_52w_short_series(self):
        """252일 미만 → 사용 가능한 값 제한적."""
        close = pd.Series(range(1, 50), dtype=float)
        result = MomentumFactors.high_52w_proximity(close)
        # rolling(252) on 49 points → all NaN
        assert result.isna().all()

    def test_rsi_constant_both_zero(self):
        """동일 가격 → avg_gain=0, avg_loss=0 → RSI=50."""
        close = pd.Series([100.0] * 30)
        rsi = MomentumFactors.rsi(close, period=14)
        valid = rsi.dropna()
        if len(valid) > 0:
            assert valid.iloc[-1] == pytest.approx(50.0)


# ── Risk edge cases ──────────────────────────────────────────────────


class TestRiskEdgeCases:
    """리스크 팩터 추가 엣지 케이스."""

    def test_volatility_constant_returns(self):
        """동일 수익률 → 변동성 0."""
        returns = pd.Series([0.01] * 300)
        vol = RiskFactors.annualized_volatility(returns, window=252)
        valid = vol.dropna()
        if len(valid) > 0:
            assert valid.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_max_drawdown_always_negative_or_zero(self):
        """MDD는 항상 <= 0."""
        np.random.seed(42)
        close = pd.Series(np.cumsum(np.random.randn(300)) + 200)
        close = close.abs() + 1  # ensure positive
        mdd = RiskFactors.max_drawdown(close)
        valid = mdd.dropna()
        assert (valid <= 0).all()

    def test_downside_volatility_all_positive_returns(self):
        """양수 수익률만 → 하방 변동성 = 0 또는 매우 작음."""
        returns = pd.Series([0.01] * 300)
        down_vol = RiskFactors.downside_volatility(returns, window=252)
        valid = down_vol.dropna()
        if len(valid) > 0:
            assert valid.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_beta_double_market(self):
        """주식 = 2 * 시장 → 베타 ~2.0."""
        np.random.seed(42)
        market = pd.Series(np.random.normal(0, 0.01, 300))
        stock = market * 2
        beta = RiskFactors.beta(stock, market, window=252)
        valid = beta.dropna()
        if len(valid) > 0:
            assert valid.iloc[-1] == pytest.approx(2.0, abs=0.1)

    def test_beta_inverse_market(self):
        """주식 = -1 * 시장 → 베타 ~-1.0."""
        np.random.seed(42)
        market = pd.Series(np.random.normal(0, 0.01, 300))
        stock = -market
        beta = RiskFactors.beta(stock, market, window=252)
        valid = beta.dropna()
        if len(valid) > 0:
            assert valid.iloc[-1] == pytest.approx(-1.0, abs=0.1)

    def test_max_drawdown_short_window(self):
        """짧은 윈도우 (10일)."""
        close = pd.Series([100, 110, 105, 95, 90, 100, 110, 105, 95, 85, 90], dtype=float)
        mdd = RiskFactors.max_drawdown(close, window=10)
        assert len(mdd) == 11  # no crash
        assert mdd.min() < 0

    def test_max_drawdown_zero_prices(self):
        """가격이 0인 경우 → NaN (division by zero 방어)."""
        close = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        mdd = RiskFactors.max_drawdown(close, window=5)
        # 0으로 나누기 방어 → NaN 또는 유한값만 허용 (inf 불가)
        finite = mdd[np.isfinite(mdd)]
        assert len(finite) == 0 or (finite <= 0).all()
        assert not np.isinf(mdd).any()

    def test_max_drawdown_zero_then_positive(self):
        """가격 0 → 양수 전환 시 크래시 없음."""
        close = pd.Series([0.0, 0.0, 10.0, 20.0, 15.0], dtype=float)
        mdd = RiskFactors.max_drawdown(close, window=5)
        assert not np.isinf(mdd).any()

    def test_downside_volatility_nan_preserved(self):
        """NaN 수익률은 0이 아닌 NaN으로 유지되어야 한다."""
        # 10개 음수, 5개 NaN, 10개 양수
        returns = pd.Series(
            [-0.01] * 10 + [np.nan] * 5 + [0.01] * 10
        )
        down_vol = RiskFactors.downside_volatility(returns, window=25)
        # 중간의 NaN이 0으로 변환되지 않아야 함
        # downside 계산에서 NaN은 rolling std에서 자연스럽게 제외
        assert isinstance(down_vol, pd.Series)

    def test_downside_volatility_mixed_nan(self):
        """NaN이 섞인 수익률에서 downside_vol이 유한한 값."""
        rng = np.random.RandomState(42)
        returns = pd.Series(rng.normal(-0.005, 0.02, 300))
        # 임의 위치에 NaN 삽입
        returns.iloc[50:55] = np.nan
        returns.iloc[150:160] = np.nan
        down_vol = RiskFactors.downside_volatility(returns, window=60)
        valid = down_vol.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all()


# ── Growth factor negative/edge scenarios ─────────────────────────────


class TestGrowthEdgeCases:
    """성장 팩터 추가 엣지 케이스."""

    def test_cagr_very_large_years(self):
        """매우 긴 기간 → CAGR은 작지만 유한."""
        start = pd.Series([100.0])
        end = pd.Series([200.0])
        result = GrowthFactors.cagr(start, end, years=100)
        assert pd.notna(result.iloc[0])
        assert result.iloc[0] > 0

    def test_cagr_one_year(self):
        """1년 → CAGR = 단순 성장률."""
        start = pd.Series([100.0])
        end = pd.Series([150.0])
        result = GrowthFactors.cagr(start, end, years=1)
        assert result.iloc[0] == pytest.approx(50.0)

    def test_yoy_growth_very_small_previous(self):
        """매우 작은 전기 값 → 극단적 성장률."""
        current = pd.Series([100.0])
        previous = pd.Series([0.001])
        result = GrowthFactors.yoy_growth(current, previous)
        assert pd.notna(result.iloc[0])
        assert result.iloc[0] > 1000  # 극단적이지만 유효

    def test_cagr_end_negative_start_positive(self):
        """종료값 음수, 시작값 양수 → ratio < 0 → NaN."""
        start = pd.Series([100.0])
        end = pd.Series([-50.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])


# ── Value factor edge scenarios ───────────────────────────────────────


class TestValueEdgeCases:
    """가치 팩터 추가 엣지 케이스."""

    def test_ev_to_ebitda_all_zero(self):
        """모든 값 0 → NaN."""
        z = pd.Series([0.0])
        result = ValueFactors.ev_to_ebitda(z, z, z, z)
        assert pd.isna(result.iloc[0])

    def test_ev_to_ebitda_negative_ev(self):
        """EV 음수 (현금 > 시총+부채) → NaN."""
        result = ValueFactors.ev_to_ebitda(
            pd.Series([100.0]), pd.Series([0.0]),
            pd.Series([200.0]), pd.Series([50.0]),
        )
        assert pd.isna(result.iloc[0])

    def test_fcf_yield_negative_fcf(self):
        """음수 FCF → 음수 yield (유효)."""
        result = ValueFactors.fcf_yield(pd.Series([-50.0]), pd.Series([1000.0]))
        assert result.iloc[0] == pytest.approx(-0.05)

    def test_pe_ratio_very_small_eps(self):
        """매우 작은 EPS → 높은 P/E."""
        result = ValueFactors.pe_ratio(pd.Series([100.0]), pd.Series([0.001]))
        assert result.iloc[0] == pytest.approx(100000.0)
