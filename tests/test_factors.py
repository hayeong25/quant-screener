"""팩터 계산 모듈 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.factors.value import ValueFactors
from src.factors.momentum import MomentumFactors
from src.factors.quality import QualityFactors
from src.factors.growth import GrowthFactors
from src.factors.risk import RiskFactors


class TestValueFactors:
    def test_pe_ratio(self):
        price = pd.Series([100.0, 200.0, 50.0])
        eps = pd.Series([10.0, 20.0, 5.0])
        result = ValueFactors.pe_ratio(price, eps)
        assert list(result) == [10.0, 10.0, 10.0]

    def test_pe_ratio_zero_eps(self):
        price = pd.Series([100.0])
        eps = pd.Series([0.0])
        result = ValueFactors.pe_ratio(price, eps)
        assert pd.isna(result.iloc[0])

    def test_fcf_yield(self):
        fcf = pd.Series([50.0, 100.0])
        mcap = pd.Series([1000.0, 2000.0])
        result = ValueFactors.fcf_yield(fcf, mcap)
        assert result.iloc[0] == pytest.approx(0.05)
        assert result.iloc[1] == pytest.approx(0.05)


class TestMomentumFactors:
    def test_rsi_range(self):
        np.random.seed(42)
        close = pd.Series(np.cumsum(np.random.randn(100)) + 100)
        rsi = MomentumFactors.rsi(close, period=14)
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()


class TestGrowthFactors:
    def test_yoy_growth(self):
        current = pd.Series([120.0, 200.0])
        previous = pd.Series([100.0, 100.0])
        result = GrowthFactors.yoy_growth(current, previous)
        assert result.iloc[0] == pytest.approx(20.0)
        assert result.iloc[1] == pytest.approx(100.0)

    def test_cagr(self):
        start = pd.Series([100.0])
        end = pd.Series([200.0])
        result = GrowthFactors.cagr(start, end, years=5)
        expected = (2.0 ** (1 / 5) - 1) * 100
        assert result.iloc[0] == pytest.approx(expected, rel=1e-4)

    def test_cagr_negative_start_returns_nan(self):
        """음수 시작값에서 CAGR은 NaN이어야 한다 (허위 양성 방지)."""
        start = pd.Series([-100.0, -200.0])
        end = pd.Series([-200.0, -100.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])
        assert pd.isna(result.iloc[1])

    def test_cagr_zero_start_returns_nan(self):
        """시작값 0에서 CAGR은 NaN이어야 한다."""
        start = pd.Series([0.0])
        end = pd.Series([100.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert pd.isna(result.iloc[0])


class TestValueFactorsNegative:
    def test_pe_negative_eps_returns_nan(self):
        price = pd.Series([50.0, 50.0])
        eps = pd.Series([-5.0, 5.0])
        result = ValueFactors.pe_ratio(price, eps)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == pytest.approx(10.0)

    def test_pb_negative_book_returns_nan(self):
        price = pd.Series([50.0, 50.0])
        bv = pd.Series([-10.0, 10.0])
        result = ValueFactors.pb_ratio(price, bv)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == pytest.approx(5.0)

    def test_ev_to_ebitda_negative_ev_returns_nan(self):
        mcap = pd.Series([100.0])
        debt = pd.Series([0.0])
        cash = pd.Series([200.0])
        ebitda = pd.Series([50.0])
        result = ValueFactors.ev_to_ebitda(mcap, debt, cash, ebitda)
        assert pd.isna(result.iloc[0])

    def test_ev_to_ebitda_negative_ebitda_returns_nan(self):
        mcap = pd.Series([1000.0])
        debt = pd.Series([100.0])
        cash = pd.Series([50.0])
        ebitda = pd.Series([-30.0])
        result = ValueFactors.ev_to_ebitda(mcap, debt, cash, ebitda)
        assert pd.isna(result.iloc[0])


class TestQualityFactors:
    def test_roe_positive_equity(self):
        ni = pd.Series([100.0, -50.0])
        eq = pd.Series([500.0, 500.0])
        result = QualityFactors.roe(ni, eq)
        assert result.iloc[0] == pytest.approx(0.2)
        assert result.iloc[1] == pytest.approx(-0.1)

    def test_roe_negative_equity_nan(self):
        ni = pd.Series([100.0])
        eq = pd.Series([-200.0])
        result = QualityFactors.roe(ni, eq)
        assert pd.isna(result.iloc[0])

    def test_debt_to_equity_zero_equity_nan(self):
        debt = pd.Series([100.0])
        eq = pd.Series([0.0])
        result = QualityFactors.debt_to_equity(debt, eq)
        assert pd.isna(result.iloc[0])

    def test_gross_margin(self):
        gp = pd.Series([30.0, 50.0])
        rev = pd.Series([100.0, 200.0])
        result = QualityFactors.gross_margin(gp, rev)
        assert result.iloc[0] == pytest.approx(0.3)
        assert result.iloc[1] == pytest.approx(0.25)

    def test_piotroski_perfect_score(self):
        idx = pd.RangeIndex(2)
        result = QualityFactors.piotroski_f_score(
            net_income=pd.Series([100, 100], index=idx),
            roa=pd.Series([0.15, 0.15], index=idx),
            roa_prev=pd.Series([0.10, 0.10], index=idx),
            operating_cf=pd.Series([200, 200], index=idx),
            long_term_debt=pd.Series([50, 50], index=idx),
            long_term_debt_prev=pd.Series([100, 100], index=idx),
            current_ratio=pd.Series([2.0, 2.0], index=idx),
            current_ratio_prev=pd.Series([1.5, 1.5], index=idx),
            shares_outstanding=pd.Series([1000, 1000], index=idx),
            shares_outstanding_prev=pd.Series([1000, 1000], index=idx),
            gross_margin=pd.Series([0.40, 0.40], index=idx),
            gross_margin_prev=pd.Series([0.35, 0.35], index=idx),
            asset_turnover=pd.Series([1.2, 1.2], index=idx),
            asset_turnover_prev=pd.Series([1.0, 1.0], index=idx),
        )
        assert result.iloc[0] == 9

    def test_piotroski_worst_score(self):
        idx = pd.RangeIndex(1)
        result = QualityFactors.piotroski_f_score(
            net_income=pd.Series([-100], index=idx),
            roa=pd.Series([-0.05], index=idx),
            roa_prev=pd.Series([0.10], index=idx),
            operating_cf=pd.Series([-200], index=idx),
            long_term_debt=pd.Series([200], index=idx),
            long_term_debt_prev=pd.Series([100], index=idx),
            current_ratio=pd.Series([0.5], index=idx),
            current_ratio_prev=pd.Series([1.5], index=idx),
            shares_outstanding=pd.Series([2000], index=idx),
            shares_outstanding_prev=pd.Series([1000], index=idx),
            gross_margin=pd.Series([0.20], index=idx),
            gross_margin_prev=pd.Series([0.35], index=idx),
            asset_turnover=pd.Series([0.8], index=idx),
            asset_turnover_prev=pd.Series([1.0], index=idx),
        )
        assert result.iloc[0] == 0

    def test_f1_uses_roa_not_net_income(self):
        """F1은 net_income > 0이 아닌 roa > 0으로 판단해야 한다 (R38 검증)."""
        idx = pd.RangeIndex(1)
        result = QualityFactors.piotroski_f_score(
            net_income=pd.Series([100.0], index=idx),
            roa=pd.Series([-0.01], index=idx),
            roa_prev=pd.Series([0.0], index=idx),
            operating_cf=pd.Series([0.0], index=idx),
            long_term_debt=pd.Series([100.0], index=idx),
            long_term_debt_prev=pd.Series([100.0], index=idx),
            current_ratio=pd.Series([1.0], index=idx),
            current_ratio_prev=pd.Series([1.0], index=idx),
            shares_outstanding=pd.Series([1000.0], index=idx),
            shares_outstanding_prev=pd.Series([1000.0], index=idx),
            gross_margin=pd.Series([0.30], index=idx),
            gross_margin_prev=pd.Series([0.30], index=idx),
            asset_turnover=pd.Series([1.0], index=idx),
            asset_turnover_prev=pd.Series([1.0], index=idx),
        )
        # F5=1(debt<=), F7=1(shares<=) → 총 2점, F1=0(roa<0)
        assert result.iloc[0] == 2

    def test_f1_positive_roa_regardless_of_net_income(self):
        """roa > 0이면 net_income 음수여도 F1=1이어야 한다."""
        idx = pd.RangeIndex(1)
        result = QualityFactors.piotroski_f_score(
            net_income=pd.Series([-50.0], index=idx),
            roa=pd.Series([0.05], index=idx),
            roa_prev=pd.Series([0.02], index=idx),
            operating_cf=pd.Series([0.0], index=idx),
            long_term_debt=pd.Series([100.0], index=idx),
            long_term_debt_prev=pd.Series([100.0], index=idx),
            current_ratio=pd.Series([1.0], index=idx),
            current_ratio_prev=pd.Series([1.0], index=idx),
            shares_outstanding=pd.Series([1000.0], index=idx),
            shares_outstanding_prev=pd.Series([1000.0], index=idx),
            gross_margin=pd.Series([0.30], index=idx),
            gross_margin_prev=pd.Series([0.30], index=idx),
            asset_turnover=pd.Series([1.0], index=idx),
            asset_turnover_prev=pd.Series([1.0], index=idx),
        )
        # F1=1, F2=1, F4=1(0>-50), F5=1, F7=1 → 총 5점
        assert result.iloc[0] == 5


class TestRiskFactors:
    def test_max_drawdown_negative(self):
        close = pd.Series([100, 110, 90, 80, 95, 100])
        mdd = RiskFactors.max_drawdown(close)
        # 최대 낙폭은 110 -> 80 = -27.27%
        assert mdd.min() < 0

    def test_annualized_volatility_positive(self):
        """연율화 변동성은 0 이상."""
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0, 0.01, 300))
        vol = RiskFactors.annualized_volatility(returns, window=252)
        valid = vol.dropna()
        assert (valid >= 0).all()
        assert valid.iloc[-1] == pytest.approx(0.01 * np.sqrt(252), rel=0.2)

    def test_beta_market_returns_one(self):
        """시장 수익률과 동일한 주식 → 베타 ≈ 1.0."""
        np.random.seed(42)
        market = pd.Series(np.random.normal(0, 0.01, 300))
        stock = market.copy()  # 동일 수익률
        beta = RiskFactors.beta(stock, market, window=252)
        valid = beta.dropna()
        assert valid.iloc[-1] == pytest.approx(1.0, abs=0.05)

    def test_beta_zero_variance_returns_nan(self):
        """시장 변동성 0 → 베타 NaN."""
        market = pd.Series([0.0] * 300)
        stock = pd.Series(np.random.normal(0, 0.01, 300))
        beta = RiskFactors.beta(stock, market, window=252)
        valid = beta.dropna()
        # 모든 값이 NaN이거나 비어 있어야 함
        assert len(valid) == 0 or pd.isna(beta.iloc[-1])

    def test_downside_volatility_less_than_total(self):
        """하방 변동성 ≤ 총 변동성."""
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0, 0.02, 300))
        total_vol = RiskFactors.annualized_volatility(returns, window=252)
        down_vol = RiskFactors.downside_volatility(returns, window=252)
        valid_total = total_vol.dropna()
        valid_down = down_vol.dropna()
        # 공통 인덱스에서 비교
        common = valid_total.index.intersection(valid_down.index)
        assert (valid_down.loc[common] <= valid_total.loc[common] + 1e-10).all()

    def test_max_drawdown_monotonic_increase_zero(self):
        """단조 증가 시리즈 → MDD = 0."""
        close = pd.Series(range(1, 101), dtype=float)
        mdd = RiskFactors.max_drawdown(close, window=50)
        assert mdd.iloc[-1] == pytest.approx(0.0)


class TestMomentumFactorsExtended:
    """모멘텀 팩터 추가 테스트."""

    def test_price_momentum_positive(self):
        """꾸준한 상승 → 양의 모멘텀."""
        close = pd.Series(range(100, 400), dtype=float)
        mom = MomentumFactors.price_momentum(close, lookback=252, skip=21)
        valid = mom.dropna()
        assert (valid > 0).all()

    def test_rsi_all_up_returns_100(self):
        """연속 상승 → RSI = 100."""
        close = pd.Series(range(1, 50), dtype=float)
        rsi = MomentumFactors.rsi(close, period=14)
        valid = rsi.dropna()
        assert valid.iloc[-1] == pytest.approx(100.0)

    def test_high_52w_proximity_at_high(self):
        """현재가 = 52주 최고가 → 근접도 1.0."""
        close = pd.Series(list(range(1, 260)) + [259], dtype=float)
        prox = MomentumFactors.high_52w_proximity(close)
        assert prox.iloc[-1] == pytest.approx(1.0)

    def test_high_52w_proximity_below_high(self):
        """현재가 < 52주 최고가 → 근접도 < 1.0."""
        prices = list(range(100, 360)) + [200]
        close = pd.Series(prices, dtype=float)
        prox = MomentumFactors.high_52w_proximity(close)
        assert prox.iloc[-1] < 1.0


class TestGrowthFactorsExtended:
    """성장 팩터 추가 테스트."""

    def test_yoy_growth_negative_previous_nan(self):
        """음수 전기 값 → NaN."""
        current = pd.Series([120.0])
        previous = pd.Series([-100.0])
        result = GrowthFactors.yoy_growth(current, previous)
        assert pd.isna(result.iloc[0])

    def test_yoy_growth_zero_previous_nan(self):
        """전기 값 0 → NaN."""
        current = pd.Series([120.0])
        previous = pd.Series([0.0])
        result = GrowthFactors.yoy_growth(current, previous)
        assert pd.isna(result.iloc[0])

    def test_cagr_same_value(self):
        """동일 값 → CAGR = 0%."""
        start = pd.Series([100.0])
        end = pd.Series([100.0])
        result = GrowthFactors.cagr(start, end, years=3)
        assert result.iloc[0] == pytest.approx(0.0)

    def test_cagr_zero_years_returns_nan(self):
        """years=0 → ZeroDivisionError 대신 NaN 반환."""
        start = pd.Series([100.0, 200.0])
        end = pd.Series([150.0, 300.0])
        result = GrowthFactors.cagr(start, end, years=0)
        assert result.isna().all()

    def test_cagr_negative_years_returns_nan(self):
        """years<0 → NaN 반환."""
        start = pd.Series([100.0])
        end = pd.Series([150.0])
        result = GrowthFactors.cagr(start, end, years=-1)
        assert result.isna().all()


class TestQualityFactorsExtended:
    """퀄리티 팩터 추가 테스트."""

    def test_roic_zero_capital_nan(self):
        """투하자본 0 → NaN."""
        nopat = pd.Series([100.0])
        ic = pd.Series([0.0])
        result = QualityFactors.roic(nopat, ic)
        assert pd.isna(result.iloc[0])

    def test_gross_margin_zero_revenue_nan(self):
        """매출 0 → NaN."""
        gp = pd.Series([30.0])
        rev = pd.Series([0.0])
        result = QualityFactors.gross_margin(gp, rev)
        assert pd.isna(result.iloc[0])

    def test_piotroski_partial_nan(self):
        """일부 NaN 입력 시 크래시 없음."""
        idx = pd.RangeIndex(2)
        result = QualityFactors.piotroski_f_score(
            net_income=pd.Series([100, np.nan], index=idx),
            roa=pd.Series([0.15, np.nan], index=idx),
            roa_prev=pd.Series([0.10, 0.10], index=idx),
            operating_cf=pd.Series([200, np.nan], index=idx),
            long_term_debt=pd.Series([50, 50], index=idx),
            long_term_debt_prev=pd.Series([100, 100], index=idx),
            current_ratio=pd.Series([2.0, np.nan], index=idx),
            current_ratio_prev=pd.Series([1.5, 1.5], index=idx),
            shares_outstanding=pd.Series([1000, 1000], index=idx),
            shares_outstanding_prev=pd.Series([1000, 1000], index=idx),
            gross_margin=pd.Series([0.40, np.nan], index=idx),
            gross_margin_prev=pd.Series([0.35, 0.35], index=idx),
            asset_turnover=pd.Series([1.2, np.nan], index=idx),
            asset_turnover_prev=pd.Series([1.0, 1.0], index=idx),
        )
        assert result.iloc[0] == 9  # 정상 종목
        assert isinstance(result.iloc[1], (int, np.integer))  # NaN 종목도 크래시 없음


class TestMomentumZeroPrice:
    """가격 0인 경우 모멘텀 inf 방지."""

    def test_zero_past_price_returns_nan(self):
        """과거 가격이 0이면 inf 대신 NaN 반환."""
        close = pd.Series([0.0] * 252 + [100.0] * 22, dtype=float)
        mom = MomentumFactors.price_momentum(close, lookback=252, skip=21)
        # past_price=0 → replace(0,nan) → NaN, not inf
        valid = mom.dropna()
        assert not np.isinf(valid).any(), "Momentum should not contain inf"

    def test_zero_sprinkled_no_inf(self):
        """중간에 0 가격이 섞여도 inf 발생 안 함."""
        prices = list(range(1, 300))
        prices[50] = 0  # 하나의 0 가격
        close = pd.Series(prices, dtype=float)
        mom = MomentumFactors.price_momentum(close, lookback=252, skip=21)
        assert not np.isinf(mom).any()


class TestNegativeDenominatorGuards:
    """음수 분모 방어 테스트."""

    def test_fcf_yield_negative_market_cap(self):
        """음수 시가총액 → NaN."""
        fcf = pd.Series([100, 200, 300])
        mcap = pd.Series([-1000, 0, 5000])
        result = ValueFactors.fcf_yield(fcf, mcap)
        assert pd.isna(result.iloc[0]), "Negative market_cap should produce NaN"
        assert pd.isna(result.iloc[1]), "Zero market_cap should produce NaN"
        assert result.iloc[2] == pytest.approx(300 / 5000)

    def test_roic_negative_invested_capital(self):
        """음수 투하자본 → NaN."""
        nopat = pd.Series([50, 100])
        ic = pd.Series([-200, 500])
        result = QualityFactors.roic(nopat, ic)
        assert pd.isna(result.iloc[0]), "Negative invested_capital should produce NaN"
        assert result.iloc[1] == pytest.approx(100 / 500)

    def test_gross_margin_negative_revenue(self):
        """음수 매출 → NaN."""
        gp = pd.Series([30, 50])
        rev = pd.Series([-100, 200])
        result = QualityFactors.gross_margin(gp, rev)
        assert pd.isna(result.iloc[0]), "Negative revenue should produce NaN"
        assert result.iloc[1] == pytest.approx(50 / 200)
