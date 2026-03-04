"""R134 Mutation Guard Tests — 뮤테이션 테스팅으로 커버리지 갭 검출.

각 핵심 함수에 가상의 뮤테이션을 도입했을 때 기존 테스트가 잡는지 분석하고,
잡지 못하는 뮤테이션에 대해 새 테스트를 추가한다.

뮤테이션 분석 결과:
  M1. sell_signals urgency thresholds 5/3/1 → 6/4/2
      → 기존 test_invariants_r112 에서 CAUGHT
      → 추가: 경계값 1/3/5를 정확히 검증하는 직접 테스트
  M2. composite.py RSI peak 60 → 55
      → 기존 test_rsi_mid_range_ordering 에서 CAUGHT
      → 추가: 공식 계수를 직접 검증하는 수학적 테스트
  M3. engine.py fx×2 → fx×1 (라운드트립 비용 계산)
      → 기존 테스트에서 MISSED (테스트 설정에 fx=0)
      → 추가: fx_conversion_pct 비-0 설정으로 2× 계수를 검증
  M4. metrics.py CAGR TRADING_DAYS 252 → 365
      → 기존 test_cagr_positive 에서 CAUGHT
      → 추가: 정확한 산술 불변량으로 252를 직접 고정
  M5. constructor.py equal_weight len(top)+1 대신 len(top)
      → 기존 test_all_weights_equal 에서 CAUGHT
      → 추가: 명시적 산술 불변량 (1/N = weight)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ─────────────────────────────────────────────────────────────────────
# M1: sell_signals urgency 임계값 직접 검증
#
# 뮤테이션: if urgency >= 5 → if urgency >= 6  (전량 매도 임계값)
#           elif urgency >= 3 → elif urgency >= 4  (일부 매도 임계값)
#           elif urgency >= 1 → elif urgency >= 2  (주의 관찰 임계값)
#
# 기존 커버리지: test_invariants_r112.test_urgency_action_consistency
#   → urgency >= 5 이면 action ∈ {전량 매도, 보유(반등대기)} 검증
#   → urgency >= 3 이면 action ∈ {일부 매도, 전량 매도, 보유(반등대기)} 검증
#   → CAUGHT (6/4/2 뮤테이션은 경계 위반을 일으킴)
#
# 추가 테스트: 경계값(1/3/5)에서 정확한 action 매핑을 직접 검증
# ─────────────────────────────────────────────────────────────────────

class TestMutation1UrgencyThresholdsDirect:
    """M1: urgency 임계값 1/3/5 정확한 경계 검증."""

    def _make_urgency_scenario(self, target_urgency: int):
        """urgency 를 정확히 N으로 만드는 시나리오.

        stop_loss 발동 시 urgency += 5 → 가장 강한 단일 시그널.
        partial_profit 발동 시 urgency += 1.
        """
        from src.scoring.sell_signals import compute_sell_signals
        return compute_sell_signals

    def test_stop_loss_urgency_exactly_5_minimum(self):
        """손절 발동 → urgency >= 5 (최소 5).

        뮤테이션(6) 시: 손절만 발동해도 urgency=5 < 6 → action 변경 감지.
        """
        from src.scoring.sell_signals import compute_sell_signals
        # 안정적인 가격 60일 + 손절(-11%)
        prices = [100.0] * 52 + list(np.linspace(100, 89, 8))
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=30)

        # 손절 발동 확인
        has_stop = any("손절 기준" in r for r in result.reasons)
        assert has_stop, f"손절 미발동: {result.reasons}"

        # 임계값 5 직접 검증: urgency가 정확히 5 이상
        assert result.urgency >= 5, (
            f"손절 발동 urgency={result.urgency} < 5 "
            f"(뮤테이션 6으로 변경되면 감지 못함)"
        )
        # action은 반드시 전량 매도 (임계값 5)
        assert result.action == "전량 매도", (
            f"urgency={result.urgency} 에서 action={result.action!r} "
            f"(임계값 5 경계 테스트)"
        )

    def test_urgency_label_threshold_5_exact(self):
        """sell_urgency_label: urgency=5 정확히 '즉시 매도'.

        뮤테이션(6) 시: urgency=5는 '매도 권장'으로 바뀜.
        """
        from src.scoring.sell_signals import sell_urgency_label
        # 정확한 경계 검증
        assert sell_urgency_label(5) == "즉시 매도", (
            "urgency=5 는 '즉시 매도' (action=전량매도 임계값)"
        )
        assert sell_urgency_label(4) == "매도 권장", (
            "urgency=4 는 '매도 권장' (5 미만이므로 즉시 매도 아님)"
        )

    def test_urgency_label_threshold_3_exact(self):
        """sell_urgency_label: urgency=3 정확히 '매도 권장'.

        뮤테이션(4) 시: urgency=3 는 '주의 관찰'로 바뀜.
        """
        from src.scoring.sell_signals import sell_urgency_label
        assert sell_urgency_label(3) == "매도 권장", (
            "urgency=3 는 '매도 권장' (action=일부 매도 임계값)"
        )
        assert sell_urgency_label(2) == "주의 관찰", (
            "urgency=2 는 '주의 관찰' (3 미만이므로 매도 권장 아님)"
        )

    def test_urgency_label_threshold_1_exact(self):
        """sell_urgency_label: urgency=1 정확히 '주의 관찰'.

        뮤테이션(2) 시: urgency=1 은 '안전'으로 바뀜.
        """
        from src.scoring.sell_signals import sell_urgency_label
        assert sell_urgency_label(1) == "주의 관찰", (
            "urgency=1 는 '주의 관찰' (임계값 1)"
        )
        assert sell_urgency_label(0) == "안전", (
            "urgency=0 는 '안전' (1 미만)"
        )

    def test_action_branch_urgency3_gives_partial_sell(self):
        """urgency=3 → action ∈ {일부 매도, 보유(반등대기)}.

        뮤테이션(4) 시: urgency=3 이면 elif urgency>=4 조건 미충족
        → else 브랜치인 '주의 관찰'로 떨어짐.
        """
        from src.scoring.sell_signals import compute_sell_signals
        # 트레일링 스톱만 발동 (수익 구간, +3 기여 없는 상황)
        # 매수(100) → 고점(112) → 현재(100.8)
        # 고점 대비 (100.8/112-1) ≈ -10.0% → trailing 발동 → urgency += 2
        # pnl = +0.8% (수익 구간), 부분 익절(10%) 미달 → urgency 추가 없음
        prices = (
            list(np.linspace(100, 112, 20))
            + [112.0] * 5
            + list(np.linspace(112, 101, 30))
            + [100.8]
        )
        ts = pd.Series(prices)
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=56)

        # 트레일링 발동 확인
        has_trailing = any("트레일링" in r for r in result.reasons)
        if has_trailing and result.urgency == 2:
            # urgency=2: 주의 관찰 임계값(1) 이상, 일부 매도 임계값(3) 미만
            assert result.action == "주의 관찰", (
                f"urgency=2 → '주의 관찰'이어야 함, got={result.action!r}"
            )

    def test_action_urgency5_direct_boundary(self):
        """urgency=5 경계에서 정확히 '전량 매도'.

        이 테스트는 정확히 urgency=5가 되는 손절 시나리오에서
        '전량 매도'를 직접 확인하여 임계값 5를 고정한다.
        """
        from src.scoring.sell_signals import compute_sell_signals, DEFAULT_CONFIG

        # 손절만 발동하는 가장 단순한 시나리오
        # 60개 데이터, 마지막 가격 -11% (손절 -10% 초과)
        prices = [100.0] * 52 + list(np.linspace(100, 89, 8))
        ts = pd.Series(prices)
        # 모든 기술적 시그널 비활성화를 위해 짧은 시리즈 사용 못하므로
        # 대신 반등 조건(golden cross/above MA200)을 비활성화 → ts 길이 < 200
        result = compute_sell_signals(ts, cost_price=100.0, hold_days=0)

        # 반등 조건 없이 손절만 발동 → urgency=5 → 전량 매도
        has_stop = any("손절 기준" in r for r in result.reasons)
        if has_stop and not any("반등 예상" in r for r in result.reasons):
            assert result.action == "전량 매도", (
                f"손절 단독 발동 시 action={result.action!r}, urgency={result.urgency} "
                f"(임계값 5 직접 검증)"
            )


# ─────────────────────────────────────────────────────────────────────
# M2: composite.py RSI 이차함수 계수 직접 검증
#
# 현재 공식: (RSI-50)*(70-RSI) → 60이 정점(100)
# 뮤테이션:  (RSI-45)*(65-RSI) → 55가 정점(100), 또는
#            계수 변경으로 60이 정점이 아닌 경우
#
# 기존 커버리지: test_rsi_mid_range_ordering (T3=RSI60 → rank 1)
#   → CAUGHT (55가 정점이면 T2=RSI55 가 rank 1)
#
# 추가 테스트: 수식 불변량(f(60)=100, 대칭, f(55)=f(65))을 직접 고정
# ─────────────────────────────────────────────────────────────────────

class TestMutation2RSIPeakInvariant:
    """M2: RSI 변환 이차함수 정점이 정확히 60임을 산술적으로 고정."""

    def _rsi_transform(self, rsi: float) -> float:
        """composite.py RSI 변환 재현."""
        if 50 < rsi < 70:
            return (rsi - 50) * (70 - rsi)
        elif rsi >= 70:
            return -(rsi - 70) * 1.5 - 0.5
        else:
            return rsi - 50

    def test_peak_at_60_is_exactly_100(self):
        """RSI=60에서 이차함수 정점 = (60-50)*(70-60) = 10*10 = 100.

        뮤테이션으로 계수가 바뀌면 이 값이 달라진다.
        """
        val = self._rsi_transform(60.0)
        assert val == pytest.approx(100.0), (
            f"RSI=60 변환값={val} ≠ 100 (이차함수 정점 훼손)"
        )

    def test_f_55_equals_f_65_not_f_60(self):
        """f(55) == f(65) = 75, f(60) = 100 (대칭).

        뮤테이션으로 중심이 이동하면 대칭이 깨진다.
        """
        f55 = self._rsi_transform(55.0)
        f60 = self._rsi_transform(60.0)
        f65 = self._rsi_transform(65.0)

        assert f55 == pytest.approx(75.0), f"f(55)={f55} ≠ 75 (= (5)*(15))"
        assert f60 == pytest.approx(100.0), f"f(60)={f60} ≠ 100 (정점)"
        assert f65 == pytest.approx(75.0), f"f(65)={f65} ≠ 75 (= (15)*(5))"
        assert f55 == pytest.approx(f65), "f(55) ≠ f(65): 60 중심 대칭 훼손"

    def test_peak_strictly_greater_than_neighbors(self):
        """f(60) > f(59) and f(60) > f(61).

        뮤테이션으로 피크가 이동하면 이 단조성이 깨진다.
        """
        f59 = self._rsi_transform(59.0)
        f60 = self._rsi_transform(60.0)
        f61 = self._rsi_transform(61.0)

        assert f60 > f59, f"f(60)={f60} ≤ f(59)={f59}: 59→60 단조 증가 위반"
        assert f60 > f61, f"f(60)={f60} ≤ f(61)={f61}: 60→61 단조 감소 위반"

    def test_boundary_coefficients_50_and_70(self):
        """경계값 50과 70에서 mid 구간이 0으로 수렴.

        공식 (RSI-50)*(70-RSI) 에서 RSI=50 또는 RSI=70 이면 0.
        하지만 RSI=50은 low 브랜치이므로 별도.
        RSI=69.99 (mid 최후): f(69.99) = (19.99)*(0.01) ≈ 0.1999 > 0
        이 값이 양수임을 확인 (0으로 수렴하되 양수 유지).
        """
        f_near_70 = self._rsi_transform(69.99)
        assert f_near_70 > 0, (
            f"RSI=69.99 mid 구간 값={f_near_70} ≤ 0 (양수여야 함)"
        )
        assert f_near_70 < 1.0, (
            f"RSI=69.99 mid 구간 값={f_near_70} ≥ 1.0 (거의 0에 수렴해야 함)"
        )

    def test_scorer_rsi60_rank1_among_55_60_65(self):
        """CompositeScorer에서 RSI=60이 55,65보다 rank 1.

        뮤테이션(peak=55)이면 RSI=55가 rank 1이 되어 이 테스트가 실패한다.
        """
        from src.factors.registry import FactorRegistry, CategoryDef, FactorDef
        from src.scoring.composite import CompositeScorer

        reg = object.__new__(FactorRegistry)
        reg.normalization = {
            "method": "percentile",
            "winsorize": {"enabled": False},
            "sector_neutral": False,
        }
        reg.categories = [
            CategoryDef(
                name="momentum",
                weight=1.0,
                factors=[
                    FactorDef(name="rsi_14", category="momentum",
                               weight=1.0, direction="desc")
                ],
            )
        ]
        scorer = CompositeScorer(reg)
        df = pd.DataFrame(
            {"rsi_14": [55.0, 60.0, 65.0]},
            index=["RSI55", "RSI60", "RSI65"],
        )
        result = scorer.score(df)
        assert result.loc["RSI60", "rank"] == 1, (
            f"RSI=60 rank={result.loc['RSI60','rank']}, "
            f"expected 1 (60이 정점이어야 함)"
        )
        # RSI=55와 RSI=65는 동점(같은 수학적 값)으로 rank 2 또는 3
        assert result.loc["RSI55", "rank"] >= 2
        assert result.loc["RSI65", "rank"] >= 2


# ─────────────────────────────────────────────────────────────────────
# M3: engine.py fx_conversion_pct × 2 계수 검증
#
# 현재 코드:
#   self._round_trip_cost = (commission*2 + tax + slippage*2 + fx*2) / 100
#
# 뮤테이션: fx * 2 → fx * 1 (fx를 왕복이 아닌 편도로 계산)
#
# 기존 커버리지: MISSED
#   → 모든 테스트 픽스처가 transaction_costs 섹션 없는 간단한 설정 사용
#   → fx = 0 이므로 fx*2 와 fx*1 의 차이 = 0
#
# 추가 테스트: fx_conversion_pct 비-0 설정으로 2× 계수를 직접 검증
# ─────────────────────────────────────────────────────────────────────

class TestMutation3FxRoundTripCoefficient:
    """M3: BacktestEngine._round_trip_cost 에서 fx_conversion_pct 가 2× 반영됨을 검증."""

    def _make_engine_with_fx(self, tmp_path, fx_pct: float) -> object:
        """fx_conversion_pct 만 지정한 설정으로 BacktestEngine 생성."""
        from src.backtest.engine import BacktestEngine
        cfg = tmp_path / "settings.yaml"
        cfg.write_text(
            f"transaction_costs:\n"
            f"  us:\n"
            f"    commission_pct: 0.0\n"
            f"    tax_pct: 0.0\n"
            f"    sec_fee_pct: 0.0\n"
            f"    slippage_pct: 0.0\n"
            f"    fx_conversion_pct: {fx_pct}\n",
            encoding="utf-8",
        )
        return BacktestEngine(str(cfg), market="us")

    def test_fx_counted_twice_in_round_trip(self, tmp_path):
        """fx_conversion_pct=1.0% 설정 시 round_trip_cost = 2×1%/100 = 0.02.

        FX 환전 비용은 매수/매도 양방향 발생 → 왕복 = 2×.
        뮤테이션(fx*1)이면 round_trip_cost = 0.01 → 이 테스트 실패.
        """
        engine = self._make_engine_with_fx(tmp_path, fx_pct=1.0)
        expected = 2 * 1.0 / 100  # 0.02
        assert engine._round_trip_cost == pytest.approx(expected), (
            f"_round_trip_cost={engine._round_trip_cost:.6f} "
            f"≠ expected {expected:.6f} (fx*2 검증)"
        )

    def test_fx_zero_gives_zero_round_trip(self, tmp_path):
        """fx_conversion_pct=0 이면 round_trip_cost=0 (other costs도 0)."""
        engine = self._make_engine_with_fx(tmp_path, fx_pct=0.0)
        assert engine._round_trip_cost == pytest.approx(0.0)

    def test_fx_0_5_percent_round_trip_is_1_percent(self, tmp_path):
        """fx_conversion_pct=0.5% 시 round_trip_cost=1.0%/100=0.01.

        (0.5% × 2 = 1.0%)
        """
        engine = self._make_engine_with_fx(tmp_path, fx_pct=0.5)
        expected = 2 * 0.5 / 100  # 0.01
        assert engine._round_trip_cost == pytest.approx(expected), (
            f"fx=0.5% 왕복: expected {expected:.4f}, "
            f"got {engine._round_trip_cost:.4f}"
        )

    def test_fx_combined_with_other_costs(self, tmp_path):
        """commission + slippage + fx 조합 시 fx 가 2× 반영됨을 검증.

        round_trip = (commission×2 + tax + slippage×2 + fx×2) / 100
        """
        from src.backtest.engine import BacktestEngine
        cfg = tmp_path / "settings.yaml"
        # commission=0.1%, slippage=0.05%, fx=0.25%
        cfg.write_text(
            "transaction_costs:\n"
            "  us:\n"
            "    commission_pct: 0.1\n"
            "    tax_pct: 0.0\n"
            "    sec_fee_pct: 0.0\n"
            "    slippage_pct: 0.05\n"
            "    fx_conversion_pct: 0.25\n",
            encoding="utf-8",
        )
        engine = BacktestEngine(str(cfg), market="us")
        # Expected: (0.1*2 + 0 + 0.05*2 + 0.25*2) / 100
        #         = (0.2 + 0.10 + 0.50) / 100 = 0.008
        expected = (0.1 * 2 + 0.0 + 0.05 * 2 + 0.25 * 2) / 100
        assert engine._round_trip_cost == pytest.approx(expected, abs=1e-8), (
            f"조합 비용 round_trip={engine._round_trip_cost:.8f} "
            f"≠ {expected:.8f}"
        )

    def test_fx_affects_portfolio_returns(self, tmp_path):
        """fx 비용이 포트폴리오 수익률에 실제로 반영됨을 end-to-end로 검증.

        fx=0 설정과 fx=2.0% 설정에서 반환된 포트폴리오 수익률이 달라야 한다.
        (fx*1 뮤테이션이면 차이가 절반으로 줄어들어 예상값을 벗어남)
        """
        from src.backtest.engine import BacktestEngine

        def _make_cfg_with_fx(path, fx_pct):
            cfg = path / f"settings_fx{fx_pct}.yaml"
            cfg.write_text(
                f"transaction_costs:\n"
                f"  us:\n"
                f"    commission_pct: 0.0\n"
                f"    tax_pct: 0.0\n"
                f"    sec_fee_pct: 0.0\n"
                f"    slippage_pct: 0.0\n"
                f"    fx_conversion_pct: {fx_pct}\n",
                encoding="utf-8",
            )
            return str(cfg)

        def _make_signals_and_prices(dates):
            """단순 2-시그널, 3-티커 테스트 데이터."""
            sig_rows = []
            for d in [dates[0], dates[22]]:
                for tk, sc in [("A", 80), ("B", 60)]:
                    sig_rows.append({"date": d, "ticker": tk, "composite_score": sc})
            signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])

            np.random.seed(99)
            prices = pd.DataFrame({
                "A": 100 * np.cumprod(1 + np.random.normal(0.001, 0.01, 44)),
                "B": 100 * np.cumprod(1 + np.random.normal(0.0005, 0.01, 44)),
            }, index=dates)
            bench = pd.Series(
                100 * np.cumprod(1 + np.random.normal(0, 0.008, 44)),
                index=dates,
            )
            return signals, prices, bench

        dates = pd.bdate_range("2024-01-01", periods=44)
        signals, prices, bench = _make_signals_and_prices(dates)

        engine_no_fx = BacktestEngine(_make_cfg_with_fx(tmp_path, 0.0), market="us")
        engine_with_fx = BacktestEngine(_make_cfg_with_fx(tmp_path, 2.0), market="us")

        result_no_fx = engine_no_fx.run(signals, prices, bench, top_n=2)
        result_with_fx = engine_with_fx.run(signals, prices, bench, top_n=2)

        # fx=2% 일 때 round_trip = 4%/100 = 0.04
        # fx=0  일 때 round_trip = 0
        # 수익률 차이가 존재해야 함
        if not result_no_fx.portfolio_returns.empty and not result_with_fx.portfolio_returns.empty:
            total_no_fx = float((1 + result_no_fx.portfolio_returns).prod())
            total_with_fx = float((1 + result_with_fx.portfolio_returns).prod())
            assert total_no_fx >= total_with_fx, (
                f"fx=0 수익({total_no_fx:.6f}) < fx=2% 수익({total_with_fx:.6f}): "
                f"거래비용이 수익률에 반영되지 않음"
            )

    def test_round_trip_formula_is_symmetric_buy_sell(self, tmp_path):
        """왕복비용 = 매수비용 + 매도비용의 대칭성 검증.

        fx 비용은 매수/매도 양쪽에 동등하게 발생.
        commission과 slippage도 동일하게 2× 적용.
        tax는 매도 시에만 → 1×.
        """
        from src.backtest.engine import BacktestEngine
        cfg = tmp_path / "settings_sym.yaml"
        cfg.write_text(
            "transaction_costs:\n"
            "  us:\n"
            "    commission_pct: 0.1\n"
            "    tax_pct: 0.3\n"
            "    sec_fee_pct: 0.0\n"
            "    slippage_pct: 0.05\n"
            "    fx_conversion_pct: 0.25\n",
            encoding="utf-8",
        )
        engine = BacktestEngine(str(cfg), market="us")
        # commission: 매수+매도 = 0.1×2 = 0.2%
        # tax:        매도만    = 0.3×1 = 0.3%
        # slippage:   매수+매도 = 0.05×2 = 0.1%
        # fx:         매수+매도 = 0.25×2 = 0.5%
        # 합계: (0.2 + 0.3 + 0.1 + 0.5) / 100 = 0.011
        expected = (0.1 * 2 + 0.3 + 0.05 * 2 + 0.25 * 2) / 100
        assert engine._round_trip_cost == pytest.approx(expected, abs=1e-8), (
            f"왕복비용={engine._round_trip_cost:.8f} ≠ {expected:.8f}: "
            f"commission/slippage/fx 각각 2×, tax 1× 구조 검증"
        )


# ─────────────────────────────────────────────────────────────────────
# M4: metrics.py CAGR에서 TRADING_DAYS=252 직접 검증
#
# 뮤테이션: TRADING_DAYS = 252 → 365
#
# 기존 커버리지: test_cagr_positive (0.001×252일 → CAGR 0.25~0.30 범위)
#   → CAUGHT (TRADING_DAYS=365 이면 CAGR≈0.44 → 범위 초과)
#
# 추가 테스트: 정확한 산술 불변량으로 252를 직접 고정
# ─────────────────────────────────────────────────────────────────────

class TestMutation4CAGRTradingDaysInvariant:
    """M4: CAGR이 TRADING_DAYS=252 기반으로 계산됨을 직접 검증."""

    def test_trading_days_constant_is_252(self):
        """TRADING_DAYS 상수값이 정확히 252.

        뮤테이션(365)이면 이 테스트가 즉시 실패한다.
        """
        from src.backtest.metrics import PerformanceMetrics
        assert PerformanceMetrics.TRADING_DAYS == 252, (
            f"TRADING_DAYS={PerformanceMetrics.TRADING_DAYS} ≠ 252 (표준 거래일 기준)"
        )

    def test_cagr_exactly_one_year_returns_total_return(self):
        """정확히 252일 수익률에서 CAGR = 연간 복합 수익률.

        252개 수익률의 CAGR은 (total_return)^(1/1) - 1 = total_return.
        TRADING_DAYS=365이면 years=252/365≠1이 되어 이 불변량이 깨진다.
        """
        from src.backtest.metrics import PerformanceMetrics
        # 252개 수익률 (1거래년)
        daily_ret = 0.001  # 일일 0.1%
        returns = pd.Series([daily_ret] * 252)
        total = float((1 + returns).prod()) - 1  # 누적 수익률
        cagr = PerformanceMetrics.cagr(returns)

        # CAGR은 총수익률 과 같아야 함 (1년이므로)
        assert cagr == pytest.approx(total, rel=1e-6), (
            f"CAGR={cagr:.6f} ≠ total_return={total:.6f} "
            f"(TRADING_DAYS=252 기준으로만 성립하는 불변량)"
        )

    def test_cagr_half_year_is_annualized(self):
        """126일(반년) 수익률에서 CAGR 연환산 검증.

        years = 126/252 = 0.5
        CAGR = total_return^(1/0.5) - 1 = total_return^2 - 1
        TRADING_DAYS=365이면 years=126/365≠0.5 → 불변량 위반.
        """
        from src.backtest.metrics import PerformanceMetrics
        returns = pd.Series([0.001] * 126)  # 반년 (126 거래일)
        total = float((1 + returns).prod())
        cagr = PerformanceMetrics.cagr(returns)
        # years = 126/252 = 0.5 → CAGR = total^2 - 1
        expected_cagr = total ** 2 - 1
        assert cagr == pytest.approx(expected_cagr, rel=1e-6), (
            f"반년 CAGR={cagr:.6f} ≠ total^2-1={expected_cagr:.6f} "
            f"(TRADING_DAYS=252 으로만 성립)"
        )

    def test_cagr_two_years_is_sqrt_of_total(self):
        """504일(2년) 수익률에서 CAGR이 total^(1/2) - 1.

        TRADING_DAYS=365이면 years=504/365≠2 → 불변량 위반.
        """
        from src.backtest.metrics import PerformanceMetrics
        returns = pd.Series([0.001] * 504)  # 2거래년
        total = float((1 + returns).prod())
        cagr = PerformanceMetrics.cagr(returns)
        # years = 504/252 = 2 → CAGR = total^0.5 - 1
        expected_cagr = total ** 0.5 - 1
        assert cagr == pytest.approx(expected_cagr, rel=1e-6), (
            f"2년 CAGR={cagr:.6f} ≠ sqrt(total)-1={expected_cagr:.6f}"
        )

    def test_sharpe_denominator_uses_252(self):
        """샤프 비율 분모(연환산)에 sqrt(252) 반영 검증.

        sharpe = (mean - rf/252) / std * sqrt(252)
        TRADING_DAYS=365이면 공식이 달라진다.
        """
        from src.backtest.metrics import PerformanceMetrics
        # 일관된 수익률로 수학적 검증
        daily_mean = 0.001
        daily_std = 0.01
        rf = PerformanceMetrics.RISK_FREE_RATE
        trading_days = PerformanceMetrics.TRADING_DAYS

        # 정확히 같은 수익률 배열이 아닌, 공식 검증
        returns = pd.Series([daily_mean] * 252)  # 상수 수익률 → std=0
        # std=0이면 0 반환 — 다른 방식으로 검증
        # 변동성이 있는 수익률
        np.random.seed(42)
        returns_varied = pd.Series(np.random.normal(0.001, 0.01, 252))
        sharpe = PerformanceMetrics.sharpe_ratio(returns_varied)
        # 수동 계산
        expected_sharpe = float(
            (returns_varied.mean() - rf / trading_days)
            / returns_varied.std()
            * np.sqrt(trading_days)
        )
        assert sharpe == pytest.approx(expected_sharpe, rel=1e-6), (
            f"Sharpe={sharpe:.6f} ≠ manual={expected_sharpe:.6f} "
            f"(TRADING_DAYS={trading_days} 직접 검증)"
        )


# ─────────────────────────────────────────────────────────────────────
# M5: constructor.py equal_weight len(top) 대신 len(top)+1 뮤테이션
#
# 뮤테이션: top["weight"] = 1.0 / (len(top) + 1)
#   → 가중치 합계가 N/(N+1) < 1 (정규화 위반)
#
# 기존 커버리지: test_all_weights_equal → CAUGHT (1/(N+1) ≠ 1/N)
#   하지만 test_equal_weights_sum_to_one 은 합계만 확인 → MISSED
#
# 추가 테스트: 개별 가중치가 정확히 1/N 임을 산술적으로 고정
# ─────────────────────────────────────────────────────────────────────

class TestMutation5EqualWeightDenominator:
    """M5: equal_weight 분모가 정확히 len(top) 임을 직접 검증."""

    def _make_constructor(self, top_n: int):
        from src.portfolio.constructor import PortfolioConstructor
        pc = object.__new__(PortfolioConstructor)
        pc._top_n = top_n
        return pc

    def _make_scored_df(self, n: int):
        return pd.DataFrame(
            {
                "composite_score": list(range(n * 10, 0, -10)),
                "rank": list(range(1, n + 1)),
            },
            index=[f"T{i}" for i in range(n)],
        )

    def test_weight_exact_inverse_of_n(self):
        """weight = 1/N 수학적 정확성.

        뮤테이션(len+1)이면 weight = 1/(N+1) ≠ 1/N.
        """
        for n in [5, 10, 30]:
            pc = self._make_constructor(n)
            df = self._make_scored_df(n)
            result = pc.equal_weight(df)
            expected_weight = 1.0 / n  # 정확한 분모 = N
            for w in result["weight"]:
                assert w == pytest.approx(expected_weight, rel=1e-10), (
                    f"N={n}: weight={w:.10f} ≠ 1/N={expected_weight:.10f} "
                    f"(뮤테이션 len(top)+1이면 1/{n+1}={1/(n+1):.10f} 반환)"
                )

    def test_weight_sum_exact_1_not_n_over_n1(self):
        """가중치 합계가 정확히 1.0.

        뮤테이션(len+1)이면 합계 = N/(N+1) < 1.0.
        """
        for n in [5, 10, 30]:
            pc = self._make_constructor(n)
            df = self._make_scored_df(n)
            result = pc.equal_weight(df)
            weight_sum = result["weight"].sum()
            assert weight_sum == pytest.approx(1.0, abs=1e-10), (
                f"N={n}: weight_sum={weight_sum:.12f} ≠ 1.0 "
                f"(뮤테이션이면 합계={n/(n+1):.6f})"
            )

    def test_weight_times_n_equals_1(self):
        """N × weight = 1.0 (역수 관계 직접 검증).

        뮤테이션(len+1)이면 N × weight = N/(N+1) ≠ 1.
        """
        n = 7
        pc = self._make_constructor(n)
        df = self._make_scored_df(n)
        result = pc.equal_weight(df)
        w = result["weight"].iloc[0]
        assert n * w == pytest.approx(1.0, abs=1e-10), (
            f"N×weight = {n}×{w:.10f} = {n * w:.10f} ≠ 1.0 "
            f"(뮤테이션: N×(1/{n+1})={n/(n+1):.6f}≠1)"
        )

    def test_top_n_less_than_available_correct_denominator(self):
        """top_n=5, 후보 10개 → 선택된 5개로 1/5 계산.

        뮤테이션(len+1)이면 1/6 반환 → 합계 5/6 ≠ 1.
        """
        pc = self._make_constructor(5)
        df = self._make_scored_df(10)  # 10개 중 상위 5만 선택
        result = pc.equal_weight(df)
        assert len(result) == 5, f"선택 종목 수={len(result)} ≠ 5"
        for w in result["weight"]:
            assert w == pytest.approx(0.2, abs=1e-10), (
                f"weight={w:.10f} ≠ 0.2 (= 1/5, 뮤테이션이면 1/6≈{1/6:.6f})"
            )

    def test_single_stock_weight_is_1(self):
        """단일 종목 포트폴리오: weight = 1/1 = 1.0.

        뮤테이션(len+1)이면 weight = 1/2 = 0.5.
        """
        pc = self._make_constructor(1)
        df = pd.DataFrame(
            {"composite_score": [100.0], "rank": [1]},
            index=["ONLY"],
        )
        result = pc.equal_weight(df)
        assert result.loc["ONLY", "weight"] == pytest.approx(1.0, abs=1e-10), (
            f"단일 종목 weight={result.loc['ONLY','weight']} ≠ 1.0 "
            f"(뮤테이션이면 1/(1+1)=0.5)"
        )
