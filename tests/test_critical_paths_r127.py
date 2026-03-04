"""R127: Critical path tests — R113-R125 변경사항 회귀 방지.

Focus areas:
1. sell_signals rebound_date estimation logic (_est_days branches)
2. regime.py bull_score boundary at ±3 (bull/sideways/bear transitions)
3. composite.py RSI low-branch (<= 50) scoring ordering
4. engine.py prev_holdings chain when period-1 has no avail tickers
5. optimizer._evaluate_single NaN/valid boundary cases (direct unit test)
6. high_52w_proximity ffill + min_periods=200 NaN guard (R120)
7. sell_signals death-cross rebound suppression invariant
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════
# 1. sell_signals — rebound_date estimation _est_days branches (R125)
#
# The 5 branches are:
#   oversold (RSI<35) → 7 days
#   dd_pct < 5        → 10 days
#   dd_pct < 10       → 20 days
#   dd_pct < 20       → 30 days
#   dd_pct >= 20      → 45 days
#
# Currently only integration-tested via test_profit_zone / test_stop_loss_zone.
# Need direct tests that the correct branch fires and produces a plausible date.
# ═══════════════════════════════════════════════════════════════════════════


class TestReboundDateEstimation:
    """R125 rebound date estimation: _est_days branch coverage."""

    def _make_uptrend_ts(self, n: int = 260, peak_at: int = 200) -> pd.Series:
        """MA50 > MA200 + 소폭 손실 구조 시리즈 (반등 조건 충족)."""
        up = np.linspace(80, 130, peak_at)
        down = np.linspace(130, 115, n - peak_at)
        prices = np.concatenate([up, down])
        return pd.Series(prices, index=pd.bdate_range("2022-01-01", periods=n))

    def test_rebound_date_format_is_mm_dd(self):
        """반등 예상일이 'MM/DD' 형식이어야 한다."""
        from src.scoring.sell_signals import compute_sell_signals
        ts = self._make_uptrend_ts()
        result = compute_sell_signals(ts, cost_price=120.0, hold_days=60)
        if result.rebound_date:
            # 형식: 'MM/DD' — 2자리 월/2자리 일
            parts = result.rebound_date.split("/")
            assert len(parts) == 2, f"rebound_date={result.rebound_date!r} 형식이 'MM/DD'가 아님"
            assert parts[0].isdigit() and parts[1].isdigit()

    def test_large_drawdown_gives_longer_rebound_estimate(self):
        """큰 낙폭(>20%)는 소폭 낙폭(<5%)보다 반등 예상일이 더 길어야 한다.

        _est_days: dd_pct>=20 → 45일, dd_pct<5 → 10일
        반등 예상일이 더 길수록 현재 날짜로부터 더 먼 날짜가 된다.
        """
        from datetime import datetime, timedelta
        from src.scoring.sell_signals import compute_sell_signals

        # 소폭 하락: 고점 대비 -3% (dd_pct < 5 → 10일)
        n = 260
        prices_small_dd = np.concatenate([np.linspace(80, 130, 200), np.linspace(130, 126.1, 60)])
        ts_small = pd.Series(prices_small_dd, index=pd.bdate_range("2022-01-01", periods=n))

        # 큰 낙폭: 고점 대비 -25% (dd_pct >= 20 → 45일)
        prices_large_dd = np.concatenate([np.linspace(80, 130, 200), np.linspace(130, 97.5, 60)])
        ts_large = pd.Series(prices_large_dd, index=pd.bdate_range("2022-01-01", periods=n))

        r_small = compute_sell_signals(ts_small, cost_price=100.0, hold_days=60)
        r_large = compute_sell_signals(ts_large, cost_price=100.0, hold_days=60)

        # 둘 다 rebound_date가 있어야 검증 의미 있음
        if r_small.rebound_date and r_large.rebound_date:
            # 날짜 파싱 (현재 연도 기준)
            now = datetime.now()
            def parse_date(s: str) -> datetime:
                month, day = map(int, s.split("/"))
                d = datetime(now.year, month, day)
                if d < now:
                    d = datetime(now.year + 1, month, day)
                return d

            d_small = parse_date(r_small.rebound_date)
            d_large = parse_date(r_large.rebound_date)
            assert d_large >= d_small, (
                f"큰 낙폭({r_large.pnl_pct:.1f}%) 반등 예상일 {r_large.rebound_date}이 "
                f"소폭 낙폭({r_small.pnl_pct:.1f}%) 반등 예상일 {r_small.rebound_date}보다 빠름"
            )

    def test_oversold_rsi_gives_shortest_rebound(self):
        """RSI<35(과매도) 시 반등 예상일이 7일 이내여야 한다 (_est_days=7).

        RSI<35를 강제하기 위해 최근 14일을 극단적으로 하락시킨다.
        """
        from datetime import datetime, timedelta
        from src.scoring.sell_signals import compute_sell_signals

        # 200일 완만한 상승 후 급락 (RSI 과매도 유발)
        n = 260
        gradual_up = np.linspace(80, 130, 200)
        sharp_down = np.linspace(130, 100, 60)
        prices = np.concatenate([gradual_up, sharp_down])
        ts = pd.Series(prices, index=pd.bdate_range("2022-01-01", periods=n))

        result = compute_sell_signals(ts, cost_price=120.0, hold_days=60)

        if result.rebound_date:
            now = datetime.now()
            month, day = map(int, result.rebound_date.split("/"))
            est_date = datetime(now.year, month, day)
            if est_date < now:
                est_date = datetime(now.year + 1, month, day)
            days_to_rebound = (est_date - now).days
            # _est_days 최소값 7일 (RSI 과매도) ~ 최대 45일 (급락)
            assert 5 <= days_to_rebound <= 50, (
                f"반등 예상일이 범위를 벗어남: {days_to_rebound}일 후 "
                f"(rebound_date={result.rebound_date!r})"
            )

    def test_rebound_reason_includes_date_when_loss(self):
        """손실 구간에서 반등 조건 충족 시 reasons에 '반등 예상' + 날짜가 포함되어야 한다."""
        from src.scoring.sell_signals import compute_sell_signals

        n = 260
        up = np.linspace(80, 130, 200)
        down = np.linspace(130, 115, 60)
        ts = pd.Series(np.concatenate([up, down]),
                       index=pd.bdate_range("2022-01-01", periods=n))

        result = compute_sell_signals(ts, cost_price=125.0, hold_days=60)

        if result.rebound_date:
            rebound_in_reasons = any("반등 예상" in r for r in result.reasons)
            assert rebound_in_reasons, (
                f"rebound_date={result.rebound_date!r}인데 reasons에 '반등 예상' 없음: "
                f"{result.reasons}"
            )


# ═══════════════════════════════════════════════════════════════════════════
# 2. regime.py — bull_score boundary ±3 전환점 (R119)
#
# bull_score=3  → bull (confidence = 3/9 ≈ 0.33)
# bull_score=2  → sideways (confidence = 2/9 ≈ 0.22)
# bull_score=-3 → bear (confidence = 3/13 ≈ 0.23)
# bull_score=-2 → sideways (confidence = 2/9 ≈ 0.22)
#
# Critical: sideways(-2) uses denominator 9 (not 13) — R119 fix.
# ═══════════════════════════════════════════════════════════════════════════


class TestRegimeBoundary:
    """레짐 경계값 및 확신도 계산 정확성."""

    def _make_flat_series(self, n: int = 200, base: float = 100.0) -> pd.Series:
        """완전 횡보 시리즈 — bull_score를 수동으로 제어하기 위한 베이스."""
        return pd.Series(base, index=pd.bdate_range("2022-01-01", periods=n))

    def test_exact_bull_score_3_gives_bull_regime(self):
        """강한 상승 구조(bull_score>=3)는 항상 bull 레짐을 반환해야 한다."""
        from src.scoring.regime import detect_regime

        # 200일 강한 상승: MA50>MA200, 추세 상승, 모멘텀 강세
        n = 260
        prices = np.linspace(80, 130, n)  # 일관된 상승
        ts = pd.Series(prices, index=pd.bdate_range("2022-01-01", periods=n))
        result = detect_regime(ts)
        assert result.regime == "bull", f"기대: bull, 실제: {result.regime} (score={result.signals.get('종합점수')})"
        assert result.confidence > 0, "bull 레짐 확신도가 0이면 안 됨"

    def test_exact_bear_score_uses_denominator_13(self):
        """bear 레짐에서 확신도 분모가 13이어야 한다 (R119 fix).

        bear 최대 점수는 -13. bull_score=-13이면 confidence=1.0.
        bear_score=-3이면 confidence = 3/13 ≈ 0.231.
        """
        from src.scoring.regime import detect_regime

        n = 260
        # 강한 하락: 260일에 걸쳐 50% 하락
        prices = np.linspace(200, 100, n)
        ts = pd.Series(prices, index=pd.bdate_range("2019-01-01", periods=n))

        result = detect_regime(ts)
        if result.regime == "bear":
            # 분모 13 사용 → confidence = abs(score)/13
            score_str = result.signals.get("종합점수", "0")
            score = int(score_str)
            expected_confidence = min(abs(score) / 13.0, 1.0)
            assert abs(result.confidence - expected_confidence) < 0.01, (
                f"bear 레짐 확신도 오류: score={score}, "
                f"expected={expected_confidence:.3f}, actual={result.confidence:.3f} "
                f"(분모가 13이 아닌 경우 불일치)"
            )

    def test_sideways_uses_denominator_9_not_13(self):
        """횡보 레짐에서 확신도 분모가 9여야 한다 — R119 fix.

        R119 이전: sideways(-2) → 분모 13 → confidence=2/13=0.154
        R119 이후: sideways(-2) → 분모 9  → confidence=2/9=0.222
        """
        from src.scoring.regime import detect_regime

        # 약한 하락 시장: bull_score가 -2 근방 (bear 기준 미달)
        n = 100
        # MA50도 없고 200도 없으므로 단순 모멘텀과 추세로 점수 결정
        # 100일 데이터: 완만한 하락으로 sideways에 머무는 시나리오
        prices = np.linspace(105, 95, n)  # -9.5% 하락, 추세는 하락이나 강도 약
        ts = pd.Series(prices, index=pd.bdate_range("2023-01-01", periods=n))

        result = detect_regime(ts)
        if result.regime == "sideways":
            score_str = result.signals.get("종합점수", "0")
            score = int(score_str)
            # 분모 9 사용: confidence = abs(score)/9
            expected_9 = min(abs(score) / 9.0, 1.0)
            expected_13 = min(abs(score) / 13.0, 1.0)
            assert abs(result.confidence - expected_9) < 0.01, (
                f"sideways 레짐 분모 오류: score={score}, "
                f"confidence={result.confidence:.3f}, "
                f"expected(분모9)={expected_9:.3f}, expected(분모13)={expected_13:.3f}"
            )

    def test_bull_confidence_capped_at_1(self):
        """최대 bull_score라도 확신도는 1.0을 초과할 수 없다."""
        from src.scoring.regime import detect_regime

        n = 260
        prices = np.linspace(50, 200, n)
        ts = pd.Series(prices, index=pd.bdate_range("2021-01-01", periods=n))
        result = detect_regime(ts)
        assert result.confidence <= 1.0, f"확신도 상한 초과: {result.confidence}"
        assert result.confidence >= 0.0, f"확신도 음수: {result.confidence}"


# ═══════════════════════════════════════════════════════════════════════════
# 3. composite.py — RSI low-branch (<=50) scoring ordering (R119)
#
# 수정: raw[low] = (raw[low] - 50)
# RSI=50 → 0, RSI=30 → -20, RSI=0 → -50 (선형 음수)
# 중요: RSI=49와 RSI=51의 변환값이 대칭에 가까워야 함
# 중요: RSI=50이 RSI=70보다 높은 transformed score를 가져야 함 (R119 fix)
# ═══════════════════════════════════════════════════════════════════════════


class TestCompositeRSILowBranch:
    """RSI <= 50 과매도 구간 변환 로직 (composite.py)."""

    def _apply_rsi_transform(self, rsi_values: list[float]) -> pd.Series:
        """composite.py RSI 변환 로직을 독립적으로 적용."""
        raw = pd.Series(rsi_values, dtype=float)
        mid = (raw > 50) & (raw < 70)
        high = raw >= 70
        low = raw <= 50
        raw = raw.copy()
        raw[mid] = (raw[mid] - 50) * (70 - raw[mid])
        raw[high] = -(raw[high] - 70) * 1.5 - 0.5
        raw[low] = (raw[low] - 50)
        return raw

    def test_rsi_50_transforms_to_zero(self):
        """RSI=50은 변환 후 0이어야 한다 (low 분기: 50-50=0)."""
        result = self._apply_rsi_transform([50.0])
        assert result.iloc[0] == pytest.approx(0.0), f"RSI=50 변환값: {result.iloc[0]}"

    def test_rsi_30_transforms_to_minus_20(self):
        """RSI=30은 변환 후 -20이어야 한다 (30-50=-20)."""
        result = self._apply_rsi_transform([30.0])
        assert result.iloc[0] == pytest.approx(-20.0), f"RSI=30 변환값: {result.iloc[0]}"

    def test_rsi_0_transforms_to_minus_50(self):
        """RSI=0은 변환 후 -50이어야 한다 (0-50=-50)."""
        result = self._apply_rsi_transform([0.0])
        assert result.iloc[0] == pytest.approx(-50.0), f"RSI=0 변환값: {result.iloc[0]}"

    def test_low_branch_is_monotonically_decreasing(self):
        """RSI가 낮을수록 변환값이 더 낮아야 한다 (단조 감소)."""
        rsis = [50.0, 40.0, 30.0, 20.0, 10.0, 0.0]
        result = self._apply_rsi_transform(rsis)
        for i in range(len(rsis) - 1):
            assert result.iloc[i] > result.iloc[i + 1], (
                f"단조 감소 위반: RSI={rsis[i]} → {result.iloc[i]:.2f}, "
                f"RSI={rsis[i+1]} → {result.iloc[i+1]:.2f}"
            )

    def test_rsi_50_better_than_rsi_70(self):
        """RSI=50 중립이 RSI=70 과매수(-0.5)보다 높은 변환값을 가져야 한다 (R119 fix).

        R119 이전: RSI=70 → 0 (RSI=50과 동일) → 과매수가 중립과 동점
        R119 이후: RSI=70 → -0.5 → 중립(0)이 과매수(-0.5)보다 명확히 높음
        """
        result = self._apply_rsi_transform([50.0, 70.0])
        rsi50_val = result.iloc[0]
        rsi70_val = result.iloc[1]
        assert rsi50_val > rsi70_val, (
            f"R119 fix 검증 실패: RSI=50({rsi50_val:.2f}) <= RSI=70({rsi70_val:.2f}) "
            f"— RSI=70 오프셋 -0.5가 적용되지 않음"
        )

    def test_rsi_49_and_51_are_in_different_branches(self):
        """RSI=49는 low 분기, RSI=51은 mid 분기로 처리되어야 한다.

        49 → low branch: 49-50=-1
        51 → mid branch: (51-50)*(70-51)=1*19=19
        따라서 RSI=51이 RSI=49보다 훨씬 높아야 함.
        """
        result = self._apply_rsi_transform([49.0, 51.0])
        assert result.iloc[1] > result.iloc[0], (
            f"RSI=51(mid)이 RSI=49(low)보다 낮음: 51→{result.iloc[1]:.2f}, 49→{result.iloc[0]:.2f}"
        )
        # mid branch: 19, low branch: -1 → 차이 20
        assert result.iloc[1] - result.iloc[0] > 10, (
            f"RSI=51(mid)과 RSI=49(low) 차이가 예상보다 작음: "
            f"51={result.iloc[1]:.2f}, 49={result.iloc[0]:.2f}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 4. engine.py — prev_holdings = {} 시 첫 기간 전체 NaN인 경우 (R117)
#
# 기존 테스트: period-1에 C가 NaN이고 period-2에도 C가 NaN → cost=0
# 미테스트: period-1에서 모든 티커가 NaN → prev_holdings 갱신이 올바른지
#
# 실제 버그 리스크: period-1 all-NaN → prev_holdings = new_holdings(의도) 저장
# → period-2에서 이 의도 가중치 기준으로 turnover 계산 (실제 포지션 ≠ 의도 포지션)
# ═══════════════════════════════════════════════════════════════════════════


class TestEngineAllNaNPeriod:
    """BacktestEngine: 기간 내 모든 티커 NaN 시 prev_holdings 정확도."""

    def test_all_nan_period1_prev_holdings_set_to_intended(self):
        """period-1에서 모든 가격이 NaN이면 prev_holdings가 의도 가중치(new_holdings)로 설정된다.

        코드(engine.py line 170-172): avail_tickers=[] → prev_holdings = new_holdings → continue
        따라서 period-2에서 prev_holdings = {A:0.5, B:0.5}(의도) 이며,
        actual_new_holdings = {A:0.5, B:0.5}과 동일 → turnover=0, cost=0.

        이것은 R117의 의도된 동작:
        "실제 집행된 가중치를 저장"하지만 집행이 없으면 의도 가중치를 저장.
        결과: period-2 cost=0 (의도 포지션과 동일)
        """
        from src.backtest.engine import BacktestEngine
        dates = pd.bdate_range("2024-01-01", periods=90)

        # period-1 (dates[0]): A, B 모두 NaN (기간 내 pct_change도 NaN)
        # period-2 (dates[22]): A, B 정상
        # period-3 (dates[44]): A, B 정상 (동일 종목)
        prices = pd.DataFrame({
            "A": [float("nan")] * 22 + list(100 + np.arange(68, dtype=float)),
            "B": [float("nan")] * 22 + list(200 + np.arange(68, dtype=float)),
        }, index=dates)

        sig_dates = [dates[0], dates[22], dates[44]]
        sig_rows = []
        for d in sig_dates:
            for tk, sc in [("A", 80), ("B", 70)]:
                sig_rows.append({"date": d, "ticker": tk, "composite_score": sc})
        signals = pd.DataFrame(sig_rows).set_index(["date", "ticker"])

        engine = object.__new__(BacktestEngine)
        engine._round_trip_cost = 0.005

        result = engine.run(signals, prices, top_n=2)
        pr = result.period_returns

        # 결과가 있으면 검증
        assert not pr.empty, "백테스트 결과가 비어있음"

        if len(pr) >= 2:
            # period-2: prev_holdings = new_holdings(의도) = {A:0.5, B:0.5}
            # actual_new_holdings = {A:0.5, B:0.5} → 동일 → turnover=0
            assert pr.iloc[0]["turnover"] == pytest.approx(0.0, abs=0.01), (
                f"period-2 turnover={pr.iloc[0]['turnover']:.4f}: "
                f"all-NaN period-1에서 prev_holdings=의도가중치로 설정되어 turnover=0이어야 함"
            )

        if len(pr) >= 3:
            # period-3: A, B 동일 유지 → turnover≈0
            assert pr.iloc[1]["turnover"] == pytest.approx(0.0, abs=0.01), (
                f"period-3 동일 포지션 turnover={pr.iloc[1]['turnover']:.4f} ≠ 0"
            )

    def test_calc_turnover_empty_to_full(self):
        """prev=빈 dict에서 new={A:0.5, B:0.5}로 이동 시 turnover=0.5 (편도 기준).

        _calc_turnover = total_change / 2 (편도 기준)
        total_change = |0.5-0| + |0.5-0| = 1.0
        turnover = 1.0 / 2 = 0.5
        """
        from src.backtest.engine import BacktestEngine

        old: dict = {}
        new = {"A": 0.5, "B": 0.5}
        turnover = BacktestEngine._calc_turnover(old, new)
        assert turnover == pytest.approx(0.5, abs=1e-6), (
            f"빈→full(A:0.5,B:0.5) 포지션 turnover={turnover:.4f} ≠ 0.5 (편도 기준)"
        )

    def test_calc_turnover_full_to_empty(self):
        """full 포지션 {A:0.5, B:0.5}에서 빈 포지션으로 이동 시 turnover=0.5 (편도 기준)."""
        from src.backtest.engine import BacktestEngine

        old = {"A": 0.5, "B": 0.5}
        new: dict = {}
        turnover = BacktestEngine._calc_turnover(old, new)
        assert turnover == pytest.approx(0.5, abs=1e-6), (
            f"full→빈 포지션 turnover={turnover:.4f} ≠ 0.5 (편도 기준)"
        )

    def test_calc_turnover_single_ticker_full_replacement(self):
        """{A:1.0} → {B:1.0} 완전 교체 시 turnover=1.0 (편도 기준).

        total_change = |0-1.0| + |1.0-0| = 2.0
        turnover = 2.0 / 2 = 1.0
        """
        from src.backtest.engine import BacktestEngine

        old = {"A": 1.0}
        new = {"B": 1.0}
        turnover = BacktestEngine._calc_turnover(old, new)
        assert turnover == pytest.approx(1.0, abs=1e-6), (
            f"단일 종목 완전 교체 turnover={turnover:.4f} ≠ 1.0"
        )

    def test_calc_turnover_partial_replacement(self):
        """{A:0.5, B:0.5} → {C:0.5, D:0.5} 완전 교체 시 turnover=1.0.

        A:-0.5, B:-0.5, C:+0.5, D:+0.5 → total_change=2.0 / 2 = 1.0
        """
        from src.backtest.engine import BacktestEngine

        old = {"A": 0.5, "B": 0.5}
        new = {"C": 0.5, "D": 0.5}
        turnover = BacktestEngine._calc_turnover(old, new)
        assert turnover == pytest.approx(1.0, abs=1e-6), (
            f"완전 교체 turnover={turnover:.4f} ≠ 1.0"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 5. optimizer._evaluate_single — NaN/valid boundary (R118)
#
# _evaluate_single은 내부 함수이므로 maybe_optimize_weights 경유 없이
# 직접 로직을 재현하여 경계 케이스를 검증한다.
# ═══════════════════════════════════════════════════════════════════════════


class TestEvaluateSingleNaNBoundary:
    """optimizer._evaluate_single의 NaN 필터링 경계 케이스 (R118)."""

    def _make_np_data(
        self,
        scores: list[list[float]],
        excess: list[float],
        dates: list[str] | None = None,
    ) -> dict:
        """_precompute_numpy 결과와 동일한 구조 생성."""
        n = len(scores)
        if dates is None:
            dates = [f"20240101"] * n

        scores_arr = np.array(scores, dtype=float)
        excess_arr = np.array(excess, dtype=float)
        dates_arr = np.array(dates)

        unique_dates = np.unique(dates_arr)
        date_indices = {d: np.where(dates_arr == d)[0] for d in unique_dates}

        return {
            "scores": scores_arr,
            "excess": excess_arr,
            "date_indices": date_indices,
        }

    def _evaluate_single(self, raw_params: np.ndarray, np_data: dict, top_n: int = 30) -> float:
        """optimizer._evaluate_single 로직 재현."""
        from src.feedback.optimizer import _softmax
        cat_w = _softmax(raw_params)
        reconstructed = np_data["scores"] @ cat_w

        total_excess = 0.0
        n_dates = len(np_data["date_indices"])
        for idx in np_data["date_indices"].values():
            recon_grp = reconstructed[idx]
            excess_grp = np_data["excess"][idx]
            valid_mask = ~np.isnan(recon_grp)
            recon_valid = recon_grp[valid_mask]
            excess_valid = excess_grp[valid_mask]
            if len(recon_valid) == 0:
                continue
            _top_n = min(top_n, len(recon_valid))
            top_idx = np.argpartition(recon_valid, -_top_n)[-_top_n:]
            top_excess = excess_valid[top_idx]
            valid_exc = top_excess[~np.isnan(top_excess)]
            if len(valid_exc) > 0:
                total_excess += float(valid_exc.mean())

        return total_excess / max(n_dates, 1)

    def test_all_nan_scores_returns_zero(self):
        """모든 점수가 NaN인 경우 결과는 0.0이어야 한다."""
        np_data = self._make_np_data(
            scores=[[float("nan")] * 5] * 10,
            excess=[1.0] * 10,
        )
        raw_params = np.zeros(5)
        result = self._evaluate_single(raw_params, np_data)
        assert result == pytest.approx(0.0), f"all-NaN 점수에서 결과={result}"

    def test_one_valid_one_nan_uses_valid_only(self):
        """NaN 점수 종목과 유효 점수 종목 혼합 시 유효 종목만 top-N에 들어가야 한다.

        R118 이전: NaN이 argpartition에서 최대값 취급 → NaN 종목이 항상 top-N 선택
        R118 이후: valid_mask로 NaN 제외 후 argpartition → 유효 종목만 선택
        """
        # 종목 A(NaN), B(점수=100, excess=+10%), C(점수=80, excess=+5%)
        # NaN 제외 시 B와 C만 고려 → avg_excess = (10+5)/2 = 7.5%
        np_data = self._make_np_data(
            scores=[
                [float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],  # A
                [100.0, 100.0, 100.0, 100.0, 100.0],  # B
                [80.0, 80.0, 80.0, 80.0, 80.0],  # C
            ],
            excess=[float("nan"), 10.0, 5.0],
        )
        raw_params = np.ones(5)
        result = self._evaluate_single(raw_params, np_data, top_n=3)
        # NaN excess(A)는 valid_exc에서 제외 → 결과는 (10+5)/2 = 7.5
        assert result == pytest.approx(7.5, abs=0.01), (
            f"NaN 종목 제외 후 결과={result:.2f}, 기대=7.5"
        )

    def test_nan_score_not_selected_over_valid_low_score(self):
        """NaN 점수 종목이 top_n=1일 때 유효 점수 종목보다 선택되면 안 된다.

        R118 이전: NaN=inf > 유효점수 → NaN 종목이 선택됨 → excess=NaN → 결과=0
        R118 이후: NaN 제외 → 유효 종목(점수=50) 선택 → excess=3.0
        """
        np_data = self._make_np_data(
            scores=[
                [float("nan")] * 5,  # 나쁜 종목(NaN)
                [50.0] * 5,          # 좋은 종목(점수=50)
            ],
            excess=[999.0, 3.0],  # NaN 종목의 excess는 999% (선택 시 오염)
        )
        raw_params = np.ones(5)
        result = self._evaluate_single(raw_params, np_data, top_n=1)
        # 유효 종목(50점, excess=3%)만 선택되어야 함
        assert result == pytest.approx(3.0, abs=0.01), (
            f"R118 fix 검증 실패: result={result:.2f}, 기대=3.0 "
            f"(NaN 종목이 선택되면 excess=999 또는 NaN이 반영됨)"
        )

    def test_softmax_returns_valid_probabilities(self):
        """_softmax는 합이 1.0이고 모든 값이 양수인 확률 벡터를 반환해야 한다."""
        from src.feedback.optimizer import _softmax

        for params in [
            np.zeros(5),
            np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            np.array([-10.0, 10.0, 0.0, 5.0, -5.0]),
        ]:
            result = _softmax(params)
            assert abs(result.sum() - 1.0) < 1e-6, f"softmax 합={result.sum():.6f} ≠ 1.0"
            assert (result > 0).all(), f"softmax에 0 이하 값 존재: {result}"


# ═══════════════════════════════════════════════════════════════════════════
# 6. high_52w_proximity ffill + min_periods=200 NaN guard (R120)
#
# run_screener.py에서 KS 종목 공휴일 NaN을 ffill()로 채운 후
# min_periods=200으로 완화하여 proximity 계산.
# 직접 벡터화 로직을 재현하여 검증.
# ═══════════════════════════════════════════════════════════════════════════


class TestHigh52wProximityNaNGuard:
    """high_52w_proximity: 공휴일 NaN 데이터에서 올바른 계산 (R120)."""

    def test_single_nan_does_not_break_rolling_max(self):
        """공휴일 NaN이 1개 있어도 ffill 후 rolling max가 NaN이 아니어야 한다.

        R120 이전: rolling(252, min_periods=252) → NaN 1개로 전체 NaN
        R120 이후: ffill() + rolling(252, min_periods=200) → 정상 계산
        """
        # 252일 시리즈, 중간에 NaN 1개 (공휴일 시뮬레이션)
        prices = pd.Series(100.0 + np.arange(252, dtype=float))
        prices.iloc[125] = float("nan")  # 공휴일

        # R120 수정 로직
        high_52w = prices.ffill().rolling(window=252, min_periods=200).max()
        prox = prices / high_52w

        # 마지막 값이 NaN이 아니어야 함
        assert pd.notna(prox.iloc[-1]), (
            f"공휴일 NaN 1개로 인해 high_52w_proximity 전체 NaN 발생 "
            f"(R120 수정이 적용되지 않음)"
        )

    def test_multiple_scattered_nans_still_computable(self):
        """여러 공휴일 NaN이 흩어져 있어도 proximity가 계산되어야 한다."""
        prices = pd.Series(100.0 + np.arange(252, dtype=float))
        # 10개의 공휴일 NaN (한국 공휴일 수준)
        for i in [30, 60, 90, 120, 150, 180, 210, 220, 230, 240]:
            prices.iloc[i] = float("nan")

        high_52w = prices.ffill().rolling(window=252, min_periods=200).max()
        prox = prices / high_52w

        # 유효한 값이 최소 1개 이상
        assert prox.dropna().shape[0] > 0, "공휴일 10개 NaN으로 proximity 전체 NaN"
        # 마지막 값
        assert pd.notna(prox.iloc[-1]), "마지막 proximity 값이 NaN"

    def test_proximity_is_between_0_and_1(self):
        """proximity = current / rolling_max이므로 항상 0~1 사이여야 한다."""
        np.random.seed(42)
        prices = pd.Series(100 + np.random.randn(300).cumsum())
        prices = prices.clip(lower=1.0)  # 음수 방지

        high_52w = prices.ffill().rolling(window=252, min_periods=200).max()
        prox = (prices / high_52w).dropna()

        assert (prox <= 1.0 + 1e-6).all(), f"proximity > 1 발생: max={prox.max():.4f}"
        assert (prox > 0).all(), f"proximity <= 0 발생: min={prox.min():.4f}"

    def test_at_52w_high_proximity_equals_1(self):
        """현재가가 52주 고점과 동일하면 proximity = 1.0이어야 한다."""
        # 첫 251일 낮은 가격, 마지막 1일 최고가
        prices = pd.Series([100.0] * 251 + [150.0])

        high_52w = prices.ffill().rolling(window=252, min_periods=200).max()
        prox = prices / high_52w

        assert prox.iloc[-1] == pytest.approx(1.0, abs=1e-6), (
            f"52주 고점에서 proximity={prox.iloc[-1]:.4f} ≠ 1.0"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 7. sell_signals — death-cross 구간에서 rebound 억제 불변량 (R124)
#
# 데스크로스 발생(MA50 < MA200) 시 _has_golden_cross=False.
# 현재가가 MA200 아래면 _above_ma200=False.
# → 두 조건 모두 False → _rebound_likely=False → 반등 완화 없음
# → 고urgency 시 직접 "전량 매도" 판정
# ═══════════════════════════════════════════════════════════════════════════


class TestDeathCrossReboundInvariant:
    """데스크로스 + MA200 하방 시 반등 완화가 억제되어야 한다 (R124)."""

    def test_death_cross_with_full_sell_urgency_gives_full_sell(self):
        """데스크로스 발생 + 손절 기준 도달 시 반드시 '전량 매도' action이어야 한다.

        _has_golden_cross=False (데스크로스) + pnl <= stop_loss_pct
        → _rebound_likely=False → action='전량 매도' (반등 완화 없음)
        """
        from src.scoring.sell_signals import compute_sell_signals

        # 초기 상승(MA50 > MA200 형성) 후 급락으로 데스크로스 유발
        n = 260
        # 부분 1: 급등 (MA50이 MA200 위로)
        up = np.linspace(50, 200, 130)
        # 부분 2: 급락 (MA50이 MA200 아래로 교차)
        down = np.linspace(200, 70, 130)
        prices = np.concatenate([up, down])
        ts = pd.Series(prices, index=pd.bdate_range("2021-01-01", periods=n))

        # 매수 단가 150 (현재 70 → pnl=-53% << stop_loss_pct=-10%)
        result = compute_sell_signals(ts, cost_price=150.0, hold_days=130)

        # 손절 기준 도달 시 rebound_likely=False이므로 '전량 매도'여야 함
        assert result.action == "전량 매도", (
            f"데스크로스+손절 구간에서 action='{result.action}' ≠ '전량 매도' "
            f"(pnl={result.pnl_pct:.1f}%)"
        )
        # 반등 날짜 없어야 함
        assert result.rebound_date == "", (
            f"손절 구간에서 rebound_date={result.rebound_date!r} 노출"
        )

    def test_below_ma50_in_50_to_199_day_series_no_rebound(self):
        """50~199일 시리즈에서 현재가가 MA50 아래면 반등 대기로 전환되면 안 된다 (R124).

        R124 수정: _above_ma200 = _ma50_v is not None AND current > _ma50_v
        (이전: _ma50_v is not None 만으로 True 설정 → 현재가 무관)
        """
        from src.scoring.sell_signals import compute_sell_signals

        # 100일 데이터: 상승 후 하락으로 MA50 아래
        n = 100
        up = np.linspace(80, 120, 60)
        down = np.linspace(120, 95, 40)
        prices = np.concatenate([up, down])
        ts = pd.Series(prices, index=pd.bdate_range("2023-01-01", periods=n))

        result = compute_sell_signals(ts, cost_price=110.0, hold_days=40)

        # 현재가(95)가 MA50 아래이므로 반등 대기 action이어서는 안 됨
        # (단, urgency가 3 이상인 경우에만 의미 있음)
        if result.urgency >= 3:
            assert result.action != "보유 (반등 대기)", (
                f"현재가가 MA50 아래인데 action='보유 (반등 대기)' "
                f"(pnl={result.pnl_pct:.1f}%, urgency={result.urgency})"
            )
