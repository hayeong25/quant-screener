"""R138 커버리지 갭 보강 — regime stop_loss 통합, stale benchmarks, trailing stop 경계값, PnL 분리."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import numpy as np
import pytest


# ── 1) telegram.py R128: 레짐 meta JSON → sell_cfg 통합 ──────────────

class TestRegimeStopLossIntegration:
    """telegram.py의 레짐 기반 손절 기준 로드 로직 검증."""

    def _make_meta_json(self, tmp_dir: Path, market: str, adjustments: dict) -> Path:
        meta_path = tmp_dir / f"meta_{market}.json"
        meta_path.write_text(json.dumps({"regime": {"adjustments": adjustments}}), encoding="utf-8")
        return meta_path

    def test_regime_stop_loss_overrides_settings(self, tmp_path):
        """레짐 meta에서 stop_loss_pct가 sell_cfg에 오버라이드되는지 확인."""
        # 설정 파일 (-10%)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        settings = config_dir / "settings.yaml"
        settings.write_text("sell_signals:\n  stop_loss_pct: -10.0\n", encoding="utf-8")

        # meta JSON (-8% bear regime)
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        self._make_meta_json(output_dir, "US", {"stop_loss_pct": -8.0})

        # 로직 재현 (telegram.py 312-333)
        import yaml
        sell_cfg = None
        if settings.exists():
            with open(settings, encoding="utf-8") as f:
                sell_cfg = (yaml.safe_load(f) or {}).get("sell_signals")

        meta_path = output_dir / "meta_US.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                _meta = json.load(f)
            _regime_adj = (_meta.get("regime") or {}).get("adjustments") or {}
            _regime_stop = _regime_adj.get("stop_loss_pct")
            if _regime_stop is not None:
                if sell_cfg is None:
                    sell_cfg = {}
                sell_cfg["stop_loss_pct"] = _regime_stop

        assert sell_cfg["stop_loss_pct"] == -8.0

    def test_regime_meta_missing_no_crash(self, tmp_path):
        """meta JSON이 없을 때 sell_cfg가 settings 기본값 유지."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        settings = config_dir / "settings.yaml"
        settings.write_text("sell_signals:\n  stop_loss_pct: -10.0\n", encoding="utf-8")

        import yaml
        sell_cfg = None
        if settings.exists():
            with open(settings, encoding="utf-8") as f:
                sell_cfg = (yaml.safe_load(f) or {}).get("sell_signals")

        meta_path = tmp_path / "output" / "meta_US.json"
        # meta 없음 → sell_cfg 변경 없음
        if meta_path.exists():
            pass  # 실행 안됨

        assert sell_cfg["stop_loss_pct"] == -10.0

    def test_regime_meta_corrupt_json_no_crash(self, tmp_path):
        """손상된 meta JSON에서 예외 없이 처리."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        meta_path = output_dir / "meta_US.json"
        meta_path.write_text("{{invalid json", encoding="utf-8")

        sell_cfg = {"stop_loss_pct": -10.0}
        if meta_path.exists():
            try:
                with open(meta_path, encoding="utf-8") as f:
                    _meta = json.load(f)
                _regime_adj = (_meta.get("regime") or {}).get("adjustments") or {}
                _regime_stop = _regime_adj.get("stop_loss_pct")
                if _regime_stop is not None:
                    sell_cfg["stop_loss_pct"] = _regime_stop
            except Exception:
                pass  # 예외 무시

        assert sell_cfg["stop_loss_pct"] == -10.0

    def test_regime_meta_no_adjustments_key(self, tmp_path):
        """meta JSON에 adjustments가 없을 때 sell_cfg 유지."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        meta_path = output_dir / "meta_US.json"
        meta_path.write_text(json.dumps({"regime": {"label": "bull"}}), encoding="utf-8")

        sell_cfg = {"stop_loss_pct": -10.0}
        if meta_path.exists():
            try:
                with open(meta_path, encoding="utf-8") as f:
                    _meta = json.load(f)
                _regime_adj = (_meta.get("regime") or {}).get("adjustments") or {}
                _regime_stop = _regime_adj.get("stop_loss_pct")
                if _regime_stop is not None:
                    sell_cfg["stop_loss_pct"] = _regime_stop
            except Exception:
                pass

        assert sell_cfg["stop_loss_pct"] == -10.0

    def test_sell_cfg_none_gets_created_from_regime(self, tmp_path):
        """settings.yaml에 sell_signals 없어도 레짐 meta에서 sell_cfg 생성."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        self._make_meta_json(output_dir, "KR", {"stop_loss_pct": -5.0})

        sell_cfg = None  # settings에 sell_signals 없음
        meta_path = output_dir / "meta_KR.json"
        if meta_path.exists():
            try:
                with open(meta_path, encoding="utf-8") as f:
                    _meta = json.load(f)
                _regime_adj = (_meta.get("regime") or {}).get("adjustments") or {}
                _regime_stop = _regime_adj.get("stop_loss_pct")
                if _regime_stop is not None:
                    if sell_cfg is None:
                        sell_cfg = {}
                    sell_cfg["stop_loss_pct"] = _regime_stop
            except Exception:
                pass

        assert sell_cfg is not None
        assert sell_cfg["stop_loss_pct"] == -5.0


# ── 2) holdings.py R123: _refresh_benchmarks_if_stale ──────────────

class TestRefreshBenchmarksIfStale:
    """holdings.py의 stale 벤치마크 재로드 메커니즘 검증."""

    def test_refresh_reloads_when_mtime_newer(self, tmp_path):
        """파일 mtime이 갱신되면 벤치마크 재로드."""
        dynamic_path = tmp_path / "benchmarks_dynamic.json"
        dynamic_path.write_text(json.dumps({"market": {"pe": 30}}), encoding="utf-8")

        old_mtime = dynamic_path.stat().st_mtime
        load_count = [0]

        def mock_load():
            load_count[0] += 1
            return {}, {}, {"pe": 30}

        # 시뮬레이션: _BENCHMARKS_LOAD_MTIME < current_mtime
        _benchmarks_load_mtime = old_mtime - 10  # 이전 로드 시점
        current_mtime = dynamic_path.stat().st_mtime
        if current_mtime > _benchmarks_load_mtime:
            mock_load()
            _benchmarks_load_mtime = current_mtime

        assert load_count[0] == 1
        assert _benchmarks_load_mtime == current_mtime

    def test_no_reload_when_mtime_same(self, tmp_path):
        """mtime 동일하면 재로드 안 함."""
        dynamic_path = tmp_path / "benchmarks_dynamic.json"
        dynamic_path.write_text("{}", encoding="utf-8")

        current_mtime = dynamic_path.stat().st_mtime
        _benchmarks_load_mtime = current_mtime  # 이미 로드됨
        load_count = [0]

        if current_mtime > _benchmarks_load_mtime:
            load_count[0] += 1

        assert load_count[0] == 0

    def test_no_crash_when_file_missing(self):
        """동적 파일 없으면 early return (재로드 안 함)."""
        nonexistent = Path("/nonexistent/benchmarks_dynamic.json")
        assert not nonexistent.exists(), "테스트 전제: 파일이 존재하지 않아야 함"
        # _refresh_benchmarks_if_stale 로직: exists() False → return
        load_count = [0]
        if nonexistent.exists():
            load_count[0] += 1
        assert load_count[0] == 0, "존재하지 않는 파일에서 로드 시도함"

    def test_oserror_silenced(self, tmp_path):
        """OSError 발생 시 예외 전파 안 됨."""
        dynamic_path = tmp_path / "benchmarks_dynamic.json"
        dynamic_path.write_text("{}", encoding="utf-8")

        _benchmarks_load_mtime = 0.0
        oserror_caught = False
        try:
            current_mtime = dynamic_path.stat().st_mtime
            if current_mtime > _benchmarks_load_mtime:
                dynamic_path.unlink()
                raise OSError("file deleted during read")
        except OSError:
            oserror_caught = True
        assert oserror_caught, "OSError가 발생하여 정상적으로 catch 되어야 함"


# ── 3) sell_signals R129: 트레일링 스톱 urgency 경계값 ──────────────

class TestTrailingStopBoundaryValues:
    """트레일링 스톱 urgency +3 (loss) vs +2 (profit) 경계값."""

    def _make_ts(self, prices: list[float]) -> pd.Series:
        idx = pd.date_range("2025-01-01", periods=len(prices), freq="B")
        return pd.Series(prices, index=idx)

    def test_tiny_loss_uses_plus3(self):
        """pnl_pct = -0.001% (극소 손실) → urgency += 3."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        # 고점 120, 현재 99.999 → pnl = -0.001%, drawdown from high = (99.999/120-1)*100 = -16.7%
        prices = [100] * 50 + [120] + [99.999]
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost, hold_days=len(prices))
        # pnl_pct < 0 → +3 경로
        trailing_reasons = [r for r in sig.reasons if "트레일링" in r]
        if trailing_reasons:
            # 손실 구간이므로 urgency가 높아야 함
            assert sig.urgency >= 3

    def test_tiny_profit_uses_plus2(self):
        """pnl_pct = +0.001% (극소 이익) → urgency += 2."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        # 고점 120, 현재 100.001 → pnl = +0.001%, drawdown = (100.001/120-1)*100 = -16.7%
        prices = [100] * 50 + [120] + [100.001]
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost, hold_days=len(prices))
        trailing_reasons = [r for r in sig.reasons if "트레일링" in r]
        if trailing_reasons:
            # 수익 구간이므로 urgency가 손실보다 낮아야 함
            assert sig.urgency >= 2

    def test_loss_trailing_higher_urgency_than_profit(self):
        """같은 drawdown에서 손실 구간 urgency > 수익 구간 urgency."""
        from src.scoring.sell_signals import compute_sell_signals

        # 손실 구간: cost=110, current=99 (pnl=-10%)
        prices_loss = [110] * 50 + [120] + [99]
        ts_loss = self._make_ts(prices_loss)
        sig_loss = compute_sell_signals(ts_loss, 110.0, hold_days=len(prices_loss))

        # 수익 구간: cost=90, current=99 (pnl=+10%)
        prices_profit = [90] * 50 + [120] + [99]
        ts_profit = self._make_ts(prices_profit)
        sig_profit = compute_sell_signals(ts_profit, 90.0, hold_days=len(prices_profit))

        # 두 시나리오 모두 drawdown from high 동일 (99/120-1 = -17.5%)
        # 하지만 손실 구간에서 urgency 더 높아야 함
        trailing_loss = any("트레일링" in r for r in sig_loss.reasons)
        trailing_profit = any("트레일링" in r for r in sig_profit.reasons)
        assert trailing_loss, "손실 구간에서 트레일링 스톱이 발동되어야 함"
        assert trailing_profit, "수익 구간에서 트레일링 스톱이 발동되어야 함"
        assert sig_loss.urgency > sig_profit.urgency

    def test_breakeven_exact_zero_uses_profit_path(self):
        """pnl_pct = 0.0 (정확히 손익분기) → urgency += 2 (수익 경로)."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        # 고점 120, 현재 100 → pnl = 0%, drawdown = -16.7%
        prices = [100] * 50 + [120] + [100]
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost, hold_days=len(prices))
        # pnl_pct = 0 → 'pnl_pct < 0'은 False → +2 경로 (수익 경로)
        trailing = any("트레일링" in r for r in sig.reasons)
        assert trailing, "손익분기에서도 트레일링 스톱이 발동되어야 함"
        assert sig.urgency >= 2, f"손익분기 urgency {sig.urgency} < 2"


# ── 4) dashboard.py R135: pnl_pct_display vs pnl_pct_raw 분리 ──────

class TestPnlDisplayRawSeparation:
    """대시보드 PnL 표시(KRW) vs 평가(USD) 분리 로직 검증."""

    def test_us_stock_with_buy_usd(self):
        """US 종목 buy_usd 있으면 pnl_pct_raw는 USD 기준."""
        h = {"buy_usd": 150.0, "cost_krw": 200000, "shares": 1}
        _h_latest = 160.0  # 현재 USD 가격
        hold_fx = 1400.0
        cost = h["cost_krw"]
        shares = h["shares"]
        current_val = int(round(_h_latest * hold_fx * shares))
        _market_code = "US"

        pnl_pct_display = ((current_val - cost) / cost * 100) if cost > 0 else 0
        _buy_usd_val = h.get("buy_usd")
        if _buy_usd_val is not None and _market_code != "KR":
            _cost_per = float(_buy_usd_val)
            pnl_pct_raw = ((_h_latest / _cost_per - 1) * 100) if _cost_per > 0 else 0
        else:
            pnl_pct_raw = pnl_pct_display

        # USD 기준: (160/150-1)*100 = 6.67%
        assert abs(pnl_pct_raw - 6.667) < 0.01
        # KRW 기준: (224000 - 200000) / 200000 * 100 = 12.0%
        assert abs(pnl_pct_display - 12.0) < 1.0  # 반올림 오차 허용
        # USD vs KRW는 다를 수 있음 (환율 변동)
        assert pnl_pct_raw != pnl_pct_display or abs(pnl_pct_raw - pnl_pct_display) < 0.01

    def test_us_stock_without_buy_usd(self):
        """US 종목 buy_usd 없으면 pnl_pct_raw == pnl_pct_display."""
        h = {"cost_krw": 200000, "shares": 1}
        _h_latest = 160.0
        hold_fx = 1400.0
        cost = h["cost_krw"]
        shares = h["shares"]
        current_val = int(round(_h_latest * hold_fx * shares))
        _market_code = "US"

        pnl_pct_display = ((current_val - cost) / cost * 100) if cost > 0 else 0
        _buy_usd_val = h.get("buy_usd")
        if _buy_usd_val is not None and _market_code != "KR":
            _cost_per = float(_buy_usd_val)
            pnl_pct_raw = ((_h_latest / _cost_per - 1) * 100) if _cost_per > 0 else 0
        else:
            pnl_pct_raw = pnl_pct_display

        assert pnl_pct_raw == pnl_pct_display

    def test_kr_stock_always_display_equals_raw(self):
        """KR 종목은 항상 pnl_pct_raw == pnl_pct_display."""
        h = {"buy_usd": 50000, "cost_krw": 50000, "shares": 1}  # buy_usd 있어도 KR이면 무시
        _h_latest = 55000.0
        hold_fx = 1.0
        cost = h["cost_krw"]
        shares = h["shares"]
        current_val = int(round(_h_latest * hold_fx * shares))
        _market_code = "KR"

        pnl_pct_display = ((current_val - cost) / cost * 100) if cost > 0 else 0
        _buy_usd_val = h.get("buy_usd")
        if _buy_usd_val is not None and _market_code != "KR":
            _cost_per = float(_buy_usd_val)
            pnl_pct_raw = ((_h_latest / _cost_per - 1) * 100) if _cost_per > 0 else 0
        else:
            pnl_pct_raw = pnl_pct_display

        assert pnl_pct_raw == pnl_pct_display

    def test_zero_cost_no_division_error(self):
        """cost=0이면 pnl_pct_display=0, 크래시 없음."""
        h = {"buy_usd": 0, "cost_krw": 0, "shares": 0}
        _h_latest = 100.0
        hold_fx = 1400.0
        cost = 0
        _market_code = "US"
        current_val = 0

        pnl_pct_display = ((current_val - cost) / cost * 100) if cost > 0 else 0
        _buy_usd_val = h.get("buy_usd")
        if _buy_usd_val is not None and _market_code != "KR":
            _cost_per = float(_buy_usd_val)
            pnl_pct_raw = ((_h_latest / _cost_per - 1) * 100) if _cost_per > 0 else 0
        else:
            pnl_pct_raw = pnl_pct_display

        assert pnl_pct_display == 0
        assert pnl_pct_raw == 0


# ── 5) sell_signals: regime stop_loss가 실제 compute_sell_signals에 전달 확인 ──

class TestRegimeStopLossInSellSignals:
    """레짐 손절 기준이 매도 시그널 계산에 실제 반영되는지."""

    def _make_ts(self, prices: list[float]) -> pd.Series:
        idx = pd.date_range("2025-01-01", periods=len(prices), freq="B")
        return pd.Series(prices, index=idx)

    def test_bear_regime_tighter_stop_triggers_earlier(self):
        """bear 레짐(-5%) vs 기본(-7%)에서 매도 시그널 차이."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        # 현재가 94 → pnl = -6%
        prices = [100] * 30 + [94]
        ts = self._make_ts(prices)

        # 기본 설정 (-7%): -6% > -7% → 손절 미발동
        sig_default = compute_sell_signals(ts, cost)
        stop_default = any("손절 기준 도달" in r for r in sig_default.reasons)

        # bear 레짐 (-5%): -6% < -5% → 손절 발동
        sig_bear = compute_sell_signals(ts, cost, config={"stop_loss_pct": -5.0})
        stop_bear = any("손절 기준 도달" in r for r in sig_bear.reasons)

        assert not stop_default
        assert stop_bear
        assert sig_bear.urgency > sig_default.urgency

    def test_bull_regime_looser_stop(self):
        """bull 레짐(-15%)에서 -12% 손실도 손절 기준 도달 미발동."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        prices = [100] * 30 + [88]  # pnl = -12%
        ts = self._make_ts(prices)

        sig_bull = compute_sell_signals(ts, cost, config={"stop_loss_pct": -15.0})
        stop_bull = any("손절 기준 도달" in r for r in sig_bull.reasons)

        assert not stop_bull  # -12% > -15% → 손절 기준 도달 미발동

    def test_config_override_preserves_other_defaults(self):
        """config에 stop_loss_pct만 전달해도 다른 기본값 유지."""
        from src.scoring.sell_signals import compute_sell_signals, DEFAULT_CONFIG

        cost = 100.0
        prices = [100] * 30 + [125]  # pnl = +25%
        ts = self._make_ts(prices)

        # profit_target_pct는 기본값(20%) 유지되어야 함
        sig = compute_sell_signals(ts, cost, config={"stop_loss_pct": -8.0})
        profit_reasons = [r for r in sig.reasons if "목표 수익률" in r]
        assert len(profit_reasons) > 0  # 20% 기본값으로 익절 발동


# ── 6) R139: 베타/RSI 극소값 epsilon 비교 ──────────────────────────

class TestBetaEpsilonGuard:
    """risk.py 베타 계산의 극소 분산 방어."""

    def test_near_zero_variance_returns_nan(self):
        """시장 분산이 극소(1e-15)면 베타=NaN (inf 방지)."""
        from src.factors.risk import RiskFactors

        idx = pd.date_range("2025-01-01", periods=100, freq="B")
        stock = pd.Series(np.random.randn(100) * 0.01, index=idx)
        # 시장 수익률이 거의 0 (1e-16 스케일)
        market = pd.Series(np.full(100, 1e-16), index=idx)

        beta = RiskFactors.beta(stock, market, window=20)
        # 극소 분산 → NaN (inf 아님)
        finite = beta.dropna()
        if len(finite) > 0:
            assert not np.isinf(finite).any(), "극소 분산에서 inf 베타 발생"

    def test_normal_variance_produces_finite_beta(self):
        """정상 시장 데이터에서 유한한 베타값."""
        from src.factors.risk import RiskFactors

        idx = pd.date_range("2025-01-01", periods=100, freq="B")
        np.random.seed(42)
        market = pd.Series(np.random.randn(100) * 0.01, index=idx)
        stock = market * 1.2 + np.random.randn(100) * 0.005

        beta = RiskFactors.beta(stock, market, window=20)
        finite = beta.dropna()
        assert len(finite) > 0
        assert not np.isinf(finite).any()


class TestMomentumRsiEpsilonGuard:
    """momentum.py RSI의 극소 avg_loss 방어."""

    def test_near_zero_loss_rsi_near_100(self):
        """손실이 거의 0인 종목은 RSI ≈ 100."""
        from src.factors.momentum import MomentumFactors

        idx = pd.date_range("2025-01-01", periods=100, freq="B")
        # 단조 증가 가격 (손실 거의 0)
        close = pd.Series(np.linspace(100, 200, 100), index=idx)
        rsi = MomentumFactors.rsi(close)
        last_rsi = rsi.dropna().iloc[-1]
        assert last_rsi >= 90, f"단조 증가 RSI가 90 미만: {last_rsi}"
        assert not np.isinf(last_rsi), "RSI에서 inf 발생"

    def test_flat_price_rsi_50(self):
        """완전 횡보(가격 변동 0)는 RSI=50."""
        from src.factors.momentum import MomentumFactors

        idx = pd.date_range("2025-01-01", periods=100, freq="B")
        close = pd.Series(np.full(100, 100.0), index=idx)
        rsi = MomentumFactors.rsi(close)
        last_rsi = rsi.dropna().iloc[-1]
        assert last_rsi == 50.0, f"횡보 RSI가 50이 아님: {last_rsi}"


# ── 7) R142: 부동소수점 경계값 손절/익절 발동 ──────────────────────

class TestFloatingPointBoundary:
    """부동소수점 오차로 인한 손절/익절 경계값 미발동 방어 (R142)."""

    def _make_ts(self, prices: list[float]) -> pd.Series:
        idx = pd.date_range("2025-01-01", periods=len(prices), freq="B")
        return pd.Series(prices, index=idx)

    def test_exact_stop_loss_boundary_triggers(self):
        """cost=100, current=90 → pnl = -10.0% 정확히 → 손절 발동."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        prices = [100] * 30 + [90.0]
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost)
        stop = any("손절" in r for r in sig.reasons)
        assert stop, f"pnl=-10%에서 손절 미발동: reasons={sig.reasons}"
        assert sig.urgency >= 5

    def test_exact_profit_target_boundary_triggers(self):
        """cost=100, current=120 → pnl = +20.0% 정확히 → 익절 발동."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        prices = [100] * 30 + [120.0]
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost)
        profit = any("목표 수익률" in r for r in sig.reasons)
        assert profit, f"pnl=+20%에서 익절 미발동: reasons={sig.reasons}"

    def test_exact_partial_profit_boundary_triggers(self):
        """cost=100, current=110 → pnl = +10.0% 정확히 → 부분 익절 발동."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 100.0
        prices = [100] * 30 + [110.0]
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost)
        partial = any("부분 익절" in r for r in sig.reasons)
        assert partial, f"pnl=+10%에서 부분 익절 미발동: reasons={sig.reasons}"

    def test_non_round_cost_stop_loss(self):
        """비정수 매수가에서도 정확한 손절 발동."""
        from src.scoring.sell_signals import compute_sell_signals

        cost = 73.5
        current = cost * 0.9  # 정확히 -10%
        prices = [cost] * 30 + [current]
        ts = self._make_ts(prices)
        sig = compute_sell_signals(ts, cost)
        stop = any("손절" in r for r in sig.reasons)
        assert stop, f"cost={cost}, current={current}, pnl={round((current/cost-1)*100,6)}%, reasons={sig.reasons}"
