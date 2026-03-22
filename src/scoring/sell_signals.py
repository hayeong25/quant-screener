"""매도 시그널 모듈 — 체계적 매도 타이밍을 제공한다.

수익 실현, 손절, 트레일링 스톱, 기술적 매도 시그널을 종합하여
보유 종목에 대한 매도 판단을 내린다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .moving_averages import is_above_ma, safe_ma_value
from .timing import compute_adx, compute_bollinger, compute_macd_crossover, compute_rsi

logger = logging.getLogger(__name__)


@dataclass
class SellSignal:
    """매도 시그널 결과."""

    action: str           # "보유", "일부 매도", "전량 매도", "보유 (반등 대기)"
    urgency: int          # 0(안전) ~ 7+(즉시 매도)
    reasons: list[str]    # 매도 사유 리스트
    stop_loss_price: float | None = None
    trailing_stop_price: float | None = None
    pnl_pct: float = 0.0  # 현재 손익률 (%)
    rebound_date: str = ""  # 예상 반등일 (빈 문자열이면 해당 없음)
    sell_pct: int = 0      # 권장 매도 비율 (0~100%)

    @property
    def summary(self) -> str:
        """한 줄 요약 문자열."""
        label = sell_urgency_label(self.urgency)
        reason_str = ", ".join(self.reasons[:3])
        sell_info = f" ({self.sell_pct}%)" if self.sell_pct > 0 else ""
        return f"[{label}] {self.action}{sell_info} | {reason_str}"


# ── 동적 익절/트레일링 바운드 ───────────────────────────────────────────
MIN_PARTIAL_PROFIT_PCT = 3.0    # 부분 익절 하한
MAX_PARTIAL_PROFIT_PCT = 20.0   # 부분 익절 상한
MIN_PROFIT_TARGET_PCT = 5.0     # 목표 수익률 하한 (partial + 2.0)
MAX_PROFIT_TARGET_PCT = 30.0    # 목표 수익률 상한
MIN_TRAILING_STOP_PCT = 3.0     # 수익 구간 트레일링 스톱 하한
MAX_TRAILING_STOP_PCT = 10.0    # 수익 구간 트레일링 스톱 상한

# ── 기본 설정 ──────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "profit_target_pct": 15.0,       # 목표 수익률 (%) — 동적 기준 fallback
    "partial_profit_pct": 8.0,       # 부분 익절 기준 (%) — 동적 기준 fallback
    "profit_trailing_stop_pct": 5.0, # 수익 구간 트레일링 스톱 (%) — 동적 기준 fallback
    "stop_loss_pct": -6.0,           # 손절 기준 (%) — settings.yaml 기본값과 일치
    "trailing_stop_pct": 10.0,       # 트레일링 스톱 (고점 대비 %) — settings.yaml 기본값과 일치
    "rsi_overbought": 75,            # RSI 과매수
    "max_hold_days": 90,             # 최대 보유 기간 (일)
    "dynamic_profit_targets": True,  # 종목별 동적 익절 기준 사용
}


def _count_consecutive_down(ts: pd.Series, max_lookback: int = 8) -> int:
    """최근 연속 하락일 수를 센다."""
    count = 0
    for i in range(1, min(max_lookback, len(ts))):
        cur, prev = ts.iloc[-i], ts.iloc[-i - 1]
        if pd.notna(cur) and pd.notna(prev) and float(cur) < float(prev):
            count += 1
        else:
            break
    return count


def _compute_dynamic_profit_targets(
    ts: pd.Series,
) -> tuple[float, float, float]:
    """종목의 과거 변동 패턴을 분석하여 동적 익절/트레일링 기준을 산출한다.

    알고리즘:
      1. 10일 양의 수익률 중앙값 → 부분 익절 (전형적 2주 랠리)
      2. 20일 양의 수익률 75% 분위 → 목표 수익률 (강한 1개월 랠리)
      3. 일간 변동성 × 3 → 수익 구간 트레일링 스톱 (3σ 이상 하락만 감지)

    Returns:
        (partial_profit_pct, profit_target_pct, profit_trailing_stop_pct)
    """
    daily_ret = ts.pct_change(fill_method=None).dropna()
    if len(daily_ret) < 40:
        return (
            DEFAULT_CONFIG["partial_profit_pct"],
            DEFAULT_CONFIG["profit_target_pct"],
            DEFAULT_CONFIG["profit_trailing_stop_pct"],
        )

    _std_scalar = float(daily_ret.std())
    daily_vol = (_std_scalar if pd.notna(_std_scalar) else 0.0) * 100

    # 10일/20일 수익률 분포
    ret_10d = ts.pct_change(periods=10, fill_method=None).dropna() * 100
    ret_20d = ts.pct_change(periods=20, fill_method=None).dropna() * 100

    # 양의 수익률만 추출 → 상승 구간의 전형적 크기
    pos_10d = ret_10d[ret_10d > 0]
    pos_20d = ret_20d[ret_20d > 0]

    if len(pos_10d) >= 5 and len(pos_20d) >= 5:
        partial = float(pos_10d.median())
        partial = partial if pd.notna(partial) else daily_vol * (5 ** 0.5) * 2.5
        target = float(pos_20d.quantile(0.75))
        target = target if pd.notna(target) else daily_vol * (5 ** 0.5) * 4.0
    else:
        # 데이터 부족 → 변동성 기반 fallback
        weekly_range = daily_vol * (5 ** 0.5)
        partial = weekly_range * 2.5
        target = weekly_range * 4.0

    # NaN 방어 후 바운드 적용 (max/min은 NaN과 비교 시 비결정적)
    partial = partial if pd.notna(partial) else DEFAULT_CONFIG["partial_profit_pct"]
    target = target if pd.notna(target) else DEFAULT_CONFIG["profit_target_pct"]
    partial = round(max(MIN_PARTIAL_PROFIT_PCT, min(MAX_PARTIAL_PROFIT_PCT, partial)), 1)
    target = round(max(partial + 2.0, min(MAX_PROFIT_TARGET_PCT, target)), 1)
    # 수익 구간 트레일링 스톱: 일간 변동성의 3배 (정상 노이즈 범위 밖에서만 발동)
    trailing = round(max(MIN_TRAILING_STOP_PCT, min(MAX_TRAILING_STOP_PCT, daily_vol * 3)), 1)

    return partial, target, trailing


def compute_sell_signals(
    ts: pd.Series,
    cost_price: float,
    hold_days: int = 0,
    config: dict | None = None,
    checklist_data: dict | None = None,
    regime: str = "",
) -> SellSignal:
    """보유 종목에 대한 매도 시그널을 분석한다.

    Args:
        ts: 최근 3개월 이상의 가격 시계열
        cost_price: 매수 평균 단가
        hold_days: 보유 일수
        config: 매도 기준 설정 (None이면 기본값)
        checklist_data: 건전성 체크리스트 데이터 (None이면 체크리스트 미적용)
            - ticker: 종목 티커
            - screening_tickers: 최신 스크리닝 추천 종목 리스트
            - eps_growth_yoy: EPS 성장률 (%, 음수면 감소)
            - above_ma200: 200일 이평선 위 여부 (bool)

    Returns:
        SellSignal
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    # YAML에서 빈 값(None)이 기본값을 덮어쓰는 것 방지
    for k, v in DEFAULT_CONFIG.items():
        if cfg.get(k) is None:
            cfg[k] = v
    # stop_loss_pct 부호 검증: 양수면 음수로 보정 (오타 방어)
    if cfg["stop_loss_pct"] > 0:
        logger.warning("stop_loss_pct %.1f > 0 — 음수로 보정 (%.1f → %.1f)",
                        cfg["stop_loss_pct"], cfg["stop_loss_pct"], -cfg["stop_loss_pct"])
        cfg["stop_loss_pct"] = -cfg["stop_loss_pct"]
    # 알려지지 않은 키 경고 (오타 감지)
    _known_keys = set(DEFAULT_CONFIG) | {"_skip_regime_stop"}
    _unknown = [k for k in cfg if k not in _known_keys]
    if _unknown:
        logger.warning("매도 설정에 알 수 없는 키: %s (오타 확인 필요)", _unknown)

    # 레짐별 조정: stop_loss + profit_target + trailing_stop
    # _skip_regime_stop: meta에서 stop_loss를 이미 설정한 경우 이중 조정 방지
    _skip_stop = cfg.pop("_skip_regime_stop", False)
    if regime == "bear":
        if not _skip_stop:
            cfg["stop_loss_pct"] = min(cfg["stop_loss_pct"] + 2, -2.0)  # -6 → -4
        cfg["profit_target_pct"] = cfg.get("profit_target_pct", 15) * 0.7  # 익절 목표 30% 낮춤
    elif regime == "bull":
        if not _skip_stop:
            cfg["stop_loss_pct"] = min(cfg["stop_loss_pct"] - 1, -3.0)  # -6 → -7
        cfg["profit_trailing_stop_pct"] = cfg.get("profit_trailing_stop_pct", 5.0) * 1.3  # 트레일링 완화

    reasons: list[str] = []
    urgency = 0

    if len(ts) < 5 or pd.isna(cost_price) or cost_price <= 0:
        return SellSignal(action="보유", urgency=0, reasons=["데이터 부족"])

    current = float(ts.iloc[-1])
    if pd.isna(current) or not (float("-inf") < current < float("inf")):
        return SellSignal(action="보유", urgency=0, reasons=["데이터 부족"])
    pnl_pct = round((current / cost_price - 1) * 100, 6)
    if pnl_pct == 0:
        pnl_pct = 0.0  # -0.0 방지

    # ── 종목별 동적 익절 기준 산출 ──
    if cfg.get("dynamic_profit_targets", True):
        _dyn_partial, _dyn_target, _dyn_trailing = _compute_dynamic_profit_targets(ts)
        # 레짐 조정 반영: bear 시장에서는 동적 기준도 축소
        if regime == "bear":
            _dyn_partial *= 0.7
            _dyn_target *= 0.7
        elif regime == "bull":
            _dyn_trailing *= 1.3  # 불장에서 트레일링 완화
        # 바운드 재적용 (레짐 조정 후 MIN/MAX 초과 방지)
        _dyn_partial = max(MIN_PARTIAL_PROFIT_PCT, min(MAX_PARTIAL_PROFIT_PCT, _dyn_partial))
        _dyn_target = max(_dyn_partial + 2.0, min(MAX_PROFIT_TARGET_PCT, _dyn_target))
        _dyn_trailing = max(MIN_TRAILING_STOP_PCT, min(MAX_TRAILING_STOP_PCT, _dyn_trailing))
        cfg["partial_profit_pct"] = round(_dyn_partial, 1)
        cfg["profit_target_pct"] = round(_dyn_target, 1)
        cfg["profit_trailing_stop_pct"] = round(_dyn_trailing, 1)
        logger.debug(
            "동적 익절 기준: partial=%.1f%%, target=%.1f%%, trailing=%.1f%%",
            _dyn_partial, _dyn_target, _dyn_trailing,
        )

    # ── 1) 수익 실현 (Profit Target) ──
    if pnl_pct >= cfg["profit_target_pct"]:
        reasons.append(
            f"🎯 목표 수익률 달성 ({pnl_pct:+.1f}% ≥ 기준 {cfg['profit_target_pct']:.1f}%) → 전량 매도 권장"
        )
        urgency += 4  # 단독으로 전량 매도 보장 (urgency >= 5)
    elif pnl_pct >= cfg["partial_profit_pct"]:
        reasons.append(
            f"💰 부분 익절 구간 ({pnl_pct:+.1f}% ≥ 기준 {cfg['partial_profit_pct']:.1f}%) → 일부 매도 권장"
        )
        urgency += 3  # 단독으로 매도 알림 보장 (urgency >= 3)

    # ── 2) 손절 (Stop-Loss) — 즉시 전량 매도 ──
    stop_loss_price = cost_price * (1 + cfg["stop_loss_pct"] / 100)
    if pnl_pct <= cfg["stop_loss_pct"]:
        reasons.append(f"손절 기준 도달 ({pnl_pct:+.1f}%)")
        urgency += 5  # 전량 매도 보장 (사용자 기준: 손실 최소화)

    # ── 3) 트레일링 스톱 (고점 대비 하락, breakeven 포함) ──
    trailing_stop_price = None
    # hold_days=0(미지정)이면 최대 90거래일(약 4.5개월)로 제한하여
    # 수년 전 고점 기준 트레일링 스톱이 무의미해지는 것을 방지
    # hold_days는 달력일이므로 거래일로 변환 (주 5/7)
    _trading_days = max(1, int(hold_days * 5 / 7)) if hold_days > 0 else 0
    if 0 < _trading_days < len(ts):
        ts_since_buy = ts.iloc[-_trading_days:]
    elif hold_days == 0:
        ts_since_buy = ts.iloc[-min(90, len(ts)):]
    else:
        ts_since_buy = ts
    high_since_buy = float(ts_since_buy.max())

    # 수익 구간에서는 더 타이트한 트레일링 스톱 적용 (수익 보호)
    _profit_ts_pct = cfg.get("profit_trailing_stop_pct", 5.0)
    _base_ts_pct = cfg["trailing_stop_pct"]
    # 변동성 적응: 고변동성 종목만 스톱 확대 (기본값 이하로 축소하지 않음)
    _daily_ret = ts.pct_change(fill_method=None).dropna()
    if len(_daily_ret) > 10:
        _daily_vol = float(_daily_ret.std())
        _vol_annual = _daily_vol * (252 ** 0.5) * 100
        # 30% 변동성 = 1.0배, 높을수록 넓게 (1.0~1.5배, 축소 없음)
        _vol_scale = max(1.0, min(1.5, _vol_annual / 30.0))
        _base_ts_pct = _base_ts_pct * _vol_scale
        _profit_ts_pct = _profit_ts_pct * _vol_scale
    _effective_ts_pct = _profit_ts_pct if pnl_pct >= cfg["partial_profit_pct"] else _base_ts_pct

    if high_since_buy > cost_price:
        trailing_stop_price = high_since_buy * (1 - _effective_ts_pct / 100)
        drawdown_from_high = round((current / high_since_buy - 1) * 100, 6)
        if drawdown_from_high <= -_effective_ts_pct:
            if pnl_pct >= cfg["partial_profit_pct"]:
                reasons.append(
                    f"💰 수익 보호 트레일링 스톱 ({drawdown_from_high:+.1f}% from high, 수익 {pnl_pct:+.1f}%)"
                )
                urgency += 3  # 수익 구간: 강력 매도 (수익 확보)
            else:
                reasons.append(
                    f"트레일링 스톱 ({drawdown_from_high:+.1f}% from high)"
                )
                # 손실 구간에서 트레일링 스톱 발동: +3 (긴급도 강화 → urgency 5+ = 전량 매도 보장)
                # 중립 구간에서 트레일링 스톱 발동: +2 (기존 동작 유지)
                urgency += 3 if pnl_pct < 0 else 2

    # ── 4) 기술적 매도 시그널 ──
    rsi = 50.0  # 기본값 (데이터 부족 시)
    if len(ts) >= 20:
        # RSI 과매수
        rsi = compute_rsi(ts)
        if rsi >= cfg["rsi_overbought"]:
            reasons.append(f"RSI 과매수 ({rsi:.0f})")
            urgency += 1

        # MACD 데드크로스
        if len(ts) >= 36:
            hist_now, hist_prev = compute_macd_crossover(ts)
            if hist_now < 0 and hist_prev >= 0:
                reasons.append("MACD 데드크로스")
                urgency += 1

        # 볼린저 상단 돌파 후 되돌림
        bb_upper, _, _ = compute_bollinger(ts)
        if bb_upper > 0:
            prev_price = float(ts.iloc[-2]) if len(ts) >= 2 and pd.notna(ts.iloc[-2]) else current
            if prev_price >= bb_upper and current < bb_upper:
                reasons.append("볼린저 상단 이탈")
                urgency += 1

        # MA20 하향 이탈 (기존 상승 추세에서)
        ma20 = safe_ma_value(ts, 20, -1)
        if ma20 is not None and len(ts) >= 25:
            ma20_prev = safe_ma_value(ts, 20, -5)
            if ma20_prev is not None:
                was_above = is_above_ma(ts, 20, -5)
                now_below = current < ma20
                if was_above and now_below:
                    reasons.append("MA20 하향 이탈")
                    urgency += 1

    # ── 5) 거래량 급증 (매도 압력) ──
    if len(ts) >= 20:
        try:
            # ts가 price series인 경우 volume은 별도로 전달되지 않으므로
            # 가격 변동폭으로 매도 압력 대용 (가격 하락 + 변동성 확대)
            # _daily_ret은 트레일링 스톱 블록에서 이미 계산됨 (중복 제거)
            if len(_daily_ret) >= 5:
                recent_vol = float(_daily_ret.iloc[-5:].std())
                avg_vol = _daily_vol if len(_daily_ret) > 10 else float(_daily_ret.std())
                last_ret = float(_daily_ret.iloc[-1])
                # 최근 5일 변동성이 평균의 2배 이상 + 하락 중
                if avg_vol > 0 and recent_vol / avg_vol > 2.0 and last_ret < -0.01:
                    reasons.append(f"변동성 급등 (최근 {recent_vol/avg_vol:.1f}배)")
                    urgency += 1
        except Exception as e:
            logger.debug("변동성 분석 실패: %s", e)

    # ── 6) 연속 하락일 ──
    if len(ts) >= 5:
        consecutive_down = _count_consecutive_down(ts)
        if consecutive_down >= 5:
            reasons.append(f"연속 {consecutive_down}일 하락")
            urgency += 2
        elif consecutive_down >= 3:
            reasons.append(f"연속 {consecutive_down}일 하락")
            urgency += 1

    # ── 7) 데스크로스 (MA50 < MA200) ──
    # MA50/MA200 rolling은 1회만 계산 (반등 분석에서도 재사용)
    _cached_ma50 = ts.rolling(50).mean() if len(ts) >= 50 else None
    _cached_ma200 = ts.rolling(200).mean() if len(ts) >= 200 else None
    _cached_ma50_now = float(_cached_ma50.iloc[-1]) if _cached_ma50 is not None and pd.notna(_cached_ma50.iloc[-1]) else None
    _cached_ma200_now = float(_cached_ma200.iloc[-1]) if _cached_ma200 is not None and pd.notna(_cached_ma200.iloc[-1]) else None

    if _cached_ma200 is not None and _cached_ma50_now is not None and _cached_ma200_now is not None:
        # 5일 전 비교로 최근 크로스 감지
        if pd.notna(_cached_ma50.iloc[-5]) and pd.notna(_cached_ma200.iloc[-5]):
            ma50_prev = float(_cached_ma50.iloc[-5])
            ma200_prev = float(_cached_ma200.iloc[-5])
            if ma50_prev >= ma200_prev and _cached_ma50_now < _cached_ma200_now:
                reasons.append("데스크로스 (MA50 < MA200)")
                urgency += 2

    # ── 8) 보유 기간 경고 ──
    if hold_days >= cfg["max_hold_days"]:
        if pnl_pct < -5:
            reasons.append(f"장기 보유 ({hold_days}일), 손실 지속 ({pnl_pct:+.1f}%)")
            urgency += 2
        elif pnl_pct < 0:
            reasons.append(f"장기 보유 ({hold_days}일), 소폭 손실 ({pnl_pct:+.1f}%)")
            urgency += 1
        elif pnl_pct < 5:
            reasons.append(f"장기 보유 ({hold_days}일), 수익 미미 ({pnl_pct:+.1f}%)")
            urgency += 1

    # ── 9) 건전성 체크리스트 (5항목) ──
    # 1개 해당: 주의 관찰 (+1/항목)
    # 2개 이상 해당: 매도 시그널 (+3/항목, 즉 urgency 6+ → 전량 매도)
    # checklist_data가 명시적으로 전달된 경우에만 활성화
    _cl_hits = 0
    if checklist_data is not None:
        _cl = checklist_data
        _cl_ticker = _cl.get("ticker", "")
        _cl_reasons: list[str] = []

        # 체크 ①: 시스템 추천 제외 (최신 스크리닝에 없음)
        _screening_tickers = _cl.get("screening_tickers")
        if _screening_tickers is not None and _cl_ticker:
            if _cl_ticker not in _screening_tickers:
                _cl_reasons.append("⚠ 시스템 추천 제외 (스크리닝 미포함)")
                _cl_hits += 1

        # 체크 ②: 200일 이평선 이탈 (NaN/None → 패스, False → 페널티)
        _cl_above_ma200 = _cl.get("above_ma200")
        if _cl_above_ma200 is not None and not pd.isna(_cl_above_ma200):
            if not _cl_above_ma200:
                _cl_reasons.append("⚠ 200일 이평선 이탈")
                _cl_hits += 1

        # 체크 ③: 실적 악화 (EPS 성장률 음수)
        _cl_eps = _cl.get("eps_growth_yoy")
        if _cl_eps is not None and pd.notna(_cl_eps):
            try:
                _cl_eps_f = float(_cl_eps)
                if _cl_eps_f < 0:
                    _cl_reasons.append(f"⚠ 실적 악화 (EPS {_cl_eps_f:+.1f}%)")
                    _cl_hits += 1
            except (ValueError, TypeError):
                pass

        # 체크 ④: RSI 과매도 + 반등 없음 (RSI < 35 & 최근 3일 연속 하락)
        if len(ts) >= 20:
            _cl_rsi = rsi  # 이미 블록 ④ 위에서 compute_rsi(ts) 계산됨 (중복 호출 제거)
            if _cl_rsi < 35:
                _still_falling = True
                if len(ts) >= 4:
                    for _ri in range(1, min(4, len(ts))):
                        _cur_p = ts.iloc[-_ri]
                        _prev_p = ts.iloc[-_ri - 1]
                        if pd.notna(_cur_p) and pd.notna(_prev_p) and float(_cur_p) >= float(_prev_p):
                            _still_falling = False
                            break
                if _still_falling:
                    _cl_reasons.append(f"⚠ RSI 과매도 반등 없음 (RSI {_cl_rsi:.0f}, 연속 하락)")
                    _cl_hits += 1

        # 체크 ⑤: 손절선 근접 (손절 기준의 70% 이상 손실)
        _stop_threshold = cfg["stop_loss_pct"] * 0.7  # e.g., -6% × 0.7 = -4.2%
        if pnl_pct <= _stop_threshold:
            _cl_reasons.append(f"⚠ 손절선 근접 ({pnl_pct:+.1f}%, 기준 {cfg['stop_loss_pct']:.0f}%)")
            _cl_hits += 1

        # urgency 산정: 2개 이상 → 매도 시그널 (항목당 +3), 1개 → 주의 (항목당 +1)
        if _cl_hits >= 2:
            for _r in _cl_reasons:
                reasons.append(_r)
                urgency += 3
        elif _cl_hits == 1:
            for _r in _cl_reasons:
                reasons.append(_r)
                urgency += 1

        if _cl_hits > 0:
            logger.info(
                "건전성 체크리스트 %s: %d/5 항목 해당 → urgency=%d",
                _cl_ticker or "?", _cl_hits, urgency,
            )

    # ── 10) 과열 이격률 경고 (MA20 대비 급등) ──
    if len(ts) >= 20:
        _ma20_val = safe_ma_value(ts, 20)
        if _ma20_val is not None and abs(_ma20_val) > 1e-10:
            _gap_pct = (current / _ma20_val - 1) * 100
            # MA20 대비 +10% 이상 이격 = 과열 → 조정 경고
            if _gap_pct >= 10:
                reasons.append(f"MA20 대비 이격 과열 (+{_gap_pct:.1f}%)")
                urgency += 1
                # 이격률 +15% 이상이면 추가 경고
                if _gap_pct >= 15:
                    urgency += 1

    # ── 11) ADX 하락 추세 강도 확인 ──
    # ADX 높음(>25) + 가격 MA20 아래 = 강한 하락 추세 → 기술적 시그널 신뢰도 강화
    if len(ts) >= 42:  # ADX 계산에 필요한 최소 데이터 (period*3)
        _adx_val = compute_adx(ts)
        if _adx_val > 25:
            _ma20_adx = safe_ma_value(ts, 20, -1)
            # 강한 추세 + MA20 아래 = 하락 추세 확인
            if _ma20_adx is not None and current < _ma20_adx:
                reasons.append(f"강한 하락 추세 (ADX {_adx_val:.0f}, MA20 하방)")
                urgency += 1

    # ── 12) RSI 베어리시 다이버전스 ──
    if len(ts) >= 34:
        _rsi_now = rsi  # 이미 블록 ④에서 compute_rsi(ts) 계산됨 (중복 호출 제거)
        _rsi_20ago = compute_rsi(ts.iloc[:-20]) if len(ts) >= 40 else _rsi_now
        _price_now = float(ts.iloc[-1])
        _price_20ago = float(ts.iloc[-20]) if len(ts) >= 20 else _price_now
        _price_chg_pct = (_price_now / _price_20ago - 1) * 100 if abs(_price_20ago) > 1e-10 else 0
        _rsi_chg = _rsi_now - _rsi_20ago
        # 베어리시 다이버전스: 가격 상승(>3%) + RSI 하락(>10) → 추세 약화 경고
        if _price_chg_pct > 3 and _rsi_chg < -10:
            reasons.append(f"RSI 베어리시 다이버전스 (가격 +{_price_chg_pct:.1f}%, RSI {_rsi_chg:+.0f})")
            urgency += 1

    # ── 13) 실적 발표 근접 리스크 ──
    _cl_earnings_days = None
    if checklist_data is not None:
        _cl_earnings_days = checklist_data.get("earnings_proximity")
    if _cl_earnings_days is not None and pd.notna(_cl_earnings_days):
        _abs_ep = abs(float(_cl_earnings_days))
        if _abs_ep <= 3:
            _ep_label = "오늘" if _abs_ep < 1 else f"{int(_abs_ep)}일 {'후' if _cl_earnings_days >= 0 else '전'}"
            # 실적 발표 직전/직후 + 수익 중 → 수익 확정 권장
            if pnl_pct >= 3:
                reasons.append(f"실적 발표 {_ep_label} 예정, 수익 확정 권장")
                urgency += 2
            # 손실 중 + 실적 직전 → 추가 하락 리스크 경고
            elif pnl_pct < -3:
                reasons.append(f"실적 발표 {_ep_label} 예정, 손실 확대 리스크")
                urgency += 1

    # ── 반등 가능성 평가 ──
    # 골든크로스 + MA200 위 = 장기 상승 구조 건재 → 단기 하락은 반등 가능
    _has_golden_cross = False
    _above_ma200 = False
    _rebound_date = ""
    _rebound_likely = False

    # 캐싱된 MA50/MA200 재사용 (데스크로스 블록에서 1회 계산됨)
    if _cached_ma200_now is not None and _cached_ma50_now is not None:
        _has_golden_cross = (_cached_ma50_now > _cached_ma200_now)
        _above_ma200 = (current > _cached_ma200_now)
    elif _cached_ma50_now is not None:
        # MA200 데이터 부족 → 반등 판정에 MA50 대리 사용하지 않음 (보수적)
        # MA50 위라도 장기 추세 불명이므로 반등 확신도 낮음
        pass

    # RSI 30 미만 = 과매도 → 반등 임박
    _rsi_val = rsi  # 기본값 50 (데이터 부족 시), 블록 앞에서 초기화됨
    _oversold = _rsi_val < 35

    # 반등 조건: (골든크로스 또는 MA200 위) + 손절 기준 미도달
    if (_has_golden_cross or _above_ma200) and pnl_pct > cfg["stop_loss_pct"]:
        _rebound_likely = True

        # 예상 반등일 추정 (고점 대비 하락폭 기반)
        _dd_pct = abs((current / high_since_buy - 1) * 100) if high_since_buy > 0 else 0
        if _oversold:
            _est_days = 7   # 과매도 → 1주 내 기술적 반등
        elif _dd_pct < 5:
            _est_days = 10  # 소폭 하락 → 2주 내
        elif _dd_pct < 10:
            _est_days = 20  # 중간 하락 → 3주 내
        elif _dd_pct < 20:
            _est_days = 30  # 큰 하락 → 4주 내 (역사적 평균)
        else:
            _est_days = 45  # 급락 → 6주 내

        from datetime import datetime as _dt
        from datetime import timedelta as _td
        _rebound_date = (_dt.now() + _td(days=_est_days)).strftime("%m/%d")

    # urgency 상한 클램프: 개별 시그널 누적 과다 방지 (action 판정에는 5가 최고 임계값)
    urgency = min(urgency, 20)

    # ── 판정 ── (반등 가능성 반영)
    # 익절 시그널(수익 실현)은 반등 대기로 전환하지 않음 — 수익 확정이 목표
    # 건전성 체크리스트 발동 시에도 반등 대기 전환 금지 — 체크리스트 의도 보존
    # 하드 손실 시그널(트레일링 스톱, 연속 하락)이 있으면 반등 대기 전환 금지 — 손실 확대 방지
    _is_profit_sell = pnl_pct >= cfg["partial_profit_pct"]
    _checklist_active = (checklist_data is not None) and (_cl_hits > 0)
    _has_hard_loss_signal = pnl_pct < 0 and any(
        kw in r for r in reasons for kw in ("트레일링 스톱", "연속", "하락 추세", "데스크로스")
    )

    if urgency >= 5:
        if (_rebound_likely and not _is_profit_sell and not _checklist_active
                and not _has_hard_loss_signal and pnl_pct > cfg["stop_loss_pct"]):
            # 매도 시그널 강하지만 반등 구조 건재 + 손절 미도달 + 하드 손실 없음
            action = "보유 (반등 대기)"
            # 긴급도 완화: urgency < 3 (주의 관찰 레벨) — "매도 권장"(3+)과 모순 방지
            urgency = min(max(urgency - 3, 1), 2)
            reasons.append(f"반등 예상 ~{_rebound_date}")
        else:
            action = "전량 매도"
    elif urgency >= 3:
        if _rebound_likely and not _is_profit_sell and not _checklist_active and not _has_hard_loss_signal:
            action = "보유 (반등 대기)"
            urgency = max(urgency - 2, 1)
            reasons.append(f"반등 예상 ~{_rebound_date}")
        else:
            action = "일부 매도"
    elif urgency >= 1:
        action = "주의 관찰"
        if _rebound_likely and _rebound_date and not _is_profit_sell:
            reasons.append(f"반등 예상 ~{_rebound_date}")
    else:
        action = "보유"

    # 권장 매도 비율 결정
    if action == "전량 매도":
        _sell_pct = 100
    elif action == "일부 매도":
        # urgency에 따라 30~70%
        _sell_pct = min(70, max(30, urgency * 15))
    elif action == "보유 (반등 대기)":
        _sell_pct = 0
    else:
        _sell_pct = 0

    return SellSignal(
        action=action,
        urgency=urgency,
        reasons=reasons if reasons else ["매도 시그널 없음"],
        stop_loss_price=stop_loss_price,
        trailing_stop_price=trailing_stop_price,
        pnl_pct=round(pnl_pct, 2),
        # 수익 구간(_is_profit_sell)에서는 반등 날짜 미노출 (dashboard 혼란 방지)
        rebound_date=_rebound_date if not _is_profit_sell else "",
        sell_pct=_sell_pct,
    )


def analyze_followup_sell(
    ts: pd.Series,
    cost_price: float,
    prev_signal_date: str,
    prev_pnl_pct: float,
    prev_reasons: list[str],
    config: dict | None = None,
) -> dict:
    """미실행 매도 종목의 후속 분석 — 즉시 매도 vs 반등 대기 판단.

    이전 실행에서 매도 시그널이 발생했으나 사용자가 매도하지 못한 종목을
    재분석하여 현재 시점의 조언을 제공한다.

    Returns:
        dict: {
            "advice": "즉시 매도" | "반등 후 매도",
            "advice_detail": str,  # 상세 설명
            "current_pnl_pct": float,
            "pnl_change": float,  # 이전 대비 손익 변화 (pp)
            "rebound_target_date": str,  # 반등 후 매도인 경우 예상 매도 시점
        }
    """
    from datetime import datetime as _dt
    from datetime import timedelta as _td

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    for k, v in DEFAULT_CONFIG.items():
        if cfg.get(k) is None:
            cfg[k] = v

    if len(ts) < 5 or pd.isna(cost_price) or cost_price <= 0:
        return {
            "advice": "즉시 매도",
            "advice_detail": "데이터 부족 — 리스크 관리 차원 즉시 매도 권장",
            "current_pnl_pct": 0.0,
            "pnl_change": 0.0,
            "rebound_target_date": "",
        }

    current = float(ts.iloc[-1])
    if pd.isna(current) or not (float("-inf") < current < float("inf")):
        return {
            "advice": "즉시 매도",
            "advice_detail": "현재가 데이터 이상 — 리스크 관리 차원 즉시 매도 권장",
            "current_pnl_pct": 0.0,
            "pnl_change": 0.0,
            "rebound_target_date": "",
        }
    pnl_pct = round((current / cost_price - 1) * 100, 2)
    pnl_change = round(pnl_pct - prev_pnl_pct, 2)

    # ── 즉시 매도 조건 ──
    # 1) 손절 기준 이하 → 무조건 즉시 매도
    if pnl_pct <= cfg["stop_loss_pct"]:
        return {
            "advice": "즉시 매도",
            "advice_detail": f"손절 기준 도달 ({pnl_pct:+.1f}%) — 추가 하락 방지 위해 즉시 매도",
            "current_pnl_pct": pnl_pct,
            "pnl_change": pnl_change,
            "rebound_target_date": "",
        }

    # 2) 이전보다 손익 악화 + 연속 하락 → 즉시 매도
    consecutive_down = _count_consecutive_down(ts, max_lookback=6)

    if pnl_change < -2.0 and consecutive_down >= 2:
        return {
            "advice": "즉시 매도",
            "advice_detail": (
                f"이전 시그널 대비 {pnl_change:+.1f}pp 추가 하락, "
                f"연속 {consecutive_down}일 하락 — 하락 추세 지속 중"
            ),
            "current_pnl_pct": pnl_pct,
            "pnl_change": pnl_change,
            "rebound_target_date": "",
        }

    # MA50/MA200 사전 계산 (데스크로스 + 반등 분석에서 재사용)
    _ma50_v: float | None = None
    _ma200_v: float | None = None
    if len(ts) >= 200:
        _ma50_s = ts.rolling(50).mean()
        _ma200_s = ts.rolling(200).mean()
        _ma50_v = float(_ma50_s.iloc[-1]) if pd.notna(_ma50_s.iloc[-1]) else None
        _ma200_v = float(_ma200_s.iloc[-1]) if pd.notna(_ma200_s.iloc[-1]) else None
    elif len(ts) >= 50:
        _ma50_raw = ts.rolling(50).mean().iloc[-1]
        _ma50_v = float(_ma50_raw) if pd.notna(_ma50_raw) else None

    # 3) MA50 < MA200 (데스크로스 상태) + 손실 중 → 즉시 매도
    if _ma50_v is not None and _ma200_v is not None and pnl_pct < 0:
        if _ma50_v < _ma200_v:
            return {
                "advice": "즉시 매도",
                "advice_detail": (
                    f"데스크로스 (MA50<MA200) + 손실 {pnl_pct:+.1f}% — "
                    f"장기 하락 추세 확인, 즉시 매도 권장"
                ),
                "current_pnl_pct": pnl_pct,
                "pnl_change": pnl_change,
                "rebound_target_date": "",
            }

    # ── 반등 가능성 분석 ──
    _rsi = compute_rsi(ts) if len(ts) >= 20 else 50
    _oversold = _rsi < 35

    # 골든크로스/MA200 위 여부 (위에서 사전 계산된 _ma50_v, _ma200_v 재사용)
    _above_ma200 = False
    _has_golden_cross = False
    if _ma50_v is not None and _ma200_v is not None:
        _has_golden_cross = (_ma50_v > _ma200_v)
        _above_ma200 = (current > _ma200_v)
    elif _ma50_v is not None:
        _above_ma200 = (current > _ma50_v)

    # 반등 판정
    rebound_signals = []
    if _oversold:
        rebound_signals.append(f"RSI 과매도({_rsi:.0f})")
    if _has_golden_cross:
        rebound_signals.append("골든크로스 유지")
    if _above_ma200:
        rebound_signals.append("200일선 위")
    if pnl_change > 0:
        rebound_signals.append(f"전일 대비 +{pnl_change:.1f}pp 회복")
    if consecutive_down == 0 and len(ts) >= 2:
        if pd.notna(ts.iloc[-1]) and pd.notna(ts.iloc[-2]) and float(ts.iloc[-1]) >= float(ts.iloc[-2]):
            rebound_signals.append("당일 반등")

    # 반등 근거가 2개 이상이면 반등 후 매도 권장
    if len(rebound_signals) >= 2:
        # 예상 반등일 산출
        high_recent = float(ts.iloc[-min(90, len(ts)):].max())
        dd_pct = abs((current / high_recent - 1) * 100) if high_recent > 0 else 0
        if _oversold:
            est_days = 5
        elif dd_pct < 5:
            est_days = 7
        elif dd_pct < 10:
            est_days = 14
        elif dd_pct < 20:
            est_days = 21
        else:
            est_days = 30
        target_date = (_dt.now() + _td(days=est_days)).strftime("%m/%d")
        return {
            "advice": "반등 후 매도",
            "advice_detail": (
                f"반등 근거: {', '.join(rebound_signals)} — "
                f"~{target_date}경 매도 권장 (급락 시 즉시 손절)"
            ),
            "current_pnl_pct": pnl_pct,
            "pnl_change": pnl_change,
            "rebound_target_date": target_date,
        }

    # 반등 근거 1개 → 조건부 (손실 크면 즉시 매도, 작으면 단기 관망)
    if len(rebound_signals) == 1 and pnl_pct > -5:
        est_days = 7
        target_date = (_dt.now() + _td(days=est_days)).strftime("%m/%d")
        return {
            "advice": "반등 후 매도",
            "advice_detail": (
                f"소폭 반등 가능 ({rebound_signals[0]}) — "
                f"~{target_date}까지 관망, 추가 하락 시 즉시 손절"
            ),
            "current_pnl_pct": pnl_pct,
            "pnl_change": pnl_change,
            "rebound_target_date": target_date,
        }

    # 기본: 즉시 매도
    return {
        "advice": "즉시 매도",
        "advice_detail": f"반등 근거 부족 ({pnl_pct:+.1f}%) — 추가 손실 방지 위해 즉시 매도 권장",
        "current_pnl_pct": pnl_pct,
        "pnl_change": pnl_change,
        "rebound_target_date": "",
    }


def sell_urgency_label(urgency: int) -> str:
    """매도 긴급도를 한글 라벨로 변환.

    compute_sell_signals의 action 판정과 일관:
      urgency >= 5 → 전량 매도 → 즉시 매도
      urgency >= 3 → 일부 매도 → 매도 권장
      urgency >= 1 → 주의 관찰
    """
    if urgency >= 5:
        return "즉시 매도"
    elif urgency >= 3:
        return "매도 권장"
    elif urgency >= 1:
        return "주의 관찰"
    return "안전"
