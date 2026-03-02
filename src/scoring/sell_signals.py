"""매도 시그널 모듈 — 체계적 매도 타이밍을 제공한다.

수익 실현, 손절, 트레일링 스톱, 기술적 매도 시그널을 종합하여
보유 종목에 대한 매도 판단을 내린다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .timing import compute_rsi, compute_macd_crossover, compute_bollinger

logger = logging.getLogger(__name__)


@dataclass
class SellSignal:
    """매도 시그널 결과."""

    action: str           # "보유", "일부 매도", "전량 매도"
    urgency: int          # 0(안전) ~ 7+(즉시 매도)
    reasons: list[str]    # 매도 사유 리스트
    stop_loss_price: float | None = None
    trailing_stop_price: float | None = None
    pnl_pct: float = 0.0  # 현재 손익률 (%)

    @property
    def summary(self) -> str:
        """한 줄 요약 문자열."""
        label = sell_urgency_label(self.urgency)
        reason_str = ", ".join(self.reasons[:3])
        return f"[{label}] {self.action} | {reason_str}"


# ── 기본 설정 ──────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "profit_target_pct": 20.0,       # 목표 수익률 (%)
    "partial_profit_pct": 10.0,      # 부분 익절 기준 (%)
    "stop_loss_pct": -5.0,           # 손절 기준 (%) — 사용자 기준: 손실 최소화
    "trailing_stop_pct": 5.0,        # 트레일링 스톱 (고점 대비 %) — 손절과 비례 조정
    "rsi_overbought": 75,            # RSI 과매수
    "max_hold_days": 90,             # 최대 보유 기간 (일)
}


def compute_sell_signals(
    ts: pd.Series,
    cost_price: float,
    hold_days: int = 0,
    config: dict | None = None,
) -> SellSignal:
    """보유 종목에 대한 매도 시그널을 분석한다.

    Args:
        ts: 최근 3개월 이상의 가격 시계열
        cost_price: 매수 평균 단가
        hold_days: 보유 일수
        config: 매도 기준 설정 (None이면 기본값)

    Returns:
        SellSignal
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    reasons: list[str] = []
    urgency = 0

    if len(ts) < 5 or pd.isna(cost_price) or cost_price <= 0:
        return SellSignal(action="보유", urgency=0, reasons=["데이터 부족"])

    current = float(ts.iloc[-1])
    if pd.isna(current):
        return SellSignal(action="보유", urgency=0, reasons=["데이터 부족"])
    pnl_pct = (current / cost_price - 1) * 100

    # ── 1) 수익 실현 (Profit Target) ──
    if pnl_pct >= cfg["profit_target_pct"]:
        reasons.append(f"목표 수익률 달성 ({pnl_pct:+.1f}%)")
        urgency += 2
    elif pnl_pct >= cfg["partial_profit_pct"]:
        reasons.append(f"부분 익절 구간 ({pnl_pct:+.1f}%)")
        urgency += 1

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
    if high_since_buy > cost_price:
        trailing_stop_price = high_since_buy * (1 - cfg["trailing_stop_pct"] / 100)
        drawdown_from_high = (current / high_since_buy - 1) * 100
        if drawdown_from_high <= -cfg["trailing_stop_pct"]:
            reasons.append(
                f"트레일링 스톱 ({drawdown_from_high:+.1f}% from high)"
            )
            urgency += 2

    # ── 4) 기술적 매도 시그널 ──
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
        bb_upper, bb_mid, _ = compute_bollinger(ts)
        if bb_upper > 0:
            prev_price = float(ts.iloc[-2]) if len(ts) >= 2 and pd.notna(ts.iloc[-2]) else current
            if prev_price >= bb_upper and current < bb_upper:
                reasons.append("볼린저 상단 이탈")
                urgency += 1

        # MA20 하향 이탈 (기존 상승 추세에서)
        _ma20_series = ts.rolling(20).mean()
        ma20 = float(_ma20_series.iloc[-1])
        if pd.notna(ma20) and len(ts) >= 25:
            prev_ma20 = float(_ma20_series.iloc[-5])
            if pd.notna(prev_ma20):
                was_above = (pd.notna(ts.iloc[-5]) and float(ts.iloc[-5]) > prev_ma20)
                now_below = current < ma20
                if was_above and now_below:
                    reasons.append("MA20 하향 이탈")
                    urgency += 1

    # ── 5) 거래량 급증 (매도 압력) ──
    if len(ts) >= 20:
        try:
            # ts가 price series인 경우 volume은 별도로 전달되지 않으므로
            # 가격 변동폭으로 매도 압력 대용 (가격 하락 + 변동성 확대)
            daily_ret = ts.pct_change(fill_method=None).dropna()
            if len(daily_ret) >= 5:
                recent_vol = float(daily_ret.iloc[-5:].std())
                avg_vol = float(daily_ret.std())
                last_ret = float(daily_ret.iloc[-1])
                # 최근 5일 변동성이 평균의 2배 이상 + 하락 중
                if avg_vol > 0 and recent_vol / avg_vol > 2.0 and last_ret < -0.01:
                    reasons.append(f"변동성 급등 (최근 {recent_vol/avg_vol:.1f}배)")
                    urgency += 1
        except Exception as e:
            logger.debug("변동성 분석 실패: %s", e)

    # ── 6) 연속 하락일 ──
    if len(ts) >= 5:
        consecutive_down = 0
        for i in range(1, min(8, len(ts))):
            cur, prev = ts.iloc[-i], ts.iloc[-i - 1]
            if pd.notna(cur) and pd.notna(prev) and float(cur) < float(prev):
                consecutive_down += 1
            else:
                break
        if consecutive_down >= 5:
            reasons.append(f"연속 {consecutive_down}일 하락")
            urgency += 2
        elif consecutive_down >= 3:
            reasons.append(f"연속 {consecutive_down}일 하락")
            urgency += 1

    # ── 7) 데스크로스 (MA50 < MA200) ──
    if len(ts) >= 200:
        ma50 = ts.rolling(50).mean()
        ma200 = ts.rolling(200).mean()
        if pd.notna(ma50.iloc[-1]) and pd.notna(ma200.iloc[-1]):
            ma50_now = float(ma50.iloc[-1])
            ma200_now = float(ma200.iloc[-1])
            # 5일 전 비교로 최근 크로스 감지
            if pd.notna(ma50.iloc[-5]) and pd.notna(ma200.iloc[-5]):
                ma50_prev = float(ma50.iloc[-5])
                ma200_prev = float(ma200.iloc[-5])
                if ma50_prev >= ma200_prev and ma50_now < ma200_now:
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

    # ── 판정 ── (시그널 추가로 범위 확대)
    if urgency >= 5:
        action = "전량 매도"
    elif urgency >= 3:
        action = "일부 매도"
    elif urgency >= 1:
        action = "주의 관찰"
    else:
        action = "보유"

    return SellSignal(
        action=action,
        urgency=urgency,
        reasons=reasons if reasons else ["매도 시그널 없음"],
        stop_loss_price=stop_loss_price,
        trailing_stop_price=trailing_stop_price,
        pnl_pct=round(pnl_pct, 2),
    )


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
