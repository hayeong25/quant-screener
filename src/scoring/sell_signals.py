"""매도 시그널 모듈 — 체계적 매도 타이밍을 제공한다.

수익 실현, 손절, 트레일링 스톱, 기술적 매도 시그널을 종합하여
보유 종목에 대한 매도 판단을 내린다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .timing import compute_rsi, compute_macd, compute_bollinger

logger = logging.getLogger(__name__)


@dataclass
class SellSignal:
    """매도 시그널 결과."""

    action: str           # "보유", "일부 매도", "전량 매도"
    urgency: int          # -3(강력 보유) ~ +3(즉시 매도)
    reasons: list[str]    # 매도 사유 리스트
    stop_loss_price: float | None = None
    trailing_stop_price: float | None = None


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
    pnl_pct = (current / cost_price - 1) * 100

    # ── 1) 수익 실현 (Profit Target) ──
    if pnl_pct >= cfg["profit_target_pct"]:
        reasons.append(f"목표 수익률 달성 ({pnl_pct:+.1f}%)")
        urgency += 2
    elif pnl_pct >= cfg["partial_profit_pct"]:
        reasons.append(f"부분 익절 구간 ({pnl_pct:+.1f}%)")
        urgency += 1

    # ── 2) 손절 (Stop-Loss) ──
    stop_loss_price = cost_price * (1 + cfg["stop_loss_pct"] / 100)
    if pnl_pct <= cfg["stop_loss_pct"]:
        reasons.append(f"손절 기준 도달 ({pnl_pct:+.1f}%)")
        urgency += 3

    # ── 3) 트레일링 스톱 (고점 대비 하락, breakeven 포함) ──
    trailing_stop_price = None
    high_since_buy = float(ts.max())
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
        if len(ts) >= 35:
            _, _, hist_now = compute_macd(ts)
            _, _, hist_prev = compute_macd(ts.iloc[:-1])
            if hist_now < 0 and hist_prev >= 0:
                reasons.append("MACD 데드크로스")
                urgency += 1

        # 볼린저 상단 돌파 후 되돌림
        bb_upper, bb_mid, _ = compute_bollinger(ts)
        if bb_upper > 0:
            prev_price = float(ts.iloc[-2]) if len(ts) >= 2 else current
            if prev_price >= bb_upper and current < bb_upper:
                reasons.append("볼린저 상단 이탈")
                urgency += 1

        # MA20 하향 이탈 (기존 상승 추세에서)
        ma20 = float(ts.rolling(20).mean().iloc[-1])
        if pd.notna(ma20) and len(ts) >= 25:
            prev_ma20 = float(ts.rolling(20).mean().iloc[-5])
            if pd.notna(prev_ma20):
                was_above = float(ts.iloc[-5]) > prev_ma20
                now_below = current < ma20
                if was_above and now_below:
                    reasons.append("MA20 하향 이탈")
                    urgency += 1

    # ── 5) 보유 기간 경고 ──
    if hold_days >= cfg["max_hold_days"] and pnl_pct < 5:
        reasons.append(f"장기 보유 ({hold_days}일), 수익 미미")
        urgency += 1

    # ── 판정 ──
    if urgency >= 4:
        action = "전량 매도"
    elif urgency >= 2:
        action = "일부 매도"
    else:
        action = "보유"

    return SellSignal(
        action=action,
        urgency=urgency,
        reasons=reasons if reasons else ["매도 시그널 없음"],
        stop_loss_price=stop_loss_price,
        trailing_stop_price=trailing_stop_price,
    )


def sell_urgency_label(urgency: int) -> str:
    """매도 긴급도를 한글 라벨로 변환."""
    if urgency >= 4:
        return "즉시 매도"
    elif urgency >= 3:
        return "매도 권장"
    elif urgency >= 2:
        return "매도 검토"
    elif urgency >= 1:
        return "주의 관찰"
    return "안전"
