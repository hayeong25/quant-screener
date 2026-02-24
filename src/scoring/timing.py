"""매수 타이밍 분석 — RSI·MACD·볼린저밴드·MA20·추세 기반 통합 모듈.

telegram, dashboard, history 모두 이 모듈을 단일 진입점으로 사용한다.
"""

from __future__ import annotations

import pandas as pd


# ── RSI 계산 ──────────────────────────────────────────────────────────

def compute_rsi(ts: pd.Series, period: int = 14) -> float:
    """가격 시계열에서 RSI(period) 계산. NaN 안전."""
    delta = ts.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    _gv = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
    _lv = float(loss.iloc[-1]) if pd.notna(loss.iloc[-1]) else 0.0
    rs = _gv / _lv if _lv != 0 else 100
    return 100 - (100 / (1 + rs))


# ── MACD 계산 ─────────────────────────────────────────────────────────

def compute_macd(
    ts: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9,
) -> tuple[float, float, float]:
    """MACD Line, Signal Line, Histogram을 계산한다."""
    if len(ts) < slow + signal:
        return 0.0, 0.0, 0.0
    ema_fast = ts.ewm(span=fast, adjust=False).mean()
    ema_slow = ts.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return float(macd_line.iloc[-1]), float(signal_line.iloc[-1]), float(histogram.iloc[-1])


# ── 볼린저 밴드 계산 ──────────────────────────────────────────────────

def compute_bollinger(
    ts: pd.Series, window: int = 20, num_std: float = 2.0,
) -> tuple[float, float, float]:
    """볼린저 밴드 (upper, middle, lower)를 계산한다."""
    if len(ts) < window:
        return 0.0, 0.0, 0.0
    middle = ts.rolling(window).mean().iloc[-1]
    std = ts.rolling(window).std().iloc[-1]
    if pd.isna(middle) or pd.isna(std):
        return 0.0, 0.0, 0.0
    upper = float(middle + num_std * std)
    lower = float(middle - num_std * std)
    return upper, float(middle), lower


# ── 타이밍 점수 → 라벨 매핑 ──────────────────────────────────────────

def timing_score_to_label(score: int) -> str:
    """타이밍 점수를 한글 라벨로 변환."""
    if score >= 2:
        return "지금 매수"
    elif score >= 1:
        return "매수 괜찮음"
    elif score == 0:
        return "중립"
    elif score >= -1:
        return "조금 대기"
    return "대기 권장"


# ── 통합 타이밍 스코어 ───────────────────────────────────────────────

def compute_timing_score(
    ts: pd.Series,
) -> tuple[str, int, float, float]:
    """가격 시계열에서 매수 타이밍을 분석한다.

    RSI(14), MA20 대비, 5일 추세, 1주 평균 대비를 종합하여 점수 산출.

    Returns:
        (라벨, 점수, RSI값, MA20 대비 %)
    """
    if len(ts) < 20:
        return "판단 불가", 0, 0.0, 0.0

    current = float(ts.iloc[-1])

    # RSI
    rsi = compute_rsi(ts)

    # 20일 이동평균
    _ma20_raw = ts.rolling(20).mean().iloc[-1]
    ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current
    pct_from_ma20 = (current / ma20 - 1) * 100 if abs(ma20) > 1e-10 else 0.0

    # 최근 5일 추세
    _base_recent = float(ts.iloc[-min(5, len(ts))])
    recent_trend = (current / _base_recent - 1) * 100 if abs(_base_recent) > 1e-10 else 0.0

    # 1주 평균 대비
    avg_1w = float(ts.iloc[-5:].mean()) if len(ts) >= 5 else current
    pct_from_1w = (current / avg_1w - 1) * 100 if abs(avg_1w) > 1e-10 else 0.0

    # 점수 산출
    score = 0

    if rsi <= 30:
        score += 2
    elif rsi <= 45:
        score += 1
    elif rsi >= 70:
        score -= 2
    elif rsi >= 60:
        score -= 1

    if pct_from_ma20 < -3:
        score += 1
    elif pct_from_ma20 > 5:
        score -= 1

    if -5 < recent_trend < -1:
        score += 1
    elif recent_trend < -5:
        score -= 1

    if pct_from_1w < -2:
        score += 1

    # MACD 시그널 (골든크로스/데드크로스)
    if len(ts) >= 35:
        _, _, hist_now = compute_macd(ts)
        _, _, hist_prev = compute_macd(ts.iloc[:-1])
        if hist_now > 0 and hist_prev <= 0:
            score += 1  # MACD 골든크로스
        elif hist_now < 0 and hist_prev >= 0:
            score -= 1  # MACD 데드크로스

    # 볼린저 밴드 (하단/상단 터치)
    if len(ts) >= 20:
        bb_upper, _, bb_lower = compute_bollinger(ts)
        if bb_lower > 0 and current <= bb_lower:
            score += 1  # 하단 터치 = 과매도
        elif bb_upper > 0 and current >= bb_upper:
            score -= 1  # 상단 터치 = 과매수

    label = timing_score_to_label(score)
    return label, score, rsi, pct_from_ma20


# ── 매수 목표가 ──────────────────────────────────────────────────────

def compute_target_price(
    ts: pd.Series,
    timing_score: int,
    fx: float = 1.0,
) -> int | None:
    """타이밍 점수와 MA20 기반으로 매수 목표가(원)를 계산한다.

    - 지금 매수 / 매수 괜찮음: 목표가 없음 (이미 적기)
    - 중립:       MA20 부근
    - 조금 대기:   MA20 × 0.98
    - 대기 권장:   MA20 × 0.95
    """
    if len(ts) < 20:
        return None

    _ma20_raw = ts.rolling(20).mean().iloc[-1]
    ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else float(ts.iloc[-1])

    if timing_score >= 1:
        return None
    elif timing_score == 0:
        return int(round(ma20 * fx))
    elif timing_score >= -1:
        return int(round(ma20 * 0.98 * fx))
    return int(round(ma20 * 0.95 * fx))
