"""매수 타이밍 분석 — RSI·MACD·볼린저밴드·MA20·추세 기반 통합 모듈.

telegram, dashboard, history 모두 이 모듈을 단일 진입점으로 사용한다.
"""

from __future__ import annotations

import pandas as pd


# ── RSI 계산 ──────────────────────────────────────────────────────────

def compute_rsi(ts: pd.Series, period: int = 14) -> float:
    """가격 시계열에서 RSI(period) 계산. Wilder's EWM 사용. NaN 안전."""
    delta = ts.diff()
    gain = delta.where(delta > 0, 0.0).ewm(span=period, min_periods=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(span=period, min_periods=period).mean()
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


def compute_macd_crossover(
    ts: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9,
) -> tuple[float, float]:
    """MACD 히스토그램의 현재/이전 값을 반환한다 (크로스오버 감지용).

    compute_macd(ts) + compute_macd(ts.iloc[:-1]) 대신 1회 계산으로 동일 결과.
    """
    if len(ts) < slow + signal + 1:
        return 0.0, 0.0
    ema_fast = ts.ewm(span=fast, adjust=False).mean()
    ema_slow = ts.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return float(histogram.iloc[-1]), float(histogram.iloc[-2])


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
    elif score == -1:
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
        hist_now, hist_prev = compute_macd_crossover(ts)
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
    elif timing_score == -1:
        return int(round(ma20 * 0.98 * fx))
    return int(round(ma20 * 0.95 * fx))


# ── 투자 스타일 분류 (단타 vs 장기보유) ────────────────────────────────

def classify_buy_style(
    ts: pd.Series,
    factor_scores: dict | None = None,
) -> tuple[str, str]:
    """매수 추천 시 투자 스타일을 분류한다.

    기술적 패턴(모멘텀·변동성·반등 속도)과 펀더멘탈 점수(quality·value·growth)를
    종합하여 단타/스윙/장기보유를 구분한다.

    Args:
        ts: 최근 3개월 이상의 가격 시계열
        factor_scores: {'score_quality', 'score_value', 'score_momentum',
                        'score_growth', 'score_risk'} 각 0~100

    Returns:
        (스타일 라벨, 근거 설명)
        스타일: "단타" | "스윙(1~4주)" | "장기보유"
    """
    if len(ts) < 20:
        return "판단 불가", "데이터 부족"

    fs = factor_scores or {}

    # ── 기술적 지표 계산 ──
    current = float(ts.iloc[-1])
    rsi = compute_rsi(ts)

    daily_ret = ts.pct_change().dropna()
    vol_annual = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0.0

    # 5일 모멘텀 (단기 반등/급등)
    base_5d = float(ts.iloc[-5]) if len(ts) >= 5 else current
    mom_5d = (current / base_5d - 1) * 100 if abs(base_5d) > 1e-10 else 0.0

    # 20일 모멘텀 (중기)
    base_20d = float(ts.iloc[-20]) if len(ts) >= 20 else current
    mom_20d = (current / base_20d - 1) * 100 if abs(base_20d) > 1e-10 else 0.0

    # 볼린저 밴드 폭 (변동성 프록시)
    bb_upper, bb_mid, bb_lower = compute_bollinger(ts)
    bb_width = (bb_upper - bb_lower) / bb_mid * 100 if bb_mid > 0 else 0.0

    # ── 펀더멘탈 점수 ──
    q = fs.get("score_quality", 50)
    v = fs.get("score_value", 50)
    g = fs.get("score_growth", 50)
    m = fs.get("score_momentum", 50)
    r = fs.get("score_risk", 50)

    # 펀더멘탈 강도: quality + value + growth 평균
    fundamental_strength = (q + v + g) / 3

    # ── 분류 로직 ──
    short_term_score = 0  # 단타 성향 점수
    long_term_score = 0   # 장기 성향 점수
    reasons = []

    # 1) 변동성 높음 → 단타 유리
    if vol_annual > 0.40:
        short_term_score += 2
        reasons.append(f"고변동성({vol_annual:.0%})")
    elif vol_annual > 0.30:
        short_term_score += 1
    elif vol_annual < 0.20:
        long_term_score += 1
        reasons.append(f"저변동성({vol_annual:.0%})")

    # 2) RSI 극단 → 단타 반등/과열
    if rsi <= 30:
        short_term_score += 2
        reasons.append(f"RSI 과매도({rsi:.0f})")
    elif rsi <= 40:
        short_term_score += 1

    # 3) 볼린저 밴드 폭 큼 → 단타 기회
    if bb_width > 12:
        short_term_score += 1

    # 4) 5일 급등/급락 → 단타 모멘텀
    if abs(mom_5d) > 5:
        short_term_score += 1
        reasons.append(f"5일 {mom_5d:+.1f}%")

    # 5) 펀더멘탈 강함 → 장기보유
    if fundamental_strength >= 65:
        long_term_score += 3
        reasons.append("펀더멘탈 우수")
    elif fundamental_strength >= 55:
        long_term_score += 2
    elif fundamental_strength < 40:
        short_term_score += 1

    # 6) 퀄리티 높음 → 장기보유
    if q >= 70:
        long_term_score += 2
        reasons.append(f"품질점수 상위({q:.0f})")
    elif q >= 60:
        long_term_score += 1

    # 7) 밸류 좋음 → 장기보유 (저평가 + 꾸준한 성장)
    if v >= 65 and g >= 55:
        long_term_score += 2
        reasons.append("저평가+성장")

    # 8) 모멘텀 강하지만 펀더멘탈(quality+value+growth) 약함 → 단타
    if m >= 60 and fundamental_strength < 50:
        short_term_score += 2
        reasons.append("모멘텀만 강함")

    # 9) 리스크 점수 높음(=저위험) → 장기보유
    if r >= 70:
        long_term_score += 1

    # ── 최종 판정 ──
    diff = long_term_score - short_term_score

    if diff >= 3:
        style = "장기보유"
    elif diff <= -2:
        style = "단타"
    else:
        style = "스윙(1~4주)"

    # 근거 문자열 (최대 3개)
    if not reasons:
        reasons.append("종합 판단")
    reason_str = ", ".join(reasons[:3])

    return style, reason_str
