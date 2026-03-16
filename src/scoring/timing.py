"""매수 타이밍 분석 — RSI·MACD·볼린저밴드·MA20·추세 기반 통합 모듈.

telegram, dashboard, history 모두 이 모듈을 단일 진입점으로 사용한다.
"""

from __future__ import annotations

import pandas as pd

from .moving_averages import safe_ma_value, compute_ma_percentage


# ── RSI 계산 ──────────────────────────────────────────────────────────

def compute_rsi(ts: pd.Series, period: int = 14) -> float:
    """가격 시계열에서 RSI(period) 계산. Wilder's EWM 사용. NaN 안전."""
    delta = ts.diff()
    gain = delta.where(delta > 0, 0.0).ewm(com=period - 1, min_periods=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(com=period - 1, min_periods=period).mean()
    _g_last = gain.iloc[-1]
    _l_last = loss.iloc[-1]
    # MultiIndex DataFrame에서 Series가 될 수 있으므로 스칼라 변환
    if hasattr(_g_last, 'iloc'):
        _g_last = _g_last.iloc[0]
    if hasattr(_l_last, 'iloc'):
        _l_last = _l_last.iloc[0]
    _gv = float(_g_last) if pd.notna(_g_last) else 0.0
    _lv = float(_l_last) if pd.notna(_l_last) else 0.0
    if abs(_gv) < 1e-10 and abs(_lv) < 1e-10:
        return 50.0  # 완전 횡보 — 중립
    if abs(_lv) < 1e-10:
        return 100.0  # 손실 없음 → RSI 정의상 100
    rs = _gv / _lv
    return 100 - (100 / (1 + rs))


# ── MACD 계산 ─────────────────────────────────────────────────────────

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
    h_now = histogram.iloc[-1]
    h_prev = histogram.iloc[-2]
    return (float(h_now) if pd.notna(h_now) else 0.0,
            float(h_prev) if pd.notna(h_prev) else 0.0)


# ── 볼린저 밴드 계산 ──────────────────────────────────────────────────

def compute_bollinger(
    ts: pd.Series, window: int = 20, num_std: float = 2.0,
) -> tuple[float, float, float]:
    """볼린저 밴드 (upper, middle, lower)를 계산한다."""
    if len(ts) < window:
        return 0.0, 0.0, 0.0
    middle = ts.rolling(window).mean().iloc[-1]
    std = ts.rolling(window).std().iloc[-1]
    if pd.isna(middle) or pd.isna(std) or abs(std) < 1e-10:
        return 0.0, 0.0, 0.0
    upper = float(middle + num_std * std)
    lower = float(middle - num_std * std)
    return upper, float(middle), lower


# ── ADX 계산 (추세 강도) ──────────────────────────────────────────────

def compute_adx(ts: pd.Series, period: int = 14) -> float:
    """가격 시계열에서 ADX(Average Directional Index)를 계산한다.

    ADX > 25: 강한 추세, ADX < 20: 약한 추세/횡보.
    Close-only 시계열에서 True Range의 근사치를 사용한다.
    """
    if len(ts) < period * 3:
        return 0.0

    # Close-only 근사: |close[t] - close[t-1]| 을 True Range로 사용
    _diff = ts.diff().abs()
    _up = ts.diff()
    _down = -ts.diff()

    # +DM / -DM 근사
    plus_dm = _up.where(_up > 0, 0.0).where(_up > _down, 0.0)
    minus_dm = _down.where(_down > 0, 0.0).where(_down > _up, 0.0)

    # 스무딩 (Wilder's EWM)
    tr_smooth = _diff.ewm(com=period - 1, min_periods=period).mean()
    plus_di = (plus_dm.ewm(com=period - 1, min_periods=period).mean() / tr_smooth.replace(0, float("nan"))) * 100
    minus_di = (minus_dm.ewm(com=period - 1, min_periods=period).mean() / tr_smooth.replace(0, float("nan"))) * 100

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, float("nan"))) * 100
    adx = dx.ewm(com=period - 1, min_periods=period).mean()

    _last = adx.iloc[-1]
    if hasattr(_last, 'iloc'):
        _last = _last.iloc[0]
    return float(_last) if pd.notna(_last) else 0.0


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
    volume: pd.Series | None = None,
    earnings_days: float | None = None,
) -> tuple[str, int, float, float]:
    """가격 시계열에서 매수 타이밍을 분석한다.

    RSI(14), MA20 대비, 5일 추세, 1주 평균 대비를 종합하여 점수 산출.
    거래량 데이터가 제공되면 거래량 확인(volume confirmation) 보정 적용.
    실적 발표 근접 시(±5일) 불확실성 감점을 적용한다.

    Args:
        ts: 가격 시계열
        volume: 거래량 시계열 (선택)
        earnings_days: 다음 실적 발표까지 남은 일수 (음수=최근 발표, 선택)

    Returns:
        (라벨, 점수, RSI값, MA20 대비 %)
    """
    if len(ts) < 20:
        return "판단 불가", 0, 0.0, 0.0

    current = float(ts.iloc[-1])

    # RSI
    rsi = compute_rsi(ts)

    # 20일 이동평균
    ma20 = safe_ma_value(ts, 20)
    if ma20 is None:
        ma20 = current
    pct_from_ma20 = compute_ma_percentage(current, ma20)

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
        # 낙하 칼날 방어: 급락 중 MA20 하회 매수 보너스를 상쇄
        # (5일 -5% 이상 급락 + MA20 대비 -3% 이하 동시 발생 시)
        if pct_from_ma20 < -3:
            score -= 1
        # 강화된 낙하 칼날 방어: -10% 이상 급락 시 추가 감점 (패닉 매도 구간)
        if recent_trend < -10:
            score -= 2  # -10%+ 급락은 반등 아닌 추세 전환 가능성

    if pct_from_1w < -2:
        score += 1

    # MACD 시그널 (골든크로스/데드크로스)
    if len(ts) >= 36:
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

    # 거래량 확인 (volume confirmation)
    if volume is not None and len(volume) >= 20:
        vol_clean = volume.dropna()
        if len(vol_clean) >= 20:
            vol_ma20 = float(vol_clean.rolling(20).mean().iloc[-1])
            vol_recent = float(vol_clean.iloc[-5:].mean()) if len(vol_clean) >= 5 else 0.0
            if vol_ma20 > 0:
                vol_ratio = vol_recent / vol_ma20
                # 가격 하락 + 거래량 감소 = 매도 압력 약화 → 매수 긍정
                if recent_trend < -1 and vol_ratio < 0.7:
                    score += 1
                # 가격 상승 + 거래량 급증 = 강한 매수세 확인
                elif recent_trend > 2 and vol_ratio > 1.5:
                    score += 1
                # 가격 상승 + 거래량 감소 = 추세 약화 → 매수 주의
                elif recent_trend > 2 and vol_ratio < 0.5:
                    score -= 1

    # ADX 추세 강도 확인 (강한 추세에서는 역추세 매수 위험, 졸업형 감점)
    if len(ts) >= 42:
        adx = compute_adx(ts)
        if adx > 30 and recent_trend < -3 and score > 0:
            if adx > 50:
                score = max(0, score - 2)  # 매우 강한 하락 추세: -2 감점 (중립까지만)
            else:
                score = max(0, score - 1)  # 강한 하락 추세: -1 감점

    # 실적 발표 근접 감점 (±5일 이내 → 불확실성으로 매수 시그널 약화)
    if earnings_days is not None and pd.notna(earnings_days):
        abs_days = abs(float(earnings_days))
        if abs_days <= 2:
            # 발표 직전/직후: 강한 감점 (2점 중립 방향 이동)
            if score > 0:
                score = max(0, score - 2)
            elif score < 0:
                score = min(0, score + 2)
        elif abs_days <= 5:
            # 발표 근접: 약한 감점 (1점 중립 방향 이동)
            if score > 0:
                score = max(0, score - 1)
            elif score < 0:
                score = min(0, score + 1)

    # 점수 범위 제한 (-3 ~ +3): 개별 시그널 누적이 추천 수량에 과도한 영향 방지
    score = max(-3, min(3, score))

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

    ma20 = safe_ma_value(ts, 20)
    if ma20 is None:
        ma20 = float(ts.iloc[-1])
    if pd.isna(ma20):
        return None

    if timing_score >= 1:
        return None
    elif timing_score == 0:
        return int(round(ma20 * fx))
    elif timing_score == -1:
        return int(round(ma20 * 0.98 * fx))
    return int(round(ma20 * 0.95 * fx))


# ── 매도 목표가 ──────────────────────────────────────────────────────

def compute_sell_target_prices(
    ts: pd.Series,
    fx: float = 1.0,
    buy_style: str = "",
) -> dict[str, int | None]:
    """투자 스타일별 익절가·손절가(원)를 계산한다.

    스타일별 기준:
      - 단타(2~5일):   익절 +3~5%, 손절 -2~3%  (일간 변동성 기반)
      - 스윙(1~4주):   익절 +7~12%, 손절 -4~5%
      - 장기보유:      익절 +20%, 손절 -8%
      - 미분류:        익절 +10%, 손절 -5%

    Returns:
        {"익절가": int|None, "손절가": int|None}
    """
    result: dict[str, int | None] = {"익절가": None, "손절가": None}

    if len(ts) < 2:
        return result

    current = float(ts.iloc[-1])
    if pd.isna(current) or current <= 0:
        return result

    # 일간 변동성 (연율화하지 않음 — 실제 일간 움직임 기준)
    daily_ret = ts.pct_change(fill_method=None).dropna()
    _std = daily_ret.std() if len(daily_ret) > 10 else float("nan")
    daily_vol = float(_std) if pd.notna(_std) else 0.02

    if buy_style == "단타":
        # 2~5일 보유: 일간 변동성 × 보유일수의 제곱근 기반
        # 익절 = 일간변동성 × sqrt(3일) × 2 (약 +3~5%)
        hold_days = 3
        profit_pct = max(3.0, min(8.0, daily_vol * (hold_days ** 0.5) * 200))
        loss_pct = max(2.0, min(4.0, daily_vol * (hold_days ** 0.5) * 100))
    elif buy_style == "스윙(1~4주)":
        # 7~20일 보유
        hold_days = 12
        profit_pct = max(7.0, min(15.0, daily_vol * (hold_days ** 0.5) * 200))
        loss_pct = max(4.0, min(6.0, daily_vol * (hold_days ** 0.5) * 100))
    elif buy_style == "장기보유":
        # 수개월 보유
        profit_pct = 20.0
        loss_pct = 8.0
    else:
        # 미분류: 중간 기준
        profit_pct = 10.0
        loss_pct = 5.0

    result["익절가"] = int(round(current * (1 + profit_pct / 100) * fx))
    result["손절가"] = int(round(current * (1 - loss_pct / 100) * fx))

    return result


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

    daily_ret = ts.pct_change(fill_method=None).dropna()
    vol_annual = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0.0

    # 5일 모멘텀 (단기 반등/급등)
    base_5d = float(ts.iloc[-5]) if len(ts) >= 5 else current
    mom_5d = (current / base_5d - 1) * 100 if abs(base_5d) > 1e-10 else 0.0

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


def estimate_sell_date(
    style: str,
    ts: pd.Series,
    factor_scores: dict | None = None,
) -> str:
    """단타/스윙 종목의 예상 매도일을 추정한다.

    기술적 지표(RSI, 변동성, 모멘텀)와 스타일에 따라
    보유 기간을 추정하고 예상 매도 날짜를 반환한다.

    Args:
        style: "단타" | "스윙(1~4주)" | "장기보유"
        ts: 가격 시계열
        factor_scores: 팩터 점수 딕셔너리

    Returns:
        예상 매도일 문자열 (MM/DD) 또는 빈 문자열
    """
    if style == "장기보유" or len(ts) < 10:
        return ""

    from datetime import datetime, timedelta

    rsi = compute_rsi(ts)
    daily_ret = ts.pct_change(fill_method=None).dropna()
    vol_annual = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0.3

    if style == "단타":
        # 기본 3~5 거래일
        if rsi <= 30:
            # RSI 과매도 반등: 빠른 회복 기대
            hold_days = 3
        elif vol_annual > 0.40:
            # 고변동성: 빠른 진입/탈출
            hold_days = 2
        elif rsi <= 40:
            hold_days = 4
        else:
            hold_days = 5
    else:
        # 스윙(1~4주): 기본 10~20 거래일
        fs = factor_scores or {}
        m = fs.get("score_momentum", 50)
        fundamental_strength = (
            fs.get("score_quality", 50)
            + fs.get("score_value", 50)
            + fs.get("score_growth", 50)
        ) / 3

        if rsi <= 35:
            # 과매도 반등: 1~2주
            hold_days = 7
        elif m >= 65:
            # 강한 모멘텀: 3~4주 (추세 탈 수 있음)
            hold_days = 20
        elif vol_annual > 0.35:
            # 변동성 높으면 짧게
            hold_days = 10
        elif fundamental_strength >= 55:
            # 펀더멘탈 괜찮으면 좀 더 보유
            hold_days = 15
        else:
            hold_days = 12

    # 거래일 → 달력일 변환 (×7/5)
    calendar_days = int(hold_days * 7 / 5)
    sell_date = datetime.now() + timedelta(days=calendar_days)
    return sell_date.strftime("%m/%d")
