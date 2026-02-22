"""보유 종목 평가 — 섹터 상대 펀더멘탈 + 기술적 + PnL 통합 모듈.

telegram, dashboard 모두 이 모듈을 단일 진입점으로 사용한다.
"""

from __future__ import annotations

import pandas as pd

from .timing import compute_rsi, compute_timing_score

# ── 섹터/산업 벤치마크 ───────────────────────────────────────────────

INDUSTRY_BENCH: dict[str, dict] = {
    "Aerospace & Defense":              {"pe": 45, "roe": 0.12, "margin": 0.09, "de": 75, "rev_g": 0.05, "earn_g": 0.07},
    "Semiconductors":                   {"pe": 38, "roe": 0.15, "margin": 0.18, "de": 30, "rev_g": 0.12, "earn_g": 0.15},
    "Consumer Electronics":             {"pe": 30, "roe": 0.25, "margin": 0.20, "de": 60, "rev_g": 0.08, "earn_g": 0.10},
    "Software - Application":           {"pe": 45, "roe": 0.15, "margin": 0.18, "de": 35, "rev_g": 0.15, "earn_g": 0.15},
    "Software - Infrastructure":        {"pe": 50, "roe": 0.12, "margin": 0.15, "de": 40, "rev_g": 0.18, "earn_g": 0.18},
    "Drug Manufacturers - General":     {"pe": 22, "roe": 0.18, "margin": 0.20, "de": 60, "rev_g": 0.07, "earn_g": 0.08},
    "Biotechnology":                    {"pe": 30, "roe": 0.10, "margin": 0.10, "de": 50, "rev_g": 0.10, "earn_g": 0.12},
    "Drug Manufacturers - Specialty & Generic": {"pe": 15, "roe": 0.12, "margin": 0.12, "de": 55, "rev_g": 0.05, "earn_g": 0.06},
    "Insurance - Property & Casualty":  {"pe": 13, "roe": 0.12, "margin": 0.09, "de": 30, "rev_g": 0.06, "earn_g": 0.08},
    "Insurance - Diversified":          {"pe": 14, "roe": 0.15, "margin": 0.12, "de": 50, "rev_g": 0.06, "earn_g": 0.08},
    "Asset Management":                 {"pe": 16, "roe": 0.14, "margin": 0.22, "de": 40, "rev_g": 0.06, "earn_g": 0.08},
    "Credit Services":                  {"pe": 14, "roe": 0.18, "margin": 0.20, "de": 60, "rev_g": 0.08, "earn_g": 0.10},
    "Discount Stores":                  {"pe": 30, "roe": 0.25, "margin": 0.03, "de": 70, "rev_g": 0.07, "earn_g": 0.08},
    "Entertainment":                    {"pe": 30, "roe": 0.15, "margin": 0.12, "de": 65, "rev_g": 0.08, "earn_g": 0.10},
    "Specialty Retail":                 {"pe": 18, "roe": 0.20, "margin": 0.06, "de": 50, "rev_g": 0.05, "earn_g": 0.06},
    "Furnishings, Fixtures & Appliances": {"pe": 15, "roe": 0.15, "margin": 0.07, "de": 50, "rev_g": 0.05, "earn_g": 0.06},
}

SECTOR_BENCH: dict[str, dict] = {
    "Technology":             {"pe": 35, "roe": 0.18, "margin": 0.19, "de": 45,  "rev_g": 0.10, "earn_g": 0.12},
    "Healthcare":             {"pe": 25, "roe": 0.14, "margin": 0.14, "de": 55,  "rev_g": 0.08, "earn_g": 0.10},
    "Financial Services":     {"pe": 15, "roe": 0.11, "margin": 0.18, "de": 90,  "rev_g": 0.06, "earn_g": 0.08},
    "Industrials":            {"pe": 25, "roe": 0.13, "margin": 0.08, "de": 80,  "rev_g": 0.06, "earn_g": 0.08},
    "Consumer Cyclical":      {"pe": 25, "roe": 0.14, "margin": 0.08, "de": 75,  "rev_g": 0.07, "earn_g": 0.09},
    "Consumer Defensive":     {"pe": 22, "roe": 0.16, "margin": 0.08, "de": 80,  "rev_g": 0.05, "earn_g": 0.06},
    "Energy":                 {"pe": 12, "roe": 0.14, "margin": 0.09, "de": 45,  "rev_g": 0.04, "earn_g": 0.05},
    "Utilities":              {"pe": 18, "roe": 0.09, "margin": 0.12, "de": 130, "rev_g": 0.04, "earn_g": 0.05},
    "Real Estate":            {"pe": 35, "roe": 0.07, "margin": 0.18, "de": 85,  "rev_g": 0.05, "earn_g": 0.05},
    "Communication Services": {"pe": 20, "roe": 0.13, "margin": 0.14, "de": 65,  "rev_g": 0.06, "earn_g": 0.08},
    "Basic Materials":        {"pe": 16, "roe": 0.11, "margin": 0.08, "de": 50,  "rev_g": 0.05, "earn_g": 0.05},
}

MARKET_BENCH: dict = {"pe": 22, "roe": 0.14, "margin": 0.12, "de": 70, "rev_g": 0.07, "earn_g": 0.08}


# ── 상승 가능성 라벨 ─────────────────────────────────────────────────

def upside_label(score: float) -> str:
    """종합점수 → 상승 가능성 등급."""
    if score >= 65:
        return "매우 높음"
    elif score >= 60:
        return "높음"
    elif score >= 55:
        return "보통"
    elif score >= 50:
        return "낮음"
    return "매우 낮음"


# ── 추천 수량 ────────────────────────────────────────────────────────

def recommend_qty(composite_score: float, timing_score: int) -> str:
    """composite_score + timing_score로 추천 수량 계산."""
    s = 0
    if composite_score >= 65:
        s += 3
    elif composite_score >= 60:
        s += 2
    elif composite_score >= 55:
        s += 1
    s += timing_score

    if s >= 5:
        return "5주"
    elif s >= 4:
        return "3주"
    elif s >= 3:
        return "2주"
    elif s >= 2:
        return "1주"
    return "-"


# ── 보유 종목 통합 점수 ──────────────────────────────────────────────

def compute_holding_score(ts: pd.Series, pnl_pct: float, fund_info: dict) -> int:
    """보유 종목 통합 점수 — 섹터 상대 펀더멘탈 + 기술적 + 수익률.

    Returns:
        int: 통합 점수 (높을수록 매수 적극, 낮을수록 손절)
    """
    score = 0

    # ── 1) 섹터 상대 펀더멘탈 ──
    industry = fund_info.get("industry", "")
    sector = fund_info.get("sector", "")
    bench = INDUSTRY_BENCH.get(industry) or SECTOR_BENCH.get(sector) or MARKET_BENCH

    pe = (fund_info.get("forwardPE") or fund_info.get("forwardPe")
          or fund_info.get("trailingPE") or fund_info.get("trailingPe"))
    if pe and pe > 0 and bench["pe"] > 0:
        ratio = pe / bench["pe"]
        if ratio < 0.65:
            score += 2
        elif ratio < 1.0:
            score += 1
        elif ratio > 1.5:
            score -= 1

    roe = fund_info.get("returnOnEquity")
    if roe is not None and bench["roe"] > 0:
        if roe < 0:
            score -= 1
        else:
            ratio = roe / bench["roe"]
            if ratio > 1.5:
                score += 2
            elif ratio > 1.0:
                score += 1
            elif ratio < 0.5:
                score -= 1

    margins = fund_info.get("profitMargins")
    if margins is not None and bench["margin"] > 0:
        if margins < 0:
            score -= 1
        else:
            ratio = margins / bench["margin"]
            if ratio > 1.5:
                score += 1
            elif ratio < 0.5:
                score -= 1

    dte = fund_info.get("debtToEquity")
    if dte is not None and bench["de"] > 0:
        ratio = dte / bench["de"]
        if ratio < 0.6:
            score += 1
        elif ratio > 1.8:
            score -= 1

    rev_g = fund_info.get("revenueGrowth")
    if rev_g is not None:
        diff = rev_g - bench["rev_g"]
        if diff > 0.10:
            score += 1
        elif diff < -0.10:
            score -= 1

    earn_g = fund_info.get("earningsGrowth")
    if earn_g is not None:
        diff = earn_g - bench["earn_g"]
        if diff > 0.10:
            score += 1
        elif diff < -0.15:
            score -= 1

    # ── 2) 기술적 타이밍 ──
    if len(ts) >= 20:
        current = float(ts.iloc[-1])

        rsi = compute_rsi(ts)
        _ma20_raw = ts.rolling(20).mean().iloc[-1]
        ma20 = float(_ma20_raw) if pd.notna(_ma20_raw) else current
        pct_from_ma20 = (current / ma20 - 1) * 100 if abs(ma20) > 1e-10 else 0.0

        _base_5d = (float(ts.iloc[-5])
                    if len(ts) >= 5 and pd.notna(ts.iloc[-5]) and abs(float(ts.iloc[-5])) > 1e-10
                    else current)
        recent_trend = (current / _base_5d - 1) * 100

        avg_1w = float(ts.iloc[-5:].mean()) if len(ts) >= 5 else current
        pct_from_1w = (current / avg_1w - 1) * 100 if abs(avg_1w) > 1e-10 else 0.0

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

        # 3개월 고점 대비 하락폭
        high_3m = float(ts.max())
        from_high = (current / high_3m - 1) * 100 if abs(high_3m) > 1e-10 else 0.0
        if from_high < -25:
            score -= 2
        elif from_high < -15:
            score -= 1

    # ── 3) 수익률 보정 ──
    if -5 <= pnl_pct < 0:
        score += 1
    elif pnl_pct < -25:
        score -= 2
    elif pnl_pct < -15:
        score -= 1
    elif pnl_pct > 10:
        score += 1

    return score


def assess_holding(
    ts: pd.Series, pnl_pct: float, fund_info: dict,
) -> tuple[str, str, str]:
    """보유 종목 평가 — 추가 매수 추천 + 손절 판단 + 추천 수량.

    Returns:
        (추가 매수 추천, 손절 판단, 추천 수량)
    """
    score = compute_holding_score(ts, pnl_pct, fund_info)

    # 추천 수량
    if score >= 7:
        qty = "5주"
    elif score >= 5:
        qty = "3주"
    elif score >= 3:
        qty = "2주"
    elif score >= 1:
        qty = "1주"
    else:
        qty = "-"

    # 통합 판정
    if score >= 5:
        return "적극 추가 매수", "존버 (유망)", qty
    elif score >= 3:
        return "추가 매수 괜찮음", "존버 (보유)", qty
    elif score >= 1:
        return "중립", "관망", qty
    elif score >= -1:
        return "추가 매수 보류", "관망", qty
    elif score >= -3:
        return "추가 매수 비추", "손절 검토", qty
    return "추가 매수 비추", "손절 권장", qty
