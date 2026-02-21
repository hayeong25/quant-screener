"""추천 이력 저장 — 매 파이프라인 실행 시 추천 결과를 기록한다."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

HISTORY_COLS = [
    "date", "run_time", "source", "ticker",
    "composite_score", "factor_score", "trend_score", "sector_mult",
    "buy_timing", "timing_score", "recommended_qty",
    "price_local", "rsi_14", "ma20_distance_pct",
    "score_risk", "score_quality", "score_value",
    "score_momentum", "score_growth",
]


def _compute_timing(ts: pd.Series) -> tuple[str, int, float, float]:
    """매수 타이밍 판단 (dashboard._buy_timing과 동일 로직).

    Returns: (타이밍 라벨, 점수, RSI, MA20 대비 %)
    """
    if len(ts) < 20:
        return "판단 불가", 0, 0.0, 0.0

    current = float(ts.iloc[-1])

    delta = ts.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = float(gain.iloc[-1]) / float(loss.iloc[-1]) if float(loss.iloc[-1]) != 0 else 100
    rsi = 100 - (100 / (1 + rs))

    ma20 = float(ts.rolling(20).mean().iloc[-1])
    pct_from_ma20 = (current / ma20 - 1) * 100

    recent_trend = (current / float(ts.iloc[-min(5, len(ts))]) - 1) * 100
    avg_1w = float(ts.iloc[-5:].mean()) if len(ts) >= 5 else current
    pct_from_1w = (current / avg_1w - 1) * 100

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

    if score >= 2:
        label = "지금 매수"
    elif score >= 1:
        label = "매수 괜찮음"
    elif score == 0:
        label = "중립"
    elif score >= -1:
        label = "조금 대기"
    else:
        label = "대기 권장"

    return label, score, rsi, pct_from_ma20


def _recommend_qty_from_score(comp_score: float, timing_score: int) -> str:
    """composite_score + timing_score로 추천 수량 계산."""
    s = 0
    if comp_score >= 65:
        s += 3
    elif comp_score >= 60:
        s += 2
    elif comp_score >= 55:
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


def save_recommendations(
    screening: pd.DataFrame,
    factors: pd.DataFrame,
    trend: pd.DataFrame,
    sector_outlook: dict[str, float],
    prices: pd.DataFrame,
    spy: pd.Series,
    output_dir: Path,
    date: str,
    market: str = "US",
) -> None:
    """TOP 30 + 보유 종목의 추천 결과를 이력 CSV에 append한다."""
    feedback_dir = output_dir / "feedback"
    feedback_dir.mkdir(exist_ok=True)
    history_path = feedback_dir / f"recommendation_history_{market}.csv"

    run_time = datetime.now().strftime("%H:%M")
    rows: list[dict] = []

    # --- TOP 30 ---
    def _safe_float(val, default=0.0):
        """NaN/NAType 안전 변환."""
        try:
            v = float(val)
            return v if pd.notna(v) else default
        except (TypeError, ValueError):
            return default

    for ticker in screening.index:
        row = screening.loc[ticker]
        comp = _safe_float(row.get("composite_score", 0))

        # 팩터/추세/섹터 점수
        factor_s = 0.0
        trend_s = 0.0
        sector_m = 1.0
        if ticker in factors.index:
            sector = factors.loc[ticker, "sector"] if "sector" in factors.columns else ""
            sector_m = sector_outlook.get(sector, 1.0)
            score_cats = ["score_risk", "score_quality", "score_value",
                          "score_momentum", "score_growth"]
            factor_s = sum(_safe_float(row.get(c, 0)) for c in score_cats if c in row.index)
        if ticker in trend.index:
            tr = trend.loc[ticker]
            trend_s = _safe_float(tr.get("r_squared", 0)) * 40 if "r_squared" in tr.index else 0.0

        # 가격 기반 타이밍
        price_local = 0.0
        timing_label, t_score, rsi_val, ma20_dist = "판단 불가", 0, 0.0, 0.0
        if ticker in prices.columns:
            ts = prices[ticker].dropna()
            if len(ts) > 0:
                price_local = float(ts.iloc[-1])
            timing_label, t_score, rsi_val, ma20_dist = _compute_timing(ts)

        qty = _recommend_qty_from_score(comp, t_score)

        rows.append({
            "date": date,
            "run_time": run_time,
            "source": "top30",
            "ticker": ticker,
            "composite_score": round(comp, 2),
            "factor_score": round(factor_s, 2),
            "trend_score": round(trend_s, 2),
            "sector_mult": round(sector_m, 3),
            "buy_timing": timing_label,
            "timing_score": t_score,
            "recommended_qty": qty,
            "price_local": round(price_local, 4),
            "rsi_14": round(rsi_val, 1),
            "ma20_distance_pct": round(ma20_dist, 2),
            "score_risk": round(_safe_float(row.get("score_risk", 0)), 2),
            "score_quality": round(_safe_float(row.get("score_quality", 0)), 2),
            "score_value": round(_safe_float(row.get("score_value", 0)), 2),
            "score_momentum": round(_safe_float(row.get("score_momentum", 0)), 2),
            "score_growth": round(_safe_float(row.get("score_growth", 0)), 2),
        })

    # --- 보유 종목 (US 시장만) ---
    if market != "US":
        if not rows:
            return
        new_df = pd.DataFrame(rows, columns=HISTORY_COLS)
        if history_path.exists():
            new_df.to_csv(history_path, mode="a", header=False, index=False)
        else:
            new_df.to_csv(history_path, index=False)
        logger.info("추천 이력 저장: %d건 (%s)", len(rows), date)
        return

    holdings_path = output_dir.parent / "config" / "my_holdings.yaml"
    if holdings_path.exists():
        with open(holdings_path, encoding="utf-8") as f:
            holdings = yaml.safe_load(f).get("holdings", [])

        for h in holdings:
            ticker = h["ticker"]

            # TOP 30에 이미 포함된 종목은 중복 저장하지 않음
            if ticker in screening.index:
                continue

            comp = 0.0
            s_risk = s_qual = s_val = s_mom = s_grow = 0.0

            price_local = 0.0
            timing_label, t_score, rsi_val, ma20_dist = "판단 불가", 0, 0.0, 0.0
            if ticker in prices.columns:
                ts = prices[ticker].dropna()
                if len(ts) > 0:
                    price_local = float(ts.iloc[-1])
                timing_label, t_score, rsi_val, ma20_dist = _compute_timing(ts)

            qty = _recommend_qty_from_score(comp, t_score)

            rows.append({
                "date": date,
                "run_time": run_time,
                "source": "holding",
                "ticker": ticker,
                "composite_score": round(comp, 2),
                "factor_score": 0.0,
                "trend_score": 0.0,
                "sector_mult": 1.0,
                "buy_timing": timing_label,
                "timing_score": t_score,
                "recommended_qty": qty,
                "price_local": round(price_local, 4),
                "rsi_14": round(rsi_val, 1),
                "ma20_distance_pct": round(ma20_dist, 2),
                "score_risk": round(s_risk, 2),
                "score_quality": round(s_qual, 2),
                "score_value": round(s_val, 2),
                "score_momentum": round(s_mom, 2),
                "score_growth": round(s_grow, 2),
            })

    if not rows:
        return

    new_df = pd.DataFrame(rows, columns=HISTORY_COLS)

    # append 모드
    if history_path.exists():
        new_df.to_csv(history_path, mode="a", header=False, index=False)
    else:
        new_df.to_csv(history_path, index=False)

    logger.info("추천 이력 저장: %d건 (%s)", len(rows), date)
