"""배당 ETF 스코어링 — 배당수익률·변동성·수익률·베타 통합 모듈.

telegram, dashboard 모두 이 모듈을 단일 진입점으로 사용한다.
"""

from __future__ import annotations

import logging
import math

import pandas as pd

logger = logging.getLogger(__name__)


def _safe(val: float, default: float = 0.0) -> float:
    """NaN/Inf/비숫자를 default로 치환한다."""
    try:
        f = float(val) if val is not None else default
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def compute_etf_score(
    div_yield: float,
    vol: float,
    ret_3m: float,
    beta: float | None = None,
) -> float:
    """ETF 종합 점수 계산.

    - 배당수익률 (최대 30점)
    - 저변동성 (최대 30점)
    - 3개월 수익률 (최대 20점)
    - 저베타 가산 / 고베타 감점 (±10점)
    """
    div_yield = _safe(div_yield)
    vol = _safe(vol)
    ret_3m = _safe(ret_3m)

    score = 0.0
    score += min(max(div_yield * 100 * 5, 0), 30)
    score += max(0, 30 - vol * 100) if vol > 1e-6 else 0
    score += min(max(ret_3m, 0) * 2, 20)
    if beta is not None:
        try:
            beta = float(beta)
        except (TypeError, ValueError):
            beta = None
    if beta is not None and math.isfinite(beta):
        if beta < 0:
            score -= 20  # 인버스/숏 ETF 대폭 감점
        elif beta < 1.0:
            score += 10
        elif beta > 1.3:
            score -= 10
    return score


def compute_kr_etf_div_beta(
    tickers: list[str],
    prices: pd.DataFrame,
    latest_prices: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """한국 ETF의 배당수익률·베타를 일괄 계산한다.

    Parameters
    ----------
    tickers : list[str]
        yfinance 티커 리스트 (예: ["402970.KS", ...])
    prices : pd.DataFrame
        3개월 종가 DataFrame (columns=티커)
    latest_prices : dict[str, float] | None
        장중 최신 시세 (없으면 prices의 마지막 종가 사용)

    Returns
    -------
    (div_yield_map, beta_map) : tuple[dict, dict]
    """
    import yfinance as yf

    div_yield_map: dict[str, float] = {}
    beta_map: dict[str, float] = {}
    _latest = latest_prices or {}

    for tk in tickers:
        try:
            tk_obj = yf.Ticker(tk)
            divs = tk_obj.dividends
            if len(divs) > 0:
                one_year_ago = pd.Timestamp.now() - pd.Timedelta(days=365)
                _div_idx = divs.index.tz_localize(None) if divs.index.tz else divs.index
                recent = divs[_div_idx >= one_year_ago]
                total_div = recent.sum()
                _ts = prices[tk].dropna() if tk in prices.columns else pd.Series(dtype=float)
                _lp = _latest.get(tk)
                price_now = _lp if _lp is not None else (float(_ts.iloc[-1]) if len(_ts) > 0 else 0)
                if price_now > 0:
                    div_yield_map[tk] = total_div / float(price_now)
            beta_val = (tk_obj.info or {}).get("beta")
            if beta_val is not None and pd.notna(beta_val):
                beta_map[tk] = float(beta_val)
        except Exception as e:
            logger.debug("KR ETF %s 배당/베타 조회 실패: %s", tk, e)

    return div_yield_map, beta_map


def compute_etf_qty(etf_score: float, timing_score: int) -> str:
    """ETF 종합 점수 + 타이밍 → 추천 수량."""
    qty_score = 0
    if etf_score >= 50:
        qty_score += 3
    elif etf_score >= 40:
        qty_score += 2
    elif etf_score >= 30:
        qty_score += 1
    qty_score += timing_score

    if qty_score >= 5:
        return "5주"
    elif qty_score >= 4:
        return "3주"
    elif qty_score >= 3:
        return "2주"
    elif qty_score >= 2:
        return "1주"
    return "-"


def compute_etf_stats(ts: pd.Series) -> tuple[float, float]:
    """ETF 시계열에서 연율화 변동성과 3개월 수익률을 계산한다.

    Returns:
        (vol, ret_3m)
    """
    daily_ret = ts.pct_change(fill_method=None).dropna()
    vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0.0
    base_price = float(ts.iloc[0])
    current = float(ts.iloc[-1])
    ret_3m = (current / base_price - 1) * 100 if abs(base_price) > 1e-10 else 0.0
    return vol, ret_3m
