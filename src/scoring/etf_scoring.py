"""배당 ETF 스코어링 — 배당수익률·변동성·수익률·베타 통합 모듈.

telegram, dashboard 모두 이 모듈을 단일 진입점으로 사용한다.
"""

from __future__ import annotations

import math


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
    score += max(0, 30 - vol * 100)
    score += min(max(ret_3m, 0) * 2, 20)
    if beta is not None and not (isinstance(beta, float) and (math.isnan(beta) or math.isinf(beta))):
        beta = float(beta)
        if beta < 1.0:
            score += 10
        elif beta > 1.3:
            score -= 10
    return score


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
