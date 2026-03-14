"""이동평균 계산 유틸리티 — 여러 분석 모듈에서 공유.

timing.py, sell_signals.py, regime.py에서 사용하는 이동평균 로직을
중앙집중식으로 관리하여 DRY 원칙 준수.
"""

from __future__ import annotations

import pandas as pd


def safe_ma_value(
    ts: pd.Series,
    window: int,
    lookback: int | None = None,
) -> float | None:
    """이동평균을 안전하게 계산하여 반환한다.

    Args:
        ts: 가격 시계열
        window: 이동평균 윈도우 (거래일)
        lookback: 이전 몇 개 행 기준 (None이면 현재, -5면 5일 전)

    Returns:
        float: 이동평균 값 (NaN이면 None 반환)
    """
    if len(ts) < window:
        return None

    ma_series = ts.rolling(window).mean()
    if lookback is None:
        idx = -1
    else:
        idx = lookback

    try:
        ma_val = ma_series.iloc[idx]
    except IndexError:
        return None
    return float(ma_val) if pd.notna(ma_val) else None


def compute_ma_percentage(
    current: float,
    ma_value: float | None,
) -> float:
    """현재가 대비 이동평균 편차 (%)를 계산한다.

    Args:
        current: 현재 가격
        ma_value: 이동평균 값 (None이면 0 반환)

    Returns:
        float: 편차율 (%) (예: -3.5 = MA 대비 3.5% 하회)
    """
    if ma_value is None or abs(ma_value) < 1e-10:
        return 0.0
    if not pd.notna(current):
        return 0.0
    return (current / ma_value - 1) * 100


def is_above_ma(ts: pd.Series, window: int, lookback: int | None = None) -> bool:
    """현재 가격이 이동평균 위에 있는지 확인한다.

    Args:
        ts: 가격 시계열
        window: 이동평균 윈도우
        lookback: 기준 행 (None=현재, -5=5일 전)

    Returns:
        bool: 위 있으면 True, 없으면 False
    """
    if len(ts) < window:
        return False

    ma_val = safe_ma_value(ts, window, lookback)
    if ma_val is None:
        return False

    if lookback is None:
        idx = -1
    else:
        idx = lookback

    try:
        price = ts.iloc[idx]
    except IndexError:
        return False
    return float(price) > ma_val if pd.notna(price) else False


def detect_ma_crossover(
    ts: pd.Series,
    fast_window: int,
    slow_window: int,
) -> tuple[bool, bool]:
    """이동평균 골든크로스/데드크로스를 감지한다.

    Args:
        ts: 가격 시계열
        fast_window: 빠른 이동평균 윈도우 (예: 50)
        slow_window: 느린 이동평균 윈도우 (예: 200)

    Returns:
        (golden_cross, dead_cross):
            - golden_cross: True if fast > slow (and was fast <= slow before)
            - dead_cross: True if fast < slow (and was fast >= slow before)
    """
    if len(ts) < slow_window + 1:
        return False, False

    # rolling()을 윈도우당 1회만 계산하여 2개 값 추출 (기존 4회 → 2회)
    fast_ma = ts.rolling(fast_window).mean()
    slow_ma = ts.rolling(slow_window).mean()

    fast_curr_v = fast_ma.iloc[-1]
    slow_curr_v = slow_ma.iloc[-1]
    fast_prev_v = fast_ma.iloc[-2]
    slow_prev_v = slow_ma.iloc[-2]

    if any(pd.isna(v) for v in [fast_curr_v, slow_curr_v, fast_prev_v, slow_prev_v]):
        return False, False

    golden_cross = bool(fast_prev_v <= slow_prev_v and fast_curr_v > slow_curr_v)
    dead_cross = bool(fast_prev_v >= slow_prev_v and fast_curr_v < slow_curr_v)

    return golden_cross, dead_cross
