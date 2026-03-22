"""시장 레짐 감지 — 상승장/하락장/횡보장을 분류하고 전략을 조정한다.

SPY/KOSPI의 추세, VIX, 시장 폭(breadth)을 종합 분석하여
현재 시장 상태를 판단하고, 전략 파라미터를 동적으로 조정한다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .moving_averages import detect_ma_crossover, safe_ma_value

logger = logging.getLogger(__name__)


@dataclass
class MarketRegime:
    """시장 레짐 분석 결과."""

    regime: str                 # "bull", "bear", "sideways"
    label: str                  # "상승장", "하락장", "횡보장"
    confidence: float           # 0~1 확신도
    signals: dict[str, str]     # 개별 시그널 상세
    adjustments: dict[str, float]  # 전략 조정 계수


# ── 레짐별 전략 조정 ──────────────────────────────────────────────────

REGIME_ADJUSTMENTS = {
    "bull": {
        "momentum_boost": 1.2,      # 모멘텀 팩터 가중 ↑
        "risk_weight": 0.8,         # 리스크 팩터 가중 ↓
        "value_boost": 1.0,         # 밸류 팩터 유지
        "cash_ratio": 0.0,          # 현금 비중
        "top_n_multiplier": 1.0,    # TOP N 유지
        "stop_loss_pct": -15.0,     # 넉넉한 손절
        "min_conviction": 2,        # 최소 컨빅션 카테고리 수
    },
    "sideways": {
        "momentum_boost": 0.8,      # 모멘텀 약화
        "risk_weight": 1.2,         # 리스크 가중
        "value_boost": 1.3,         # 밸류 강화
        "cash_ratio": 0.15,         # 15% 현금 (0.10→0.15)
        "top_n_multiplier": 0.6,    # TOP N 축소 (0.8→0.6)
        "stop_loss_pct": -10.0,     # 손절 타이트 (12→10)
        "min_conviction": 3,        # 최소 3개 카테고리 합의
    },
    "bear": {
        "momentum_boost": 0.5,      # 모멘텀 대폭 축소 (0.7→0.5)
        "risk_weight": 2.0,         # 리스크 대폭 강화 (1.5→2.0)
        "value_boost": 1.5,         # 밸류 강화 (저평가 방어주 선호)
        "cash_ratio": 0.50,         # 50% 현금 (0.30→0.50)
        "top_n_multiplier": 0.33,   # TOP 10만 (0.5→0.33)
        "stop_loss_pct": -5.0,      # 매우 타이트 (8→5)
        "min_conviction": 4,        # 최소 4개 카테고리 합의 필요
    },
}


def detect_regime(
    benchmark_prices: pd.Series,
    vix_prices: pd.Series | None = None,
    breadth_data: pd.DataFrame | None = None,
    macro_signals: dict | None = None,
) -> MarketRegime:
    """시장 레짐을 감지한다.

    Args:
        benchmark_prices: SPY 또는 KOSPI 일별 종가 (최소 200일)
        vix_prices: VIX 일별 종가 (선택)
        breadth_data: 시장 폭 데이터 (선택) — advance/decline 등
        macro_signals: 매크로 시그널 dict (선택) — yield curve, macro score 등

    Returns:
        MarketRegime
    """
    signals: dict[str, str] = {}
    bull_score = 0  # 양수=상승, 음수=하락

    # DataFrame → Series 변환 (단일/다중 컬럼 DataFrame 입력 방어)
    if hasattr(benchmark_prices, "columns"):
        benchmark_prices = benchmark_prices.iloc[:, 0] if len(benchmark_prices.columns) > 0 else pd.Series(dtype=float)
    if vix_prices is not None and hasattr(vix_prices, "columns"):
        vix_prices = vix_prices.iloc[:, 0] if len(vix_prices.columns) > 0 else pd.Series(dtype=float)

    if len(benchmark_prices) < 50:
        return MarketRegime(
            regime="sideways", label="횡보장", confidence=0.0,
            signals={"error": "데이터 부족"}, adjustments=REGIME_ADJUSTMENTS["sideways"],
        )

    # 후미 NaN 제거 (yfinance 데이터에서 흔히 발생)
    benchmark_prices = benchmark_prices.dropna()
    if len(benchmark_prices) < 50:
        return MarketRegime(
            regime="sideways", label="횡보장", confidence=0.0,
            signals={"error": "데이터 부족 (NaN 제거 후)"}, adjustments=REGIME_ADJUSTMENTS["sideways"],
        )

    current = float(benchmark_prices.iloc[-1])

    # ── 1) 이동평균 위치 (가중치: 3) ──
    if len(benchmark_prices) >= 200:
        ma200 = safe_ma_value(benchmark_prices, 200)
        ma50 = safe_ma_value(benchmark_prices, 50)

        pct_from_ma200 = (current / ma200 - 1) * 100 if ma200 and abs(ma200) > 1e-10 else 0.0
        if current > (ma200 or 0):
            signals["MA200"] = f"상방 ({pct_from_ma200:+.1f}%)"
            bull_score += 2
        else:
            signals["MA200"] = f"하방 ({pct_from_ma200:+.1f}%)"
            bull_score -= 2

        # 골든크로스 / 데드크로스 감지
        golden, dead = detect_ma_crossover(benchmark_prices, 50, 200)
        if golden or (ma50 and ma200 and ma50 > ma200):
            signals["MA교차"] = "골든크로스"
            bull_score += 1
        elif dead or (ma50 and ma200 and ma50 < ma200):
            signals["MA교차"] = "데드크로스"
            bull_score -= 1
    elif len(benchmark_prices) >= 50:
        ma50 = safe_ma_value(benchmark_prices, 50)
        if ma50 and current > ma50:
            signals["MA50"] = "상방"
            bull_score += 1
        else:
            signals["MA50"] = "하방"
            bull_score -= 1

    # ── 2) 추세 강도 — 선형회귀 기울기 (가중치: 2) ──
    lookback = min(60, len(benchmark_prices))
    recent = benchmark_prices.iloc[-lookback:].dropna()
    x = np.arange(len(recent))
    y = recent.values.astype(float)
    y = y.flatten() if y.ndim > 1 else y
    _y_mean = y.mean()
    if len(y) < 5 or not np.isfinite(_y_mean) or abs(_y_mean) < 1e-10:
        daily_return_trend = 0.0
    else:
        slope = float(np.polyfit(x, y, 1)[0])
        daily_return_trend = float(slope / _y_mean * 100)  # 일평균 % 변화

    if daily_return_trend > 0.05:
        signals["추세"] = f"상승 ({daily_return_trend:.3f}%/일)"
        bull_score += 2
    elif daily_return_trend < -0.05:
        signals["추세"] = f"하락 ({daily_return_trend:.3f}%/일)"
        bull_score -= 2
    else:
        signals["추세"] = f"횡보 ({daily_return_trend:.3f}%/일)"

    # ── 3) 모멘텀 — 최근 수익률 (가중치: 2) ──
    _base_1m = float(benchmark_prices.iloc[-min(21, len(benchmark_prices))])
    _base_3m = float(benchmark_prices.iloc[-min(63, len(benchmark_prices))])
    ret_1m = (current / _base_1m - 1) * 100 if abs(_base_1m) > 1e-10 else 0.0
    ret_3m = (current / _base_3m - 1) * 100 if abs(_base_3m) > 1e-10 else 0.0

    if ret_1m > 3 and ret_3m > 5:
        signals["모멘텀"] = f"강세 (1M:{ret_1m:+.1f}%, 3M:{ret_3m:+.1f}%)"
        bull_score += 2
    elif ret_1m < -3 and ret_3m < -5:
        signals["모멘텀"] = f"약세 (1M:{ret_1m:+.1f}%, 3M:{ret_3m:+.1f}%)"
        bull_score -= 2
    elif ret_1m < -3 or ret_3m < -5:
        signals["모멘텀"] = f"혼조 (1M:{ret_1m:+.1f}%, 3M:{ret_3m:+.1f}%)"
        bull_score -= 1
    else:
        signals["모멘텀"] = f"보통 (1M:{ret_1m:+.1f}%, 3M:{ret_3m:+.1f}%)"

    # ── 4) 변동성 — 실현 변동성 (가중치: 1) ──
    daily_ret = benchmark_prices.pct_change(fill_method=None).dropna()
    vol_20d = float(daily_ret.iloc[-20:].std() * np.sqrt(252) * 100) if len(daily_ret) >= 20 else 15.0

    if vol_20d > 25:
        signals["변동성"] = f"높음 ({vol_20d:.1f}%)"
        bull_score -= 1
    elif vol_20d < 12:
        signals["변동성"] = f"낮음 ({vol_20d:.1f}%)"
        bull_score += 1
    else:
        signals["변동성"] = f"보통 ({vol_20d:.1f}%)"

    # ── 5) VIX — 적응적 백분위 임계값 (가중치: 1) ──
    if vix_prices is not None:
        vix_prices = vix_prices.dropna()
    if vix_prices is not None and len(vix_prices) >= 5:
        vix_current = float(vix_prices.iloc[-1])
        # 적응적 임계값: 1년 VIX 분포 기반 백분위
        if len(vix_prices) >= 60:
            _vp = vix_prices.values.astype(float)
            vix_fear = float(np.percentile(_vp, 90))      # 상위 10% → 공포
            vix_caution = float(np.percentile(_vp, 75))    # 상위 25% → 경계
            vix_optimism = float(np.percentile(_vp, 25))   # 하위 25% → 낙관
        else:
            vix_fear, vix_caution, vix_optimism = 30.0, 20.0, 15.0  # fallback
        if vix_current > vix_fear:
            signals["VIX"] = f"공포 ({vix_current:.1f}, ≥P90:{vix_fear:.0f})"
            bull_score -= 2
        elif vix_current > vix_caution:
            signals["VIX"] = f"경계 ({vix_current:.1f}, ≥P75:{vix_caution:.0f})"
            bull_score -= 1
        elif vix_current < vix_optimism:
            signals["VIX"] = f"낙관 ({vix_current:.1f}, <P25:{vix_optimism:.0f})"
            bull_score += 1
        else:
            signals["VIX"] = f"보통 ({vix_current:.1f})"

    # ── 6) MDD 확인 — 고점 대비 하락폭 (가중치: 2) ──
    if len(benchmark_prices) >= 252:
        high_1y = float(benchmark_prices.iloc[-252:].max())
        dd_pct = (current / high_1y - 1) * 100 if abs(high_1y) > 1e-10 else 0.0
        if dd_pct < -20:
            signals["낙폭"] = f"약세장 ({dd_pct:+.1f}%)"
            bull_score -= 3
        elif dd_pct < -10:
            signals["낙폭"] = f"조정 ({dd_pct:+.1f}%)"
            bull_score -= 1
        else:
            signals["낙폭"] = f"양호 ({dd_pct:+.1f}%)"

    # ── 7) 매크로 시그널 (가중치: 2) ──
    if macro_signals:
        yc_signal = macro_signals.get("yield_curve_signal", "unknown")
        _yc_spread = macro_signals.get("yield_curve_spread") or 0
        _yc_spread = float(_yc_spread) if pd.notna(_yc_spread) else 0.0
        if yc_signal == "inverted":
            signals["수익률곡선"] = f"역전 ({_yc_spread:.2f}%)"
            bull_score -= 2
        elif yc_signal == "flat":
            signals["수익률곡선"] = f"평탄 ({_yc_spread:.2f}%)"
            bull_score -= 1
        elif yc_signal == "positive":
            signals["수익률곡선"] = f"정상 ({_yc_spread:.2f}%)"
            bull_score += 1

        macro_breadth = macro_signals.get("market_breadth_score") or 0
        macro_breadth = float(macro_breadth) if pd.notna(macro_breadth) else 0.0
        if abs(macro_breadth) > 0.3:
            signals["매크로종합"] = f"{macro_breadth:+.2f}"

    # ── 레짐 판정 (비대칭 임계값: bull≥3, bear≤-2 — 하락 조기 감지) ──
    if bull_score >= 3:
        regime = "bull"
        label = "상승장"
    elif bull_score <= -2:
        regime = "bear"
        label = "하락장"
    else:
        regime = "sideways"
        label = "횡보장"

    # 확신도: 점수의 절대값이 클수록 확신 (레짐별 실제 최대값 사용)
    # bull 최대 +10 (MA200+2, MA교차+1, 추세+2, 모멘텀+2, 변동성+1, VIX+1, 수익률곡선+1)
    # bear 최대 -15 (MA200-2, MA교차-1, 추세-2, 모멘텀-2, 변동성-1, VIX-2, MDD-3, 수익률곡선-2)
    if regime == "bull":
        max_possible = 10
    elif regime == "bear":
        max_possible = 15
    else:  # sideways: bull 분모(10) 사용
        max_possible = 10
    confidence = min(abs(bull_score) / max_possible, 1.0)

    signals["종합점수"] = f"{bull_score:+d}"

    logger.info("시장 레짐: %s (확신도 %.0f%%, 점수 %+d)", label, confidence * 100, bull_score)

    return MarketRegime(
        regime=regime,
        label=label,
        confidence=confidence,
        signals=signals,
        adjustments=REGIME_ADJUSTMENTS[regime],
    )


def fetch_vix(period: str = "1y") -> pd.Series | None:
    """VIX 데이터를 가져온다."""
    try:
        import yfinance as yf
        vix = yf.download("^VIX", period=period, auto_adjust=True, progress=False, timeout=30)["Close"]
        if isinstance(vix, pd.DataFrame):
            vix = vix.iloc[:, 0] if vix.shape[1] > 0 else pd.Series(dtype=float)
        return vix.dropna()
    except Exception as e:
        logger.warning("VIX 데이터 수집 실패: %s", e)
        return None
