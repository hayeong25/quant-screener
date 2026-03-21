"""보유 종목 평가 — 섹터 상대 펀더멘탈 + 기술적 + PnL 통합 모듈.

telegram, dashboard 모두 이 모듈을 단일 진입점으로 사용한다.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from .timing import compute_rsi, compute_macd_crossover, compute_bollinger

logger = logging.getLogger(__name__)

# ── 섹터/산업 벤치마크 (YAML에서 동적 로드) ──────────────────────────

_BENCHMARKS_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "benchmarks.yaml"
_DYNAMIC_PATH = Path(__file__).resolve().parent.parent.parent / "output" / "benchmarks_dynamic.json"

_DEFAULT_BENCH: dict = {"pe": 22, "roe": 0.14, "margin": 0.12, "de": 70, "rev_g": 0.07, "earn_g": 0.08}


def _load_benchmarks() -> tuple[dict[str, dict], dict[str, dict], dict]:
    """benchmarks.yaml + 동적 갱신 파일에서 벤치마크를 로드한다."""
    industry = {}
    sector = {}
    market = dict(_DEFAULT_BENCH)

    # 1) YAML 기본값
    if _BENCHMARKS_PATH.exists():
        try:
            with open(_BENCHMARKS_PATH, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            industry = cfg.get("industry", {})
            sector = cfg.get("sector", {})
            market.update(cfg.get("market_default", {}))
        except Exception as e:
            logger.warning("benchmarks.yaml 로드 실패: %s", e)

    # 2) 동적 갱신 파일 (유니버스 중앙값 기반, auto_screener에서 생성)
    if _DYNAMIC_PATH.exists():
        import json
        import time
        _age_days = (time.time() - _DYNAMIC_PATH.stat().st_mtime) / 86400
        if _age_days > 3:
            logger.warning("동적 벤치마크 파일이 %.0f일 전 기준 — 파이프라인 실행 필요", _age_days)
        try:
            with open(_DYNAMIC_PATH, encoding="utf-8") as f:
                dyn = json.load(f)
            # market 키 구조 지원: {"US": {...}, "KR": {...}} 또는 flat {"sector": ...}
            # 모든 시장의 데이터를 병합 (flat 구조와 market 키 구조 모두 지원)
            if "sector" in dyn:
                # 하위 호환: flat 구조
                for key, val in dyn.get("sector", {}).items():
                    sector[key] = val
                if "market_default" in dyn:
                    market.update(dyn["market_default"])
            else:
                # market 키 구조: 모든 시장의 섹터 벤치마크 병합
                for _mkt_data in dyn.values():
                    if isinstance(_mkt_data, dict):
                        for key, val in _mkt_data.get("sector", {}).items():
                            sector[key] = val
                        if "market_default" in _mkt_data:
                            market.update(_mkt_data["market_default"])
            logger.debug("동적 벤치마크 적용")
        except Exception as e:
            logger.warning("동적 벤치마크 파싱 실패, baseline 사용: %s", e)

    return industry, sector, market


INDUSTRY_BENCH, SECTOR_BENCH, MARKET_BENCH = _load_benchmarks()
try:
    _BENCHMARKS_LOAD_MTIME: float = _DYNAMIC_PATH.stat().st_mtime
except OSError:
    _BENCHMARKS_LOAD_MTIME: float = 0.0


def _refresh_benchmarks_if_stale() -> None:
    """동적 벤치마크 파일이 갱신된 경우 모듈 전역 벤치마크를 재로드한다.

    스케줄러 모드에서 파이프라인이 benchmarks_dynamic.json을 갱신한 후
    동일 프로세스 내 다음 실행 시 최신 벤치마크를 반영하기 위해 호출된다.
    """
    global INDUSTRY_BENCH, SECTOR_BENCH, MARKET_BENCH, _BENCHMARKS_LOAD_MTIME
    if not _DYNAMIC_PATH.exists():
        return
    try:
        current_mtime = _DYNAMIC_PATH.stat().st_mtime
        if current_mtime > _BENCHMARKS_LOAD_MTIME:
            INDUSTRY_BENCH, SECTOR_BENCH, MARKET_BENCH = _load_benchmarks()
            _BENCHMARKS_LOAD_MTIME = current_mtime
            logger.debug("동적 벤치마크 재로드 완료 (파일 갱신 감지)")
    except OSError as e:
        logger.debug("벤치마크 파일 갱신 체크 실패: %s", e)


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
    """composite_score + timing_score로 추천 수량 계산.

    composite_score를 선형 보간하여 55~70 구간에서 0~3점을 부여한다.
    이전 계단식(55→1, 60→2, 65→3) 대비 cliff-effect를 완화한다.
    예: 64.9 → 약 1.98점, 65.0 → 2.0점 (이전에는 2 vs 3으로 1점 급변).
    """
    # 선형 보간: 55 이하→0, 55~70→0~3, 70 이상→3
    if composite_score >= 70:
        s = 3.0
    elif composite_score >= 55:
        s = (composite_score - 55) / 15.0 * 3.0  # 55→0, 70→3
    else:
        s = 0.0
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
    # 스케줄러 모드에서 파이프라인이 동적 벤치마크를 갱신한 경우 재로드
    _refresh_benchmarks_if_stale()
    score = 0

    if ts is None or (hasattr(ts, '__len__') and len(ts) == 0):
        return score
    # pnl_pct NaN/inf 방어
    if not (pd.notna(pnl_pct) and abs(pnl_pct) < 1e6):
        pnl_pct = 0.0
    if fund_info is None:
        fund_info = {}

    # ── 1) 섹터 상대 펀더멘탈 ──
    industry = fund_info.get("industry", "")
    sector = fund_info.get("sector", "")
    bench = INDUSTRY_BENCH.get(industry) or SECTOR_BENCH.get(sector) or MARKET_BENCH

    pe = (fund_info.get("forwardPE") or fund_info.get("forwardPe")
          or fund_info.get("trailingPE") or fund_info.get("trailingPe"))
    if pe and pe > 0 and bench.get("pe", 0) > 0:
        ratio = pe / bench.get("pe", 0)
        if ratio < 0.65:
            score += 2
        elif ratio < 1.0:
            score += 1
        elif ratio > 1.5:
            score -= 1

    roe = fund_info.get("returnOnEquity")
    if pd.notna(roe) and bench.get("roe", 0) > 0:
        if roe < 0:
            score -= 1
        else:
            ratio = roe / bench.get("roe", 0)
            if ratio > 1.5:
                score += 2
            elif ratio > 1.0:
                score += 1
            elif ratio < 0.5:
                score -= 1

    margins = fund_info.get("operatingMargins")
    if pd.notna(margins) and bench.get("margin", 0) > 0:
        if margins < 0:
            score -= 1
        else:
            ratio = margins / bench.get("margin", 0)
            if ratio > 1.5:
                score += 1
            elif ratio < 0.5:
                score -= 1

    dte = fund_info.get("debtToEquity")
    if pd.notna(dte) and bench.get("de", 0) > 0:
        if dte < 0:
            # 음수 D/E = 자본잠식 (부채 > 자산) → 심각한 재무 위험
            score -= 2
        else:
            ratio = dte / bench.get("de", 0)
            if ratio < 0.6:
                score += 1
            elif ratio > 1.8:
                score -= 1

    rev_g = fund_info.get("revenueGrowth")
    if pd.notna(rev_g):
        diff = rev_g - bench.get("rev_g", 0)
        if diff > 0.10:
            score += 1
        elif diff < -0.10:
            score -= 1

    earn_g = fund_info.get("earningsGrowth")
    if pd.notna(earn_g):
        diff = earn_g - bench.get("earn_g", 0)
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
        recent_trend = (current / _base_5d - 1) * 100 if abs(_base_5d) > 1e-10 else 0.0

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

        # MACD 시그널
        if len(ts) >= 36:
            hist_now, hist_prev = compute_macd_crossover(ts)
            if hist_now > 0 and hist_prev <= 0:
                score += 1
            elif hist_now < 0 and hist_prev >= 0:
                score -= 1

        # 볼린저 밴드
        bb_upper, _, bb_lower = compute_bollinger(ts)
        if bb_lower > 0 and current <= bb_lower:
            score += 1
        elif bb_upper > 0 and current >= bb_upper:
            score -= 1

        # 3개월 고점 대비 하락폭 (ts가 3개월 이상이면 최근 63거래일만 사용)
        high_3m = float(ts.iloc[-63:].max())
        from_high = (current / high_3m - 1) * 100 if abs(high_3m) > 1e-10 else 0.0
        if from_high < -25:
            score -= 2
        elif from_high < -15:
            score -= 1

    # ── 3) 수익률 보정 (추가 매수 억제 기준: -5% 이하 손실) ──
    if pnl_pct <= -25:
        score -= 3
    elif pnl_pct <= -15:
        score -= 2
    elif pnl_pct <= -5:
        score -= 1  # 손절 구간: 추가 매수 억제
    elif pnl_pct < 0:
        score += 1  # 소폭 손실: 매수 기회
    elif pnl_pct > 10:
        score += 1

    return score


def assess_holding(
    ts: pd.Series, pnl_pct: float, fund_info: dict,
    stop_loss_pct: float = -6.0,
) -> tuple[str, str, str]:
    """보유 종목 평가 — 추가 매수 추천 + 손절 판단 + 추천 수량.

    Args:
        stop_loss_pct: 손절 기준 (%, 음수). settings.yaml sell_signals.stop_loss_pct와 연동.

    Returns:
        (추가 매수 추천, 손절 판단, 추천 수량)
    """
    score = compute_holding_score(ts, pnl_pct, fund_info)

    # 손절 기준 도달 시 추가 매수 veto (settings.yaml 기준과 일관성 유지)
    if pnl_pct <= stop_loss_pct:
        if score >= 1:
            return "추가 매수 보류", "손절 검토", "-"
        elif score >= -3:
            return "추가 매수 비추", "손절 검토", "-"
        return "추가 매수 비추", "손절 권장", "-"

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
