"""대안 데이터 수집 — 내부자 거래, 공매도, 어닝, 기관 보유, 매크로 시그널.

yfinance 무료 데이터 + Yahoo Finance 웹 스크래핑으로
기존 팩터 모델에 센티먼트/매크로 정보를 보충한다.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# yfinance rate limit 방어
_BATCH_SIZE = 40
_BATCH_DELAY = 0.5  # seconds (0.5s로 축소 — rate limit 재시도 로직이 방어)
_MAX_WORKERS = 4  # ThreadPoolExecutor 병렬 워커 수 (yfinance rate limit 방어)


def _safe_ticker_info(ticker_obj) -> dict:
    """yfinance Ticker.info를 안전하게 가져온다."""
    try:
        info = ticker_obj.info
        return info if isinstance(info, dict) else {}
    except Exception as e_info:
        logger.debug("ticker info 조회 실패: %s", e_info)
        return {}


# ─── 1) 내부자 거래 시그널 ──────────────────────────────────────────────

def fetch_insider_signals(tickers: list[str]) -> pd.DataFrame:
    """최근 3개월 내부자 순매수 비율을 계산한다.

    Returns:
        DataFrame(index=ticker, columns=[insider_net_buy_ratio])
        값: -1 (순매도) ~ +1 (순매수), 0=데이터 없음
    """
    if not tickers:
        return pd.DataFrame(columns=["insider_net_buy_ratio"])
    import yfinance as yf

    results = {}
    cutoff = datetime.now() - timedelta(days=90)

    for i in range(0, len(tickers), _BATCH_SIZE):
        batch = tickers[i:i + _BATCH_SIZE]
        for tk in batch:
            try:
                t = yf.Ticker(tk)
                txns = t.insider_transactions
                if txns is None or (isinstance(txns, pd.DataFrame) and txns.empty):
                    results[tk] = {"insider_net_buy_ratio": np.nan}
                    continue

                # 날짜 필터
                if "Start Date" in txns.columns:
                    txns["_date"] = pd.to_datetime(txns["Start Date"], errors="coerce")
                elif "startDate" in txns.columns:
                    txns["_date"] = pd.to_datetime(txns["startDate"], errors="coerce")
                else:
                    results[tk] = {"insider_net_buy_ratio": np.nan}
                    continue

                # tz-aware → tz-naive 변환 (cutoff은 datetime.now()로 tz-naive)
                if hasattr(txns["_date"].dt, "tz") and txns["_date"].dt.tz is not None:
                    txns["_date"] = txns["_date"].dt.tz_localize(None)

                recent = txns[txns["_date"] >= cutoff]
                if recent.empty:
                    results[tk] = {"insider_net_buy_ratio": np.nan}
                    continue

                # 거래 유형 판별
                text_col = None
                for c in ["Text", "Transaction", "transaction", "text"]:
                    if c in recent.columns:
                        text_col = c
                        break

                if text_col is None:
                    results[tk] = {"insider_net_buy_ratio": np.nan}
                    continue

                txn_text = recent[text_col].str.lower().fillna("")
                buys = txn_text.str.contains("purchase|buy|acquisition", regex=True).sum()
                sells = txn_text.str.contains("sale|sell|dispos", regex=True).sum()
                total = buys + sells
                ratio = (buys - sells) / total if total > 0 else 0.0
                results[tk] = {"insider_net_buy_ratio": round(float(ratio), 4)}

            except Exception as e:
                logger.debug("insider %s 실패: %s", tk, e)
                results[tk] = {"insider_net_buy_ratio": np.nan}

        if i + _BATCH_SIZE < len(tickers):
            time.sleep(_BATCH_DELAY)

    df = pd.DataFrame.from_dict(results, orient="index")
    logger.info("내부자 거래 시그널: %d/%d종목 수집", df["insider_net_buy_ratio"].notna().sum(), len(tickers))
    return df


# ─── 2) 공매도 비율 ──────────────────────────────────────────────────

def fetch_short_interest(tickers: list[str]) -> pd.DataFrame:
    """공매도 비율(Short % of Float)을 수집한다.

    Returns:
        DataFrame(index=ticker, columns=[short_pct_float])
    """
    if not tickers:
        return pd.DataFrame(columns=["short_pct_float"])
    import yfinance as yf

    results = {}
    for i in range(0, len(tickers), _BATCH_SIZE):
        batch = tickers[i:i + _BATCH_SIZE]
        for tk in batch:
            try:
                info = _safe_ticker_info(yf.Ticker(tk))
                spf = info.get("shortPercentOfFloat")
                if spf is not None:
                    results[tk] = {"short_pct_float": round(float(spf) * 100, 2)}
                else:
                    # fallback: shortRatio (days to cover)
                    sr = info.get("shortRatio")
                    results[tk] = {"short_pct_float": np.nan}
            except Exception as e:
                logger.debug("short interest %s 실패: %s", tk, e)
                results[tk] = {"short_pct_float": np.nan}

        if i + _BATCH_SIZE < len(tickers):
            time.sleep(_BATCH_DELAY)

    df = pd.DataFrame.from_dict(results, orient="index")
    logger.info("공매도 비율: %d/%d종목 수집", df["short_pct_float"].notna().sum(), len(tickers))
    return df


# ─── 3) 어닝 서프라이즈 + 실적 발표 근접도 ─────────────────────────────

def fetch_earnings_signals(tickers: list[str]) -> pd.DataFrame:
    """어닝 서프라이즈와 실적 발표 근접도를 수집한다.

    Returns:
        DataFrame(index=ticker, columns=[
            earnings_surprise_pct,  # 최근 어닝 서프라이즈 %
            earnings_proximity,     # 다음 실적까지 남은 일수 (음수=최근 발표됨)
        ])
    """
    if not tickers:
        return pd.DataFrame(columns=["earnings_surprise_pct", "earnings_proximity"])
    import yfinance as yf

    results = {}
    now = datetime.now()

    for i in range(0, len(tickers), _BATCH_SIZE):
        batch = tickers[i:i + _BATCH_SIZE]
        for tk in batch:
            row = {"earnings_surprise_pct": np.nan, "earnings_proximity": np.nan}
            try:
                t = yf.Ticker(tk)

                # 어닝 서프라이즈 (최근 분기)
                info = _safe_ticker_info(t)
                eq_growth = info.get("earningsQuarterlyGrowth")
                if eq_growth is not None:
                    row["earnings_surprise_pct"] = round(float(eq_growth) * 100, 2)

                # 실적 발표 근접도
                try:
                    cal = t.calendar
                    if isinstance(cal, dict):
                        ed = cal.get("Earnings Date")
                        if ed:
                            next_date = pd.Timestamp(ed[0]) if isinstance(ed, list) else pd.Timestamp(ed)
                            if next_date.tz is not None:
                                next_date = next_date.tz_localize(None)
                            delta = (next_date - pd.Timestamp(now)).days
                            row["earnings_proximity"] = delta
                    elif isinstance(cal, pd.DataFrame) and not cal.empty:
                        ed = cal.iloc[0, 0] if cal.shape[1] > 0 else None
                        if ed is not None:
                            _ed_ts = pd.Timestamp(ed)
                            if _ed_ts.tz is not None:
                                _ed_ts = _ed_ts.tz_localize(None)
                            delta = (_ed_ts - pd.Timestamp(now)).days
                            row["earnings_proximity"] = delta
                except Exception as e_inner:
                    logger.debug("earnings proximity %s 파싱 실패: %s", tk, e_inner)

            except Exception as e:
                logger.debug("earnings %s 실패: %s", tk, e)

            results[tk] = row

        if i + _BATCH_SIZE < len(tickers):
            time.sleep(_BATCH_DELAY)

    df = pd.DataFrame.from_dict(results, orient="index")
    logger.info("어닝 시그널: surprise %d건, proximity %d건",
                df["earnings_surprise_pct"].notna().sum(),
                df["earnings_proximity"].notna().sum())
    return df


# ─── 4) 기관 보유율 변화 ─────────────────────────────────────────────

def fetch_institutional_signals(tickers: list[str]) -> pd.DataFrame:
    """기관 보유율을 수집한다.

    Returns:
        DataFrame(index=ticker, columns=[institutional_pct])
    """
    if not tickers:
        return pd.DataFrame(columns=["institutional_pct"])
    import yfinance as yf

    results = {}
    for i in range(0, len(tickers), _BATCH_SIZE):
        batch = tickers[i:i + _BATCH_SIZE]
        for tk in batch:
            try:
                info = _safe_ticker_info(yf.Ticker(tk))
                inst_pct = info.get("heldPercentInstitutions")
                if inst_pct is not None:
                    results[tk] = {"institutional_pct": round(float(inst_pct) * 100, 2)}
                else:
                    results[tk] = {"institutional_pct": np.nan}
            except Exception as e:
                logger.debug("institutional %s 실패: %s", tk, e)
                results[tk] = {"institutional_pct": np.nan}

        if i + _BATCH_SIZE < len(tickers):
            time.sleep(_BATCH_DELAY)

    df = pd.DataFrame.from_dict(results, orient="index")
    logger.info("기관 보유율: %d/%d종목 수집", df["institutional_pct"].notna().sum(), len(tickers))
    return df


# ─── 5) 매크로 시그널 (수익률 곡선, VIX 추세) ──────────────────────────

def fetch_macro_signals() -> dict:
    """매크로 시그널을 수집한다.

    Returns:
        dict with keys:
            yield_curve_spread: 10Y-2Y 스프레드 (bp)
            yield_curve_signal: "positive" | "flat" | "inverted"
            vix_level: 현재 VIX
            vix_trend: "rising" | "falling" | "stable"
            vix_ma20: VIX 20일 이동평균
            market_breadth_score: -1 ~ +1 (종합 매크로 건전성)
    """
    import yfinance as yf

    result = {
        "yield_curve_spread": np.nan,
        "yield_curve_signal": "unknown",
        "vix_level": np.nan,
        "vix_trend": "unknown",
        "vix_ma20": np.nan,
        "market_breadth_score": 0.0,
    }

    macro_score = 0.0
    signals_count = 0

    # 수익률 곡선: 10Y(^TNX) - 2Y(^TYX 대신 2YY=F 또는 직접 계산)
    try:
        tnx = yf.download("^TNX", period="3mo", auto_adjust=True, progress=False, timeout=30)
        irx = yf.download("^IRX", period="3mo", auto_adjust=True, progress=False, timeout=30)

        if not tnx.empty and not irx.empty:
            tnx_close = tnx["Close"].iloc[:, 0] if isinstance(tnx["Close"], pd.DataFrame) and tnx["Close"].shape[1] > 0 else tnx["Close"]
            irx_close = irx["Close"].iloc[:, 0] if isinstance(irx["Close"], pd.DataFrame) and irx["Close"].shape[1] > 0 else irx["Close"]

            _tnx_valid = tnx_close.dropna()
            _irx_valid = irx_close.dropna()
            if _tnx_valid.empty or _irx_valid.empty:
                raise ValueError("수익률 곡선 데이터 부족 (TNX/IRX 전부 NaN)")
            y10 = float(_tnx_valid.iloc[-1])
            y3m = float(_irx_valid.iloc[-1])
            spread = y10 - y3m
            result["yield_curve_spread"] = round(spread, 2)

            if spread > 0.5:
                result["yield_curve_signal"] = "positive"
                macro_score += 1
            elif spread > -0.2:
                result["yield_curve_signal"] = "flat"
            else:
                result["yield_curve_signal"] = "inverted"
                macro_score -= 2  # 역전된 수익률 곡선은 강한 경고

            signals_count += 1
    except Exception as e:
        logger.warning("수익률 곡선 수집 실패: %s", e)

    # VIX
    try:
        vix = yf.download("^VIX", period="3mo", auto_adjust=True, progress=False, timeout=30)
        if not vix.empty:
            vix_close = vix["Close"].iloc[:, 0] if isinstance(vix["Close"], pd.DataFrame) and vix["Close"].shape[1] > 0 else vix["Close"]
            vix_close = vix_close.dropna()
            if vix_close.empty:
                raise ValueError("VIX 데이터 부족 (전부 NaN)")
            current_vix = float(vix_close.iloc[-1])
            result["vix_level"] = round(current_vix, 2)

            # VIX 20일 이동평균
            if len(vix_close) >= 20:
                ma20 = float(vix_close.iloc[-20:].mean())
                result["vix_ma20"] = round(ma20, 2)

                if current_vix > ma20 * 1.1:
                    result["vix_trend"] = "rising"
                    macro_score -= 1
                elif current_vix < ma20 * 0.9:
                    result["vix_trend"] = "falling"
                    macro_score += 1
                else:
                    result["vix_trend"] = "stable"

            # VIX 수준별 점수 — 적응적 백분위 임계값
            if len(vix_close) >= 60:
                _vvals = vix_close.values.astype(float)
                _vix_fear = float(np.percentile(_vvals, 90))
                _vix_caution = float(np.percentile(_vvals, 75))
                _vix_optimism = float(np.percentile(_vvals, 25))
            else:
                _vix_fear, _vix_caution, _vix_optimism = 30.0, 20.0, 15.0
            if current_vix > _vix_fear:
                macro_score -= 2
            elif current_vix > _vix_caution:
                macro_score -= 1
            elif current_vix < _vix_optimism:
                macro_score += 1

            signals_count += 1
    except Exception as e:
        logger.warning("VIX 수집 실패: %s", e)

    # 종합 매크로 점수 (-1 ~ +1)
    if signals_count > 0:
        # 최대 +2 (positive curve + low VIX), 최소 -5 (inverted + high VIX + rising)
        result["market_breadth_score"] = max(-1.0, min(1.0, macro_score / 3))

    # Fear & Greed Index (CNN)
    result["fear_greed_value"] = np.nan
    result["fear_greed_label"] = "unknown"
    try:
        import fear_and_greed as _fg
        fg = _fg.get()
        result["fear_greed_value"] = round(float(fg.value), 1)
        result["fear_greed_label"] = fg.description

        # 역발상: 극도의 공포 = 매수 기회, 극도의 탐욕 = 주의
        if fg.value < 25:
            macro_score += 1  # 극도의 공포 → 반전 매수 기회
            result["fear_greed_label"] = "extreme_fear"
        elif fg.value < 40:
            result["fear_greed_label"] = "fear"
        elif fg.value > 75:
            macro_score -= 1  # 극도의 탐욕 → 조정 위험
            result["fear_greed_label"] = "extreme_greed"
        elif fg.value > 60:
            result["fear_greed_label"] = "greed"
        else:
            result["fear_greed_label"] = "neutral"

        signals_count += 1
    except Exception as e:
        logger.debug("Fear & Greed Index 수집 실패: %s", e)

    # 종합 매크로 점수 재계산 (-1 ~ +1)
    if signals_count > 0:
        result["market_breadth_score"] = max(-1.0, min(1.0, macro_score / 3))

    logger.info("매크로 시그널: yield_curve=%s (%.2f), VIX=%.1f (%s), F&G=%.0f (%s), 종합=%.2f",
                result["yield_curve_signal"], result.get("yield_curve_spread", 0),
                result.get("vix_level", 0), result["vix_trend"],
                result.get("fear_greed_value", 0), result.get("fear_greed_label", "?"),
                result["market_breadth_score"])
    return result


# ─── 6) 통합 수집 (파이프라인용) — 1회 패스 최적화 ─────────────────────

def _fetch_single_ticker_signals(tk: str, cutoff: datetime, now: datetime) -> tuple[str, dict]:
    """단일 티커의 센티먼트 시그널을 수집한다 (ThreadPoolExecutor용)."""
    import yfinance as yf

    row = {
        "insider_net_buy_ratio": np.nan,
        "short_pct_float": np.nan,
        "earnings_surprise_pct": np.nan,
        "earnings_proximity": np.nan,
        "institutional_pct": np.nan,
    }
    try:
        t = yf.Ticker(tk)
        info = _safe_ticker_info(t)

        # ── 공매도 비율 ──
        spf = info.get("shortPercentOfFloat")
        if spf is not None:
            row["short_pct_float"] = round(float(spf) * 100, 2)

        # ── 기관 보유율 ──
        inst_pct = info.get("heldPercentInstitutions")
        if inst_pct is not None:
            row["institutional_pct"] = round(float(inst_pct) * 100, 2)

        # ── 어닝 서프라이즈 ──
        eq_growth = info.get("earningsQuarterlyGrowth")
        if eq_growth is not None:
            row["earnings_surprise_pct"] = round(float(eq_growth) * 100, 2)

        # ── 실적 발표 근접도 ──
        try:
            cal = t.calendar
            if isinstance(cal, dict):
                ed = cal.get("Earnings Date")
                if ed:
                    next_date = pd.Timestamp(ed[0]) if isinstance(ed, list) else pd.Timestamp(ed)
                    if next_date.tz is not None:
                        next_date = next_date.tz_localize(None)
                    row["earnings_proximity"] = (next_date - pd.Timestamp(now)).days
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                ed = cal.iloc[0, 0] if cal.shape[1] > 0 else None
                if ed is not None:
                    _ed_ts2 = pd.Timestamp(ed)
                    if _ed_ts2.tz is not None:
                        _ed_ts2 = _ed_ts2.tz_localize(None)
                    row["earnings_proximity"] = (_ed_ts2 - pd.Timestamp(now)).days
        except Exception as e_prox:
            logger.debug("earnings proximity %s 파싱 실패: %s", tk, e_prox)

        # ── 내부자 거래 ──
        try:
            txns = t.insider_transactions
            if txns is not None and isinstance(txns, pd.DataFrame) and not txns.empty:
                date_col = None
                for c in ["Start Date", "startDate"]:
                    if c in txns.columns:
                        date_col = c
                        break
                if date_col:
                    txns["_date"] = pd.to_datetime(txns[date_col], errors="coerce")
                    if hasattr(txns["_date"].dt, "tz") and txns["_date"].dt.tz is not None:
                        txns["_date"] = txns["_date"].dt.tz_localize(None)
                    recent = txns[txns["_date"] >= cutoff]
                    if not recent.empty:
                        text_col = None
                        for c in ["Text", "Transaction", "transaction", "text"]:
                            if c in recent.columns:
                                text_col = c
                                break
                        if text_col:
                            txn_text = recent[text_col].str.lower().fillna("")
                            buys = txn_text.str.contains("purchase|buy|acquisition", regex=True).sum()
                            sells = txn_text.str.contains("sale|sell|dispos", regex=True).sum()
                            total = buys + sells
                            if total > 0:
                                row["insider_net_buy_ratio"] = round(float((buys - sells) / total), 4)
                            else:
                                row["insider_net_buy_ratio"] = 0.0
        except Exception as e_ins:
            logger.debug("insider transactions %s 파싱 실패: %s", tk, e_ins)

    except Exception as e:
        logger.debug("alt signals %s 실패: %s", tk, e)

    return tk, row


def _fetch_all_signals_single_pass(tickers: list[str]) -> pd.DataFrame:
    """모든 센티먼트 시그널을 티커당 1회 Ticker 객체로 통합 수집한다.

    ThreadPoolExecutor로 배치 내 병렬 수집 → 대폭 속도 개선.
    """
    _COLS = ["insider_net_buy_ratio", "short_pct_float", "earnings_surprise_pct",
             "earnings_proximity", "institutional_pct"]
    if not tickers:
        return pd.DataFrame(columns=_COLS)
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = {}
    cutoff = datetime.now() - timedelta(days=90)
    now = datetime.now()

    for i in range(0, len(tickers), _BATCH_SIZE):
        batch = tickers[i:i + _BATCH_SIZE]
        with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as executor:
            futures = {
                executor.submit(_fetch_single_ticker_signals, tk, cutoff, now): tk
                for tk in batch
            }
            for future in as_completed(futures):
                try:
                    tk, row = future.result()
                    results[tk] = row
                except Exception as e:
                    tk = futures[future]
                    logger.debug("alt signals %s 실패: %s", tk, e)
                    results[tk] = {
                        "insider_net_buy_ratio": np.nan,
                        "short_pct_float": np.nan,
                        "earnings_surprise_pct": np.nan,
                        "earnings_proximity": np.nan,
                        "institutional_pct": np.nan,
                    }

        if i + _BATCH_SIZE < len(tickers):
            time.sleep(_BATCH_DELAY)

    df = pd.DataFrame.from_dict(results, orient="index")
    logger.info("통합 센티먼트 수집: insider %d, short %d, earnings %d, institutional %d / %d종목",
                df["insider_net_buy_ratio"].notna().sum(),
                df["short_pct_float"].notna().sum(),
                df["earnings_surprise_pct"].notna().sum(),
                df["institutional_pct"].notna().sum(),
                len(tickers))
    return df


def fetch_all_alternative_data(
    tickers: list[str],
    market: str = "US",
) -> tuple[pd.DataFrame, dict]:
    """모든 대안 데이터를 수집하여 반환한다.

    Args:
        tickers: 종목 리스트
        market: "US" or "KR"

    Returns:
        (alt_factors_df, macro_signals)
        - alt_factors_df: DataFrame(index=ticker) with sentiment factor columns
        - macro_signals: dict with macro indicator values
    """
    logger.info("=== 대안 데이터 수집 시작 (%d종목, 통합 1-패스) ===", len(tickers))
    start = time.time()

    # KR 종목은 yfinance 대안 데이터가 제한적 → 스킵
    if market == "KR":
        logger.info("KR 시장: 대안 데이터 수집 스킵 (yfinance 제한)")
        return pd.DataFrame(index=tickers), {}

    # 통합 1-패스: 티커당 Ticker 객체 1회만 생성 (기존 4회 → 1회)
    try:
        alt_df = _fetch_all_signals_single_pass(tickers)
        alt_df = alt_df.reindex(tickers)
    except Exception as e:
        logger.warning("통합 센티먼트 수집 실패: %s", e)
        alt_df = pd.DataFrame(index=tickers)

    # 매크로 시그널
    macro = {}
    try:
        macro = fetch_macro_signals()
    except Exception as e:
        logger.warning("매크로 시그널 수집 실패: %s", e)

    elapsed = time.time() - start
    logger.info("=== 대안 데이터 수집 완료: %.1f분 소요 ===", elapsed / 60)

    return alt_df, macro
