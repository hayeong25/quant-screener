"""Quant Screener CLI — 전체 파이프라인을 실행한다.

흐름: 미국 주식 전체 유니버스 → 가격/재무 데이터 수집 → 팩터 계산 → 스코어링 → 포트폴리오 구성
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Windows 콘솔 UTF-8 출력 설정 (pythonw.exe 에서는 stdout/stderr=None)
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr is not None:
        sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

# 프로젝트 루트를 Python 경로에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.factors.registry import FactorRegistry
from src.factors.value import ValueFactors
from src.portfolio.constructor import PortfolioConstructor
from src.scoring.composite import CompositeScorer

logger = logging.getLogger(__name__)

# ── universe.yaml 파일 레벨 캐시 (calculate_factors 내 중복 I/O 방지) ──
_universe_yaml_cache: dict[str, dict] = {}


def _load_universe_yaml(path: str | Path) -> dict:
    """universe.yaml을 캐시하여 반환 (동일 프로세스 내 중복 읽기 방지)."""
    key = str(path)
    if key not in _universe_yaml_cache:
        try:
            with open(key, encoding="utf-8") as _f:
                _universe_yaml_cache[key] = yaml.safe_load(_f) or {}
        except Exception as e:
            logger.debug("universe.yaml 로드 실패 (기본값 사용): %s", e)
            _universe_yaml_cache[key] = {}
    return _universe_yaml_cache[key]


# =========================================================================
# 1. 유니버스 수집
# =========================================================================
def _fetch_wiki_table(url: str, symbol_col: str, name_col: str) -> pd.DataFrame:
    """Wikipedia 테이블에서 티커/기업명을 가져오는 헬퍼."""
    import io
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8")
    tables = pd.read_html(io.StringIO(html))

    _sym_names = {symbol_col.lower(), "symbol", "ticker", "ticker symbol"}
    _nm_names = {name_col.lower(), "security", "company", "company name", "name"}

    # 모든 테이블을 순회하여 티커/기업명 컬럼이 있는 테이블을 찾는다.
    # NASDAQ-100 등 일부 페이지는 Table[0]이 차트 범례이므로 Table[0] 고정 불가.
    best_df = None
    best_len = 0
    for tbl in tables:
        sc, nc = None, None
        for c in tbl.columns:
            cl = str(c).lower().strip()
            if cl in _sym_names:
                sc = c
            if cl in _nm_names:
                nc = c
        if sc is not None and nc is not None:
            candidate = tbl[[sc, nc]].copy()
            candidate.columns = ["symbol", "name"]
            candidate["symbol"] = candidate["symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
            valid = candidate["symbol"].str.match(r"^[A-Z][A-Z0-9\-]{0,5}$")
            candidate = candidate[valid].reset_index(drop=True)
            if len(candidate) > best_len:
                best_df = candidate
                best_len = len(candidate)

    if best_df is not None and best_len > 0:
        return best_df

    # fallback: 첫 번째 테이블에서 컬럼 위치 기반 추출
    df = tables[0]
    sym_c = df.columns[0]
    nm_c = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    result = df[[sym_c, nm_c]].copy()
    result.columns = ["symbol", "name"]
    result["symbol"] = result["symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    valid_mask = result["symbol"].str.match(r"^[A-Z][A-Z0-9\-]{0,5}$")
    result = result[valid_mask].reset_index(drop=True)
    return result


def fetch_universe() -> tuple[list[str], dict[str, str]]:
    """미국 주식 전체 유니버스를 수집한다.

    S&P 500 + S&P 400 MidCap + S&P 600 SmallCap + NASDAQ-100 을 합쳐
    약 1,500+ 종목의 포괄적 유니버스를 구성한다.
    한국인 투자자가 구매할 수 있는 NYSE/NASDAQ/AMEX 상장 종목을 모두 포함한다.
    """
    logger.info("미국 주식 전체 유니버스 수집 중 (S&P 1500 + NASDAQ-100)...")

    all_stocks = pd.DataFrame(columns=["symbol", "name"])

    sources = [
        ("S&P 500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "symbol", "security"),
        ("S&P 400 MidCap", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", "symbol", "security"),
        ("S&P 600 SmallCap", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies", "symbol", "security"),
        ("NASDAQ-100", "https://en.wikipedia.org/wiki/Nasdaq-100", "ticker", "company"),
    ]

    for label, url, sym_col, nm_col in sources:
        try:
            df = _fetch_wiki_table(url, sym_col, nm_col)
            all_stocks = pd.concat([all_stocks, df], ignore_index=True)
            logger.info("  %s: %d종목 수집", label, len(df))
        except Exception as e:
            logger.warning("  %s 수집 실패 (건너뜀): %s", label, e)

    # 중복 제거 (첫 번째 등장한 이름 유지)
    all_stocks = all_stocks.drop_duplicates(subset="symbol", keep="first")

    tickers = all_stocks["symbol"].tolist()
    name_map = dict(zip(all_stocks["symbol"], all_stocks["name"], strict=False))

    if not tickers:
        raise RuntimeError("유니버스 0종목 — Wikipedia 테이블 구조 변경 또는 네트워크 오류 확인 필요")

    logger.info("전체 유니버스: %d개 종목 (중복 제거 후)", len(tickers))
    return tickers, name_map


# =========================================================================
# 2. 가격 데이터 수집
# =========================================================================
def fetch_prices(tickers: list[str], period: str = "2y") -> tuple[pd.DataFrame, pd.DataFrame]:
    """yfinance로 전 종목 일별 종가 및 거래량을 일괄 다운로드한다."""
    logger.info("가격 데이터 다운로드 (기간: %s)...", period)
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False, timeout=30)
    if data.empty:
        logger.error("가격 데이터 수집 실패: 빈 결과 반환 (rate limit 또는 네트워크 오류)")
        return pd.DataFrame(columns=tickers), pd.DataFrame(columns=tickers)
    close = data["Close"]
    volume = data["Volume"]
    # 단일 ticker → Series 반환 시 DataFrame으로 변환
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    if isinstance(volume, pd.Series):
        volume = volume.to_frame(name=tickers[0])
    logger.info("가격 데이터: %d일 × %d종목", *close.shape)
    return close, volume


# =========================================================================
# 3. 재무 데이터 수집 (yfinance info 일괄 조회)
# =========================================================================
def fetch_fundamentals(tickers: list[str]) -> pd.DataFrame:
    """yfinance Ticker.info + 재무제표에서 핵심 재무 지표를 수집한다.

    info: 단일 스냅샷 지표 (PE, PB, margins 등)
    income_stmt: EBIT, Tax Provision, Total Revenue (ROIC, 3Y CAGR 계산용)
    balance_sheet: Invested Capital (ROIC 계산용)
    """
    fields = [
        "trailingPE", "priceToBook", "enterpriseToEbitda",
        "freeCashflow", "marketCap", "totalDebt", "totalCash",
        "ebitda", "trailingEps",
        "returnOnEquity", "returnOnAssets", "grossMargins",
        "debtToEquity", "operatingCashflow",
        "revenueGrowth", "earningsGrowth",
        "totalRevenue", "grossProfits", "netIncomeToCommon",
        "sharesOutstanding", "currentRatio",
        "sector",
        "beta",
        "averageVolume",
        "quoteType",
        "priceToSalesTrailing12Months",
        "operatingMargins",
        "interestExpense",
        "pegRatio", "trailingPegRatio",
        "targetMeanPrice",
        "recommendationMean",
        "currentPrice",
    ]

    records = []
    total = len(tickers)
    rate_limited_tickers: list[str] = []

    logger.info("재무 데이터 수집 시작: %d개 종목", total)

    def _fetch_single_fundamental(tk_obj, symbol: str, fields: list[str]) -> dict | None:
        """단일 티커의 재무 데이터를 수집한다 (ThreadPoolExecutor용)."""
        info = tk_obj.info or {}
        row = {"ticker": symbol}
        for f in fields:
            row[f] = info.get(f)
        row = _extract_financial_statements(tk_obj, row)
        return row

    # 배치 처리: yfinance Tickers 객체 + ThreadPoolExecutor 병렬 수집
    from concurrent.futures import ThreadPoolExecutor, as_completed

    batch_size = 150
    _max_workers = 3  # yfinance rate limit 방어: 동시 요청 3개로 제한
    for i in range(0, total, batch_size):
        batch = tickers[i : i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size
        logger.info("  배치 %d/%d (%d종목, 병렬 %d워커)...", batch_num, total_batches, len(batch), _max_workers)

        ticker_objs = yf.Tickers(" ".join(batch))

        with ThreadPoolExecutor(max_workers=_max_workers) as executor:
            futures = {}
            for symbol in batch:
                try:
                    tk_obj = ticker_objs.tickers[symbol]
                    futures[executor.submit(_fetch_single_fundamental, tk_obj, symbol, fields)] = symbol
                except Exception as e:
                    err_str = str(e)
                    if ("Rate" in err_str or "Too Many" in err_str or "rate" in err_str
                            or "NoneType" in err_str):
                        rate_limited_tickers.append(symbol)
                    else:
                        logger.warning("  %s 건너뜀: %s", symbol, e)

            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    row = future.result()
                    if row is not None:
                        records.append(row)
                except Exception as e:
                    err_str = str(e)
                    # NoneType iterable = yfinance rate limit (info returns None)
                    if ("Rate" in err_str or "Too Many" in err_str or "rate" in err_str
                            or "NoneType" in err_str):
                        rate_limited_tickers.append(symbol)
                    else:
                        logger.warning("  %s 건너뜀: %s", symbol, e)

        time.sleep(0.3)  # rate limit 방지 (1.0s → 0.3s, 재시도 로직이 방어)

    # rate limit된 티커가 있으면 대기 후 재시도 (최대 3회)
    if rate_limited_tickers:
        logger.warning("rate limit된 티커 %d개 감지 — 대기 후 재시도", len(rate_limited_tickers))
        for retry in range(3):
            time.sleep(90)  # 90초 대기
            try:
                _test = yf.Ticker("AAPL").info
                if not (_test and _test.get("symbol")):
                    logger.info("rate limit 아직 유지 중... (재시도 %d/3)", retry + 1)
                    continue
            except Exception as e_probe:
                logger.info("rate limit 아직 유지 중... (재시도 %d/3, %s)", retry + 1, e_probe)
                continue

            logger.info("rate limit 해제 확인 — %d개 티커 재시도 (시도 %d/3)", len(rate_limited_tickers), retry + 1)
            still_limited: list[str] = []
            for ri in range(0, len(rate_limited_tickers), batch_size):
                rbatch = rate_limited_tickers[ri : ri + batch_size]
                rticker_objs = yf.Tickers(" ".join(rbatch))
                for symbol in rbatch:
                    try:
                        tk_obj = rticker_objs.tickers[symbol]
                        info = tk_obj.info or {}
                        row = {"ticker": symbol}
                        for f in fields:
                            row[f] = info.get(f)
                        row = _extract_financial_statements(tk_obj, row)
                        records.append(row)
                    except Exception as e:
                        err_str = str(e)
                        if "Rate" in err_str or "Too Many" in err_str or "rate" in err_str:
                            still_limited.append(symbol)
                        else:
                            logger.warning("  %s 건너뜀: %s", symbol, e)
                time.sleep(1.0)
            rate_limited_tickers = still_limited
            if not rate_limited_tickers:
                break
        if rate_limited_tickers:
            logger.warning("rate limit 재시도 후에도 %d개 티커 수집 실패", len(rate_limited_tickers))

    if not records:
        logger.error("재무 데이터 수집 실패: 모든 종목에서 데이터를 가져오지 못함 (yfinance rate limit 가능)")
        # 빈 DataFrame이라도 최소 컬럼 구조를 갖추어 반환
        df = pd.DataFrame(columns=["ticker"] + fields).set_index("ticker")
        return df

    df = pd.DataFrame(records).set_index("ticker")
    coverage = len(df) / max(len(tickers), 1)
    logger.info("재무 데이터 수집 완료: %d/%d종목 (%.0f%%)", len(df), len(tickers), coverage * 100)
    if coverage < 0.3:
        logger.error("재무 데이터 수집률 %.0f%% — 심각한 데이터 부재, 결과 신뢰도 부족", coverage * 100)
    return df


def _extract_financial_statements(tk_obj, row: dict) -> dict:
    """개별 Ticker 객체에서 ROIC·3Y CAGR에 필요한 재무제표 데이터를 추출한다.

    추출 항목:
      - fs_ebit: 최신 연도 EBIT (Operating Income)
      - fs_tax_provision: 최신 연도 법인세
      - fs_invested_capital: 최신 연도 투하자본
      - fs_revenue_latest: 최신 연도 매출
      - fs_revenue_3y_ago: 3년 전 매출 (CAGR 계산용)
      - fs_stockholders_equity: 최신 연도 자기자본 (fallback ROIC용)
      - fs_total_debt: 최신 연도 총부채 (fallback ROIC용)
    """
    # 기본값 (NaN)
    fs_fields = [
        "fs_ebit", "fs_tax_provision", "fs_invested_capital",
        "fs_revenue_latest", "fs_revenue_3y_ago", "fs_cagr_years",
        "fs_stockholders_equity", "fs_total_debt",
    ]
    for f in fs_fields:
        row[f] = None

    try:
        inc = tk_obj.income_stmt
        if inc is not None and not inc.empty:
            # 최신 연도 (첫 번째 컬럼)
            if "EBIT" in inc.index:
                row["fs_ebit"] = _safe_float(inc.loc["EBIT"].iloc[0])
            elif "Operating Income" in inc.index:
                row["fs_ebit"] = _safe_float(inc.loc["Operating Income"].iloc[0])

            if "Tax Provision" in inc.index:
                row["fs_tax_provision"] = _safe_float(inc.loc["Tax Provision"].iloc[0])

            if "Total Revenue" in inc.index:
                rev_series = inc.loc["Total Revenue"].dropna()
                if len(rev_series) >= 1:
                    row["fs_revenue_latest"] = _safe_float(rev_series.iloc[0])
                # 3년 전 매출: 최소 2개 연도가 있어야 CAGR 계산 가능
                if len(rev_series) >= 2:
                    _oldest_idx = min(len(rev_series) - 1, 3)  # 최대 3년 전
                    row["fs_revenue_3y_ago"] = _safe_float(rev_series.iloc[_oldest_idx])
                    # 실제 연도 차이 계산 (dropna로 비연속 연도 방어)
                    try:
                        _latest_date = pd.Timestamp(rev_series.index[0])
                        _oldest_date = pd.Timestamp(rev_series.index[_oldest_idx])
                        row["fs_cagr_years"] = max((_latest_date - _oldest_date).days / 365.25, 1.0)
                    except Exception as e_date:
                        logger.debug("CAGR 연도 계산 fallback: %s", e_date)
                        row["fs_cagr_years"] = float(_oldest_idx)
    except Exception as e:
        logger.debug("income_stmt 추출 실패: %s", e)

    try:
        bs = tk_obj.balance_sheet
        if bs is not None and not bs.empty:
            # Invested Capital (yfinance가 직접 제공하는 경우)
            if "Invested Capital" in bs.index:
                row["fs_invested_capital"] = _safe_float(bs.loc["Invested Capital"].iloc[0])

            # Fallback: Stockholders Equity + Total Debt
            if "Stockholders Equity" in bs.index:
                row["fs_stockholders_equity"] = _safe_float(bs.loc["Stockholders Equity"].iloc[0])
            if "Total Debt" in bs.index:
                row["fs_total_debt"] = _safe_float(bs.loc["Total Debt"].iloc[0])

            # Invested Capital fallback 계산
            if row["fs_invested_capital"] is None:
                equity = row.get("fs_stockholders_equity")
                debt = row.get("fs_total_debt")
                if equity is not None and debt is not None:
                    row["fs_invested_capital"] = equity + debt
    except Exception as e:
        logger.debug("balance_sheet 추출 실패: %s", e)

    return row


def _safe_float(val) -> float | None:
    """NaN/None/inf-safe 변환."""
    if val is None:
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (ValueError, TypeError):
        return None


# =========================================================================
# 3-1. 한국 종목 밸류에이션 보완 (yfinance batch)
# =========================================================================
def _fill_kr_valuation(
    factor_df: pd.DataFrame,
    kr_tickers: list[str],
    fundamentals: pd.DataFrame,
) -> None:
    """yfinance에서 누락된 한국 종목의 PER/PBR을 보완한다.

    PE 보완 순서:
      1차: yfinance forwardPE
      2차: trailingEps + currentPrice로 직접 계산
    PB 보완 순서:
      1차: yfinance bookValue + currentPrice
      2차: balance_sheet equity / sharesOutstanding으로 BV/share 계산
    """
    valid_kr = [tk for tk in kr_tickers if tk in factor_df.index]
    if not valid_kr:
        return

    need_pe = factor_df.loc[valid_kr, "pe_ratio"].isna()
    need_pb = factor_df.loc[valid_kr, "pb_ratio"].isna()

    if not need_pe.any() and not need_pb.any():
        return

    logger.info("KR 밸류에이션 보완 중: PE %d건, PB %d건 누락...", need_pe.sum(), need_pb.sum())

    filled_pe = 0
    filled_pb = 0
    batch_size = 150
    _consecutive_empty = 0  # rate limit 감지용
    for i in range(0, len(valid_kr), batch_size):
        batch = valid_kr[i:i + batch_size]

        # rate limit 대기: 연속 빈 응답 시 1분 간격 재시도 (최대 30분)
        _batch_skipped = False
        _max_retries = 30
        while True:
            ticker_objs = yf.Tickers(" ".join(batch))
            _batch_ok = False
            for _tk in batch[:3]:  # 앞 3종목으로 응답 확인
                try:
                    _info = ticker_objs.tickers[_tk].info
                    if _info and _info.get("symbol"):
                        _batch_ok = True
                        break
                except Exception as e:
                    logger.debug("KR 밸류에이션 프로브 실패 (%s): %s", _tk, e)
            if _batch_ok:
                _consecutive_empty = 0
                break
            _consecutive_empty += 1
            if _consecutive_empty >= _max_retries:
                logger.error("KR 밸류에이션 rate limit 최대 재시도 초과 (%d분) — 배치 건너뜀", _consecutive_empty)
                _batch_skipped = True
                break
            logger.warning("KR 밸류에이션 배치 빈 응답 — rate limit 대기 (%d분 경과)", _consecutive_empty)
            time.sleep(60)

        if _batch_skipped:
            _consecutive_empty = 0  # 다음 배치에 재시도 기회 부여
            continue

        for tk in batch:
            try:
                info = ticker_objs.tickers[tk].info or {}
            except Exception as e:
                logger.debug("KR 밸류에이션 %s info 조회 실패: %s", tk, e)
                info = {}

            price = info.get("currentPrice") or info.get("regularMarketPrice")

            try:
                # --- PE 보완 ---
                if pd.isna(factor_df.loc[tk, "pe_ratio"]):
                    # 1차: forwardPE
                    fwd_pe = info.get("forwardPE")
                    if fwd_pe and fwd_pe > 0:
                        factor_df.loc[tk, "pe_ratio"] = float(fwd_pe)
                        filled_pe += 1
                    # 2차: trailingEps + currentPrice
                    elif price and price > 0:
                        eps = info.get("trailingEps")
                        if eps and eps > 0:
                            factor_df.loc[tk, "pe_ratio"] = float(price / eps)
                            filled_pe += 1

                # --- PB 보완 ---
                if pd.isna(factor_df.loc[tk, "pb_ratio"]):
                    # 1차: bookValue + currentPrice (yfinance 직접)
                    bv = info.get("bookValue")
                    if bv and bv > 0 and price and price > 0:
                        factor_df.loc[tk, "pb_ratio"] = float(price / bv)
                        filled_pb += 1
                    # 2차: balance_sheet equity / sharesOutstanding
                    elif price and price > 0 and tk in fundamentals.index:
                        equity = fundamentals.loc[tk, "fs_stockholders_equity"] if "fs_stockholders_equity" in fundamentals.columns else None
                        shares = fundamentals.loc[tk, "sharesOutstanding"] if "sharesOutstanding" in fundamentals.columns else None
                        if pd.notna(equity) and pd.notna(shares) and equity > 0 and shares > 0:
                            bv_per_share = float(equity) / float(shares)
                            factor_df.loc[tk, "pb_ratio"] = float(price / bv_per_share)
                            filled_pb += 1
            except (TypeError, ValueError) as _val_err:
                logger.debug("KR 밸류에이션 %s 변환 오류: %s", tk, _val_err)

        time.sleep(1.0)

    logger.info("KR 밸류에이션 보완 완료: PE %d건, PB %d건 채움", filled_pe, filled_pb)


# =========================================================================
# 4. 팩터 계산
# =========================================================================
def calculate_factors(
    fundamentals: pd.DataFrame,
    close_prices: pd.DataFrame,
    benchmark_close: pd.Series,
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """수집된 데이터로부터 전체 팩터를 계산한다."""
    logger.info("팩터 계산 시작...")
    tickers = fundamentals.index.tolist()
    factor_df = pd.DataFrame(index=tickers)

    # --- 가치 팩터 ---
    factor_df["pe_ratio"] = fundamentals["trailingPE"]
    factor_df["pb_ratio"] = fundamentals["priceToBook"]
    factor_df["ev_to_ebitda"] = fundamentals["enterpriseToEbitda"]
    factor_df["price_to_sales"] = fundamentals.get("priceToSalesTrailing12Months")

    # 한국 종목: yfinance에서 PE/PBR 누락 시 FinanceDataReader로 보완
    kr_tickers = [t for t in tickers if t.endswith(".KS") or t.endswith(".KQ")]
    if kr_tickers:
        _fill_kr_valuation(factor_df, kr_tickers, fundamentals)

    mcap = fundamentals["marketCap"]
    fcf = fundamentals["freeCashflow"]
    factor_df["fcf_yield"] = ValueFactors.fcf_yield(fcf, mcap)

    # --- 모멘텀 팩터 (벡터화) ---
    # 유효 컬럼: 재무 데이터와 가격 데이터 모두 있는 종목, 최소 253일 이상
    _price_cols = [t for t in tickers if t in close_prices.columns]
    _cp = close_prices[_price_cols]  # view, no copy
    # 각 컬럼의 유효 데이터 수 (NaN 제외)
    _valid_count = _cp.count()
    _long_enough = _valid_count[_valid_count >= 253].index.tolist()
    _cp_long = _cp[_long_enough]  # 충분한 이력이 있는 종목만

    if not _cp_long.empty:
        # 12-1 모멘텀: shift(252) / shift(21) - 1 (전 컬럼 동시 계산)
        _past_252 = _cp_long.shift(252).replace(0, np.nan)
        _recent_21 = _cp_long.shift(21)
        _mom_12_1 = (_recent_21 / _past_252 - 1) * 100
        factor_df.loc[_long_enough, "price_momentum_12_1"] = _mom_12_1.iloc[-1]

        # 6-1 모멘텀: shift(126) / shift(21) - 1
        _past_126 = _cp_long.shift(126).replace(0, np.nan)
        _mom_6_1 = (_recent_21 / _past_126 - 1) * 100
        factor_df.loc[_long_enough, "price_momentum_6_1"] = _mom_6_1.iloc[-1]

        # 모멘텀 가속도: 최근 1개월 모멘텀 - 이전 1개월 모멘텀
        # 양수 = 모멘텀 가속 (상승세 강화), 음수 = 모멘텀 감속 (상승세 약화)
        _mom_ok = [t for t in _long_enough if _cp_long[t].count() >= 63]
        if _mom_ok:
            _cp_mom = _cp_long[_mom_ok]
            _ret_recent = (_cp_mom.iloc[-1] / _cp_mom.iloc[-21].replace(0, np.nan) - 1) * 100
            _ret_prev = (_cp_mom.iloc[-21] / _cp_mom.iloc[-42].replace(0, np.nan) - 1) * 100
            factor_df.loc[_mom_ok, "momentum_acceleration"] = _ret_recent - _ret_prev

        # RSI (전 컬럼 동시 계산)
        _delta = _cp_long.diff()
        _gain = _delta.clip(lower=0)
        _loss = (-_delta).clip(lower=0)
        _period = 14
        _avg_gain = _gain.ewm(com=_period - 1, min_periods=_period).mean()
        _avg_loss = _loss.ewm(com=_period - 1, min_periods=_period).mean()
        _rs = _avg_gain / _avg_loss.replace(0, np.nan)
        _rsi_df = 100 - (100 / (1 + _rs))
        _both_zero = (_avg_gain == 0) & (_avg_loss == 0)
        _rsi_df = _rsi_df.fillna(100)
        _rsi_df[_both_zero] = 50.0
        factor_df.loc[_long_enough, "rsi_14"] = _rsi_df.iloc[-1]

        # MA20 대비 거리 (%, 벡터화) — ML 피처 + 타이밍 분석용
        _ma20_ok = [t for t in _long_enough if _cp_long[t].count() >= 20]
        if _ma20_ok:
            _cp_ma20 = _cp_long[_ma20_ok]
            _ma20_vals = _cp_ma20.rolling(20).mean()
            _ma20_dist = ((_cp_ma20 - _ma20_vals) / _ma20_vals.replace(0, np.nan)) * 100
            factor_df.loc[_ma20_ok, "ma20_distance_pct"] = _ma20_dist.iloc[-1]

        # ADX (추세 강도) — 벡터화 계산
        _adx_ok = [t for t in _long_enough if _cp_long[t].count() >= 42]
        if _adx_ok:
            _cp_adx = _cp_long[_adx_ok]
            _adx_diff = _cp_adx.diff().abs()
            _adx_up = _cp_adx.diff()
            _adx_down = -_cp_adx.diff()
            _plus_dm = _adx_up.where(_adx_up > 0, 0.0).where(_adx_up > _adx_down, 0.0)
            _minus_dm = _adx_down.where(_adx_down > 0, 0.0).where(_adx_down > _adx_up, 0.0)
            _tr_sm = _adx_diff.ewm(com=13, min_periods=14).mean()
            _plus_di = (_plus_dm.ewm(com=13, min_periods=14).mean() / _tr_sm.replace(0, np.nan)) * 100
            _minus_di = (_minus_dm.ewm(com=13, min_periods=14).mean() / _tr_sm.replace(0, np.nan)) * 100
            _dx = ((_plus_di - _minus_di).abs() / (_plus_di + _minus_di).replace(0, np.nan)) * 100
            _adx_vals = _dx.ewm(com=13, min_periods=14).mean()
            factor_df.loc[_adx_ok, "adx_14"] = _adx_vals.iloc[-1]

        # 볼린저 밴드 폭 (변동성 압축/확장 감지 — ML 피처)
        _bb_ok = [t for t in _long_enough if _cp_long[t].count() >= 20]
        if _bb_ok:
            _cp_bb = _cp_long[_bb_ok]
            _bb_mid = _cp_bb.rolling(20).mean()
            _bb_std = _cp_bb.rolling(20).std()
            _bb_upper = _bb_mid + 2 * _bb_std
            _bb_lower = _bb_mid - 2 * _bb_std
            _bb_width = ((_bb_upper - _bb_lower) / _bb_mid.replace(0, np.nan)) * 100
            factor_df.loc[_bb_ok, "bb_width_pct"] = _bb_width.iloc[-1]

        # MACD 히스토그램 (추세 강도 연속 피처 — ML 피처)
        _macd_ok = [t for t in _long_enough if _cp_long[t].count() >= 36]
        if _macd_ok:
            _cp_macd = _cp_long[_macd_ok]
            _ema12 = _cp_macd.ewm(span=12, adjust=False).mean()
            _ema26 = _cp_macd.ewm(span=26, adjust=False).mean()
            _macd_line = _ema12 - _ema26
            _signal_line = _macd_line.ewm(span=9, adjust=False).mean()
            _histogram = _macd_line - _signal_line
            # 가격 대비 정규화 (크기를 비교 가능하게)
            _hist_pct = (_histogram / _cp_macd.replace(0, np.nan)) * 100
            factor_df.loc[_macd_ok, "macd_histogram"] = _hist_pct.iloc[-1]

        # 지지선/저항선 근접도 (현재가와 최근 고/저점 대비)
        _sr_ok = [t for t in _long_enough if _cp_long[t].count() >= 60]
        if _sr_ok:
            _cp_sr = _cp_long[_sr_ok]
            _high_60 = _cp_sr.iloc[-60:].max()
            _low_60 = _cp_sr.iloc[-60:].min()
            _curr = _cp_sr.iloc[-1]
            _range = (_high_60 - _low_60).replace(0, np.nan)
            # 0 = 저점, 1 = 고점 (현재가가 60일 범위에서 어디에 위치하는지)
            factor_df.loc[_sr_ok, "price_position_60d"] = ((_curr - _low_60) / _range).clip(0, 1)

        # RSI 다이버전스 (가격-RSI 괴리 → 추세 전환 시그널)
        # 20일 전 대비: 가격 상승 + RSI 하락 = 베어리시, 가격 하락 + RSI 상승 = 불리시
        _rsi_div_ok = [t for t in _long_enough if t in _rsi_df.columns and _rsi_df[t].count() >= 20]
        if _rsi_div_ok:
            _rsi_now = _rsi_df[_rsi_div_ok].iloc[-1]
            _rsi_20ago = _rsi_df[_rsi_div_ok].iloc[-20] if len(_rsi_df) >= 20 else _rsi_now
            _price_now = _cp_long[_rsi_div_ok].iloc[-1]
            _price_20ago = _cp_long[_rsi_div_ok].iloc[-20] if len(_cp_long) >= 20 else _price_now
            _price_chg = (_price_now / _price_20ago.replace(0, np.nan) - 1) * 100
            _rsi_chg = _rsi_now - _rsi_20ago
            # 다이버전스 = 가격변화와 RSI변화의 방향 불일치 정도
            # 양수 = 불리시 다이버전스 (가격↓ RSI↑), 음수 = 베어리시 (가격↑ RSI↓)
            factor_df.loc[_rsi_div_ok, "rsi_divergence"] = (_rsi_chg - _price_chg).clip(-30, 30)

        # 52주 최고가 근접도 (전 컬럼 동시 계산)
        # ffill: 공휴일/데이터 공백 날짜의 NaN을 직전 가격으로 채워 rolling이 깨지지 않게 방어
        _high_52w = _cp_long.ffill().rolling(window=252, min_periods=200).max()
        _prox = _cp_long / _high_52w.replace(0, np.nan)
        factor_df.loc[_long_enough, "high_52w_proximity"] = _prox.iloc[-1]

        # 거래량 모멘텀 (벡터화)
        if volume is not None:
            _vol_cols = [t for t in _long_enough if t in volume.columns]
            if _vol_cols:
                _vol = volume[_vol_cols]
                _vol_valid = _vol.count()
                _vol_60_ok = _vol_valid[_vol_valid >= 60].index.tolist()
                if _vol_60_ok:
                    _v = _vol[_vol_60_ok]
                    _vol_20 = _v.iloc[-20:].mean()
                    _vol_60 = _v.iloc[-60:].mean()
                    _vol_mom = (_vol_20 / _vol_60.replace(0, np.nan)).where(
                        _vol_60 > 0
                    )
                    factor_df.loc[_vol_60_ok, "volume_momentum"] = _vol_mom

    # --- 퀄리티 팩터 ---
    factor_df["roe"] = fundamentals["returnOnEquity"] * 100
    factor_df["gross_margin"] = fundamentals["grossMargins"] * 100
    # 음수 D/E(자본잠식) → 999로 치환 (direction=asc에서 최악으로 평가)
    _dte = fundamentals["debtToEquity"].copy()
    _dte = _dte.where(_dte >= 0, 999.0)
    factor_df["debt_to_equity"] = _dte

    # ROIC = NOPAT / Invested Capital (%)
    # NOPAT = EBIT × (1 - effective_tax_rate)
    # Invested Capital = Equity + Debt (or yfinance 직접 제공값)
    _ebit = fundamentals.get("fs_ebit", pd.Series(dtype=float))
    _tax = fundamentals.get("fs_tax_provision", pd.Series(dtype=float))
    _inv_cap = fundamentals.get("fs_invested_capital", pd.Series(dtype=float))

    # 실효세율 계산 (EBIT 대비 Tax Provision)
    _ebit_s = pd.to_numeric(_ebit, errors="coerce").reindex(tickers)
    _tax_s = pd.to_numeric(_tax, errors="coerce").reindex(tickers)
    _inv_cap_s = pd.to_numeric(_inv_cap, errors="coerce").reindex(tickers)

    # fallback 세율: config에서 로드 (캐시 사용 — 동일 파이프라인 내 중복 I/O 방지)
    _tax_cfg = _load_universe_yaml(PROJECT_ROOT / "config" / "universe.yaml").get("tax_rates", {})
    _us_tax = _tax_cfg.get("us_corporate", 0.21)
    _kr_tax = _tax_cfg.get("kr_corporate", 0.25)
    _default_tax = pd.Series(_us_tax, index=tickers)
    _kr_mask = pd.Series(tickers).str.endswith((".KS", ".KQ")).values
    _default_tax[_kr_mask] = _kr_tax
    _eff_tax_rate = (_tax_s / _ebit_s.replace(0, np.nan)).clip(0, 0.5).fillna(_default_tax)
    _nopat = _ebit_s * (1 - _eff_tax_rate)
    _roic = np.where(
        (_inv_cap_s.fillna(0) > 0) & (_ebit_s.fillna(0) > 0),
        (_nopat / _inv_cap_s.replace(0, np.nan)) * 100,
        np.nan,
    )
    factor_df["roic"] = pd.Series(_roic, index=tickers)

    # ROIC fallback: 재무제표 없으면 ROA × 100 (근사치)
    _roic_na = factor_df["roic"].isna()
    if _roic_na.any():
        _roa_fallback = fundamentals["returnOnAssets"].reindex(tickers) * 100
        factor_df.loc[_roic_na, "roic"] = _roa_fallback[_roic_na]
        logger.info("ROIC: 재무제표 %d건, ROA fallback %d건",
                     (~_roic_na).sum(), _roic_na.sum())

    # 영업이익률
    factor_df["operating_margin"] = fundamentals.get("operatingMargins", pd.Series(dtype=float)) * 100

    # 이자보상배율 = EBITDA / 이자비용
    # 이자비용 0(무부채 기업)이면 높은 값(100) 부여 — 재무건전성 최상
    _ebitda_raw = fundamentals["ebitda"]
    _ebitda = _ebitda_raw.fillna(0)
    _interest = pd.to_numeric(
        fundamentals.get("interestExpense", pd.Series(dtype=float)), errors="coerce"
    ).reindex(tickers).fillna(0).abs()
    _has_ebitda = _ebitda != 0
    factor_df["interest_coverage"] = np.where(
        _ebitda_raw.isna(),  # EBITDA 데이터 없으면 NaN (0으로 오분류 방지)
        np.nan,
        np.where(
            _interest > 0,
            _ebitda / _interest,
            np.where(_has_ebitda, 100.0, np.nan),  # 무부채+EBITDA있음→100, 데이터없음→NaN
        ),
    )

    # 피오트로스키 F-Score 9점 (간소화 버전)
    # 수익성 (4점): 순이익>0, CFO>0, ROA>0(증가 프록시), CFO>순이익(발생주의 품질)
    # 재무건전성 (3점): D/E<100(건전성 프록시), 유동비율>1(프록시), 발행주식수 미증가
    # 영업효율성 (2점): 매출총이익률>0(프록시), 자산회전율 증가(DART 전기비교)
    f_score = pd.Series(0, index=tickers, dtype=int)

    # 수익성 4점 (컬럼 부재 시 0점 — yfinance API 변동 방어)
    _empty = pd.Series(0.0, index=tickers)
    _ni = fundamentals.get("netIncomeToCommon", _empty).reindex(tickers).fillna(0)
    _ocf = fundamentals.get("operatingCashflow", _empty).reindex(tickers).fillna(0)
    _roa = fundamentals.get("returnOnAssets", _empty).reindex(tickers).fillna(0)
    f_score += (_ni > 0).astype(int)
    f_score += (_ocf > 0).astype(int)
    f_score += (_roa > 0).astype(int)
    _ocf_raw = fundamentals.get("operatingCashflow", _empty).reindex(tickers)
    _ni_raw = fundamentals.get("netIncomeToCommon", _empty).reindex(tickers)
    f_score += (_ocf_raw.notna() & _ni_raw.notna() & (_ocf_raw > _ni_raw)).astype(int)

    # 재무건전성 3점
    # D/E 데이터 없으면 0점 (감점 아님), 있으면 < 100일 때 +1점
    _de = fundamentals.get("debtToEquity", _empty).reindex(tickers)
    f_score += (_de.notna() & (_de < 100)).astype(int)
    f_score += (fundamentals.get("currentRatio", _empty).reindex(tickers).fillna(0) > 1).astype(int)
    # 발행주식수 미증가 (+1점): DART prev shares 또는 yfinance 추정
    _shares_cur = fundamentals.get("sharesOutstanding", pd.Series(dtype=float)).reindex(tickers)
    _shares_prev = fundamentals.get("fs_shares_prev", pd.Series(dtype=float)).reindex(tickers)
    _shares_not_increased = (
        (_shares_cur.fillna(0) > 0) &
        (_shares_prev.fillna(0) > 0) &
        (_shares_cur <= _shares_prev)
    )
    f_score += _shares_not_increased.astype(int)

    # 영업효율성 2점
    f_score += (fundamentals["grossMargins"].fillna(0) > 0).astype(int)
    # 자산회전율 증가 (+1점): DART 전기 대비
    _at_cur = fundamentals.get("fs_asset_turnover", pd.Series(dtype=float)).reindex(tickers)
    _at_prev = fundamentals.get("fs_asset_turnover_prev", pd.Series(dtype=float)).reindex(tickers)
    _at_improved = (
        (_at_cur.fillna(0) > 0) &
        (_at_prev.fillna(0) > 0) &
        (_at_cur > _at_prev)
    )
    f_score += _at_improved.astype(int)

    factor_df["piotroski_f_score"] = f_score

    # --- 성장 팩터 ---
    # PEG Ratio (Price/Earnings to Growth) — 낮을수록 성장 대비 저평가
    _peg = fundamentals.get("trailingPegRatio", pd.Series(dtype=float))
    if _peg.isna().all():
        _peg = fundamentals.get("pegRatio", pd.Series(dtype=float))
    factor_df["peg_ratio"] = _peg.where(_peg > 0)  # 음수(적자) NaN 처리

    factor_df["revenue_growth_yoy"] = fundamentals["revenueGrowth"] * 100
    factor_df["eps_growth_yoy"] = fundamentals["earningsGrowth"] * 100
    # 3Y Revenue CAGR = (Revenue_latest / Revenue_3y_ago)^(1/n) - 1
    # 재무제표에서 직접 계산 (n = 3년 또는 2년)
    _rev_latest = pd.to_numeric(
        fundamentals.get("fs_revenue_latest", pd.Series(dtype=float)), errors="coerce"
    ).reindex(tickers)
    _rev_3y = pd.to_numeric(
        fundamentals.get("fs_revenue_3y_ago", pd.Series(dtype=float)), errors="coerce"
    ).reindex(tickers)

    # 종목별 CAGR 연수: fs_cagr_years가 있으면 사용, 없으면 3년 기본
    _cagr_years_series = pd.to_numeric(
        fundamentals.get("fs_cagr_years", pd.Series(dtype=float)), errors="coerce"
    ).reindex(tickers).fillna(3.0)

    _cagr = np.where(
        (_rev_latest.fillna(0) > 0) & (_rev_3y.fillna(0) > 0) & (_cagr_years_series > 0),
        (np.power(_rev_latest / _rev_3y.replace(0, np.nan), 1.0 / _cagr_years_series.replace(0, np.nan)) - 1) * 100,
        np.nan,
    )
    factor_df["revenue_growth_3y_cagr"] = pd.Series(_cagr, index=tickers)

    logger.info("3Y CAGR: 재무제표 %d건, NaN %d건",
                 factor_df["revenue_growth_3y_cagr"].notna().sum(),
                 factor_df["revenue_growth_3y_cagr"].isna().sum())

    # 애널리스트 상승여력 = (목표가 - 현재가) / 현재가 × 100
    _target = fundamentals.get("targetMeanPrice", pd.Series(dtype=float))
    _cur_price = fundamentals.get("currentPrice", pd.Series(dtype=float))
    _upside = ((_target - _cur_price) / _cur_price.replace(0, np.nan) * 100).where(
        (_target > 0) & (_cur_price > 0)
    )
    factor_df["analyst_upside"] = _upside

    # 애널리스트 컨센서스 (1=Strong Buy ~ 5=Strong Sell)
    _consensus = fundamentals.get("recommendationMean", pd.Series(dtype=float))
    factor_df["analyst_consensus"] = _consensus.where((_consensus >= 1) & (_consensus <= 5))

    # --- 리스크 팩터 (벡터화) ---
    # 직접 Beta 계산 (1년 일간, yfinance fallback)
    factor_df["beta"] = fundamentals["beta"]  # fallback 초기값
    _bench_returns = benchmark_close.pct_change(fill_method=None).dropna()

    # _long_enough: 모멘텀 루프에서 이미 계산한 253일 이상 종목 목록 재사용
    if _long_enough:
        _cp_long_ret = _cp_long.pct_change(fill_method=None)  # NaN 첫 행 포함
        # 공통 날짜: 벤치마크와 overlap되는 인덱스만
        _common_dates = _cp_long_ret.index.intersection(_bench_returns.index)
        _ret_aligned = _cp_long_ret.loc[_common_dates]
        _bm_aligned = _bench_returns.loc[_common_dates]

        if len(_common_dates) >= 120:
            # 벡터화 Beta: DataFrame.rolling().cov(Series) → 각 컬럼과 벤치마크 공분산
            _roll_cov = _ret_aligned.rolling(252, min_periods=120).cov(_bm_aligned)  # shape: (n_dates, n_tickers)
            _roll_var = _bm_aligned.rolling(252, min_periods=120).var()  # shape: (n_dates,)
            _beta_all = _roll_cov.div(_roll_var.replace(0, np.nan), axis=0)
            _beta_last = _beta_all.iloc[-1]
            # 유효 범위(0~5) 필터: 범위 밖이면 yfinance fallback 유지
            _beta_valid = _beta_last.where((_beta_last > 0) & (_beta_last < 5))
            # 기존 yfinance fallback을 유효한 직접 계산값으로 덮어씀
            _update_mask = _beta_valid.notna()
            factor_df.loc[_beta_valid[_update_mask].index, "beta"] = _beta_valid[_update_mask]

        # 연율화 변동성 (전 컬럼 동시 계산)
        _vol_all = _cp_long_ret.rolling(window=252, min_periods=120).std() * np.sqrt(252)
        factor_df.loc[_long_enough, "volatility_annual"] = _vol_all.iloc[-1]

        # 최대 낙폭 (롤링 1년, 전 컬럼 동시 계산)
        _roll_max = _cp_long.rolling(window=252, min_periods=1).max()
        _drawdown = (_cp_long - _roll_max) / _roll_max
        _mdd_all = _drawdown.rolling(window=252, min_periods=1).min()
        factor_df.loc[_long_enough, "max_drawdown"] = _mdd_all.iloc[-1]

        # 하방 변동성 (전 컬럼 동시 계산)
        _down_ret = _cp_long_ret.clip(upper=0)  # 음수 수익률만, 나머지 0
        _down_vol_all = _down_ret.rolling(window=252, min_periods=120).std() * np.sqrt(252)
        factor_df.loc[_long_enough, "downside_volatility"] = _down_vol_all.iloc[-1]

    # 섹터 정보 보존
    factor_df["sector"] = fundamentals["sector"]

    logger.info("팩터 계산 완료: %d종목 × %d팩터", *factor_df.shape)
    return factor_df


# =========================================================================
# 5. 유니버스 필터링
# =========================================================================
def apply_universe_filter(
    factor_df: pd.DataFrame,
    fundamentals: pd.DataFrame,
    close_prices: pd.DataFrame,
    config_path: str = "config/universe.yaml",
    market: str = "US",
) -> pd.DataFrame:
    """universe.yaml 설정에 따라 유니버스를 필터링한다."""
    cfg = _load_universe_yaml(config_path)  # 캐시 사용 (calculate_factors 내 중복 읽기 방지)

    filters = cfg.get("filters", {})
    before = len(factor_df)

    # KR 시장: config 값이 USD 기준이므로 KRW 환산 (근사 환율)
    from src.utils import DEFAULT_FX_RATE_KRW
    _fx = DEFAULT_FX_RATE_KRW if market == "KR" else 1.0

    # 시가총액 필터 (None 방어: YAML에서 null 입력 시)
    min_mcap = (filters.get("min_market_cap") or 0) * _fx
    if min_mcap > 0:
        valid = fundamentals["marketCap"].fillna(0) >= min_mcap
        factor_df = factor_df[valid.reindex(factor_df.index, fill_value=False)]

    # 최소 주가 필터 (페니주 제외)
    min_price = (filters.get("min_price") or 0) * _fx
    if min_price > 0:
        last_prices = close_prices.iloc[-1] if not close_prices.empty else pd.Series(dtype=float)
        valid_price = last_prices.reindex(factor_df.index).fillna(0) >= min_price
        factor_df = factor_df[valid_price]
        logger.info("  최소 주가 %.0f 필터: %d종목 제거", min_price, (~valid_price).sum())

    # 최소 상장일 필터
    min_listing = filters.get("min_listing_days") or 0
    if min_listing > 0:
        listing_counts = close_prices.reindex(columns=factor_df.index).count()
        valid_listing = listing_counts >= min_listing
        removed = (~valid_listing).sum()
        factor_df = factor_df[valid_listing.reindex(factor_df.index, fill_value=False)]
        logger.info("  최소 상장일 %d 필터: %d종목 제거", min_listing, removed)

    # 최소 일평균 거래대금 필터
    min_adv = (filters.get("min_avg_daily_volume") or 0) * _fx
    if min_adv > 0 and "averageVolume" in fundamentals.columns:
        avg_vol = fundamentals["averageVolume"].fillna(0)
        last_price = close_prices.iloc[-1] if not close_prices.empty else pd.Series(dtype=float)
        avg_dollar_vol = avg_vol * last_price.reindex(avg_vol.index).fillna(0)
        valid_vol = avg_dollar_vol.reindex(factor_df.index).fillna(0) >= min_adv
        removed = (~valid_vol).sum()
        factor_df = factor_df[valid_vol]
        if market == "KR":
            logger.info("  최소 거래대금 ₩%d억 필터: %d종목 제거", int(min_adv // 1_0000_0000), removed)
        else:
            logger.info("  최소 거래대금 $%dM 필터: %d종목 제거", min_adv // 1_000_000, removed)

    # 종목 유형 제외 (ADR, SPAC, ETF, BDC)
    exclude_types = cfg.get("exclude_types", [])
    if exclude_types and "quoteType" in fundamentals.columns:
        qt = fundamentals["quoteType"].reindex(factor_df.index).fillna("")
        # yfinance quoteType: EQUITY, ETF, MUTUALFUND 등
        # ADR/SPAC/BDC는 quoteType이 EQUITY이지만 name/description으로는 구분 어려움
        # ETF만 직접 필터 가능
        if "ETF" in exclude_types:
            is_etf = qt.str.upper() == "ETF"
            removed = is_etf.sum()
            factor_df = factor_df[~is_etf]
            if removed > 0:
                logger.info("  ETF 제외: %d종목 제거", removed)

    # 섹터 제외
    exclude_sectors = cfg.get("exclude_sectors", [])
    if exclude_sectors and "sector" in factor_df.columns:
        factor_df = factor_df[~factor_df["sector"].isin(exclude_sectors)]

    after = len(factor_df)
    logger.info("유니버스 필터링: %d → %d종목", before, after)
    return factor_df


# =========================================================================
# 6. 결과 출력
# =========================================================================
def print_results(
    scored_df: pd.DataFrame,
    portfolio: pd.DataFrame,
    factor_df: pd.DataFrame,
) -> None:
    """스크리닝 결과를 터미널에 출력한다."""
    print("\n" + "=" * 80)
    print("  QUANT SCREENER — 최종 스크리닝 결과")
    print("=" * 80)

    if scored_df.empty or "composite_score" not in scored_df.columns:
        print("\n  결과 없음 — 필터 조건을 만족하는 종목이 없습니다.")
        return

    # 상위 30 종목 순위
    score_cols = [c for c in scored_df.columns if c.startswith("score_")]
    display_cols = score_cols + ["composite_score", "rank"]
    top = scored_df.head(30)[display_cols].copy()

    # 기업명, 섹터 정보 추가
    if "company_name" in factor_df.columns:
        top.insert(0, "company_name", factor_df["company_name"].reindex(top.index))
    if "sector" in factor_df.columns:
        top.insert(0, "sector", factor_df["sector"].reindex(top.index))

    print("\n[ 상위 30 종목 순위 ]")
    print("-" * 80)

    # 깔끔한 테이블 출력 (컨텍스트매니저로 전역 설정 오염 방지)
    with pd.option_context(
        "display.max_columns", 20,
        "display.width", 120,
        "display.float_format", "{:.2f}".format,
    ):
        print(top.to_string())

    # 포트폴리오 구성
    print("\n\n[ 포트폴리오 구성 (동일 비중) ]")
    print("-" * 80)
    port_display = portfolio.copy()
    port_display["weight_pct"] = port_display["weight"] * 100
    if "company_name" in factor_df.columns:
        port_display.insert(0, "company_name", factor_df["company_name"].reindex(port_display.index))
    if "sector" in factor_df.columns:
        port_display.insert(0, "sector", factor_df["sector"].reindex(port_display.index))
    print(port_display.to_string())

    # 섹터별 분포
    if "sector" in port_display.columns:
        print("\n\n[ 섹터별 비중 ]")
        print("-" * 40)
        sector_weights = port_display.groupby("sector")["weight_pct"].sum().sort_values(ascending=False)
        for sector, weight in sector_weights.items():
            bar = "█" * int(weight)
            print(f"  {sector:<25s} {weight:5.1f}% {bar}")

    # 팩터 요약 통계
    print("\n\n[ 포트폴리오 팩터 요약 (평균값) ]")
    print("-" * 40)
    numeric_factors = [
        "pe_ratio", "pb_ratio", "ev_to_ebitda", "fcf_yield", "price_to_sales",
        "price_momentum_12_1", "price_momentum_6_1", "rsi_14",
        "high_52w_proximity", "volume_momentum",
        "roe", "gross_margin", "operating_margin", "debt_to_equity", "roic",
        "interest_coverage", "piotroski_f_score",
        "revenue_growth_yoy", "eps_growth_yoy",
        "beta", "volatility_annual", "max_drawdown", "downside_volatility",
    ]
    port_tickers = portfolio.index.tolist()
    for f in numeric_factors:
        if f in factor_df.columns:
            port_val = factor_df.loc[
                factor_df.index.isin(port_tickers), f
            ].mean()
            univ_val = factor_df[f].mean()
            if pd.notna(port_val) and pd.notna(univ_val):
                diff = port_val - univ_val
                arrow = "▲" if diff > 0 else "▼" if diff < 0 else "─"
                print(f"  {f:<25s}  포트폴리오: {port_val:>8.2f}  |  유니버스: {univ_val:>8.2f}  {arrow} {diff:+.2f}")

    print("\n" + "=" * 80)


# =========================================================================
# 메인
# =========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quant Screener — 미국 주식 다중 팩터 스크리닝 시스템",
    )
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--config-dir", default=str(PROJECT_ROOT / "config"))
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    start_time = time.time()
    config_dir = args.config_dir

    # ── 1. 유니버스 수집 ──
    tickers, name_map = fetch_universe()

    # ── 2. 가격 데이터 수집 ──
    close_prices, volume_data = fetch_prices(tickers, period="2y")

    # 벤치마크 (SPY)
    _spy_raw = yf.download("SPY", period="2y", auto_adjust=True, progress=False, timeout=30)
    if _spy_raw.empty:
        logger.error("SPY 벤치마크 데이터 수집 실패")
        return
    spy = _spy_raw["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0] if spy.shape[1] > 0 else pd.Series(dtype=float)

    # ── 3. 재무 데이터 수집 ──
    fundamentals = fetch_fundamentals(tickers)

    # ── 4. 팩터 계산 ──
    factor_df = calculate_factors(fundamentals, close_prices, spy, volume_data)

    # 기업명 추가
    factor_df.insert(0, "company_name", factor_df.index.map(
        lambda t: name_map.get(t, "")
    ))

    # ── 5. 유니버스 필터링 ──
    factor_df = apply_universe_filter(
        factor_df, fundamentals, close_prices, str(Path(config_dir) / "universe.yaml")
    )

    # ── 6. 스코어링 ──
    registry = FactorRegistry(str(Path(config_dir) / "factors.yaml"))
    scorer = CompositeScorer(registry)

    # 스코어링에 사용할 팩터만 추출 + sector_neutral용 sector 컬럼 포함
    scoring_factors = registry.all_factor_names()
    scoring_cols = [c for c in scoring_factors if c in factor_df.columns]
    scoring_input = factor_df[scoring_cols].copy()

    # NaN이 너무 많은 종목 제거 (팩터의 50% 이상 결측이면 제외)
    # sector 컬럼은 메타데이터이므로 임계값 계산에서 제외
    _n_cols = len(scoring_input.columns)
    min_factors = (_n_cols + 1) // 2  # ceil(n * 0.5)
    scoring_input = scoring_input.dropna(thresh=min_factors)

    # sector 컬럼은 dropna 후에 추가 (sector_neutral 정규화용)
    if "sector" in factor_df.columns:
        scoring_input["sector"] = factor_df["sector"].reindex(scoring_input.index)
    logger.info("스코어링 대상: %d종목 (%d팩터)",
                len(scoring_input), len(scoring_input.columns))

    scored_df = scorer.score(scoring_input)

    # ── 7. 포트폴리오 구성 ──
    constructor = PortfolioConstructor(str(Path(config_dir) / "universe.yaml"))
    portfolio = constructor.equal_weight(scored_df)
    _sec_map = factor_df["sector"] if "sector" in factor_df.columns else None
    portfolio = constructor.apply_constraints(portfolio, sector_map=_sec_map)

    # ── 8. 결과 출력 ──
    elapsed = time.time() - start_time
    logger.info("전체 파이프라인 소요 시간: %.1f초", elapsed)

    print_results(scored_df, portfolio, factor_df)

    # ── 9. 결과 CSV 저장 ──
    output_dir = PROJECT_ROOT / "output"
    output_dir.mkdir(exist_ok=True)

    today = pd.Timestamp.now().strftime("%Y%m%d")
    from src.utils import atomic_csv_write
    atomic_csv_write(output_dir / f"screening_{today}.csv", scored_df)
    atomic_csv_write(output_dir / f"portfolio_{today}.csv", portfolio)
    atomic_csv_write(output_dir / f"factors_{today}.csv", factor_df)
    logger.info("결과 저장: output/ 디렉토리")


if __name__ == "__main__":
    main()
