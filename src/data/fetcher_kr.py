"""한국 주식 유니버스 수집 — KOSPI 200 + KOSDAQ 150."""

from __future__ import annotations

import logging
import time

import pandas as pd

logger = logging.getLogger(__name__)


def _fetch_listing_with_retry(
    fdr, listing_type: str, max_retries: int = 2, delay: float = 3.0,
) -> pd.DataFrame:
    """fdr.StockListing 호출을 재시도 포함하여 수행한다."""
    for attempt in range(max_retries + 1):
        try:
            df = fdr.StockListing(listing_type)
            if df is not None and not df.empty:
                return df
            if attempt < max_retries:
                logger.debug("%s 빈 응답 — %g초 후 재시도 (%d/%d)",
                             listing_type, delay, attempt + 1, max_retries)
                time.sleep(delay)
        except Exception as e:
            if attempt < max_retries:
                logger.debug("%s 수집 실패: %s — %g초 후 재시도 (%d/%d)",
                             listing_type, e, delay, attempt + 1, max_retries)
                time.sleep(delay)
            else:
                raise
    return pd.DataFrame()


def fetch_korean_universe(
    kospi_top_n: int = 200,
    kosdaq_top_n: int = 150,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """KOSPI/KOSDAQ 시가총액 상위 종목을 수집한다.

    Returns:
        (tickers, name_map, sector_map)
        - tickers: yfinance 형식 티커 리스트 (예: '005930.KS')
        - name_map: {ticker: 기업명} 딕셔너리
        - sector_map: {ticker: 섹터명} 딕셔너리 (KRX 업종 분류)
    """
    import FinanceDataReader as fdr

    tickers: list[str] = []
    name_map: dict[str, str] = {}
    sector_map: dict[str, str] = {}

    # KRX-DESC에서 섹터/업종 매핑 수집 (Code → Sector) — 결과 캐싱
    krx_sector: dict[str, str] = {}
    krx_desc_df: pd.DataFrame = pd.DataFrame()
    try:
        krx_desc_df = _fetch_listing_with_retry(fdr, "KRX-DESC")
        if "Code" in krx_desc_df.columns and "Sector" in krx_desc_df.columns:
            _valid = krx_desc_df[krx_desc_df["Code"].notna() & (krx_desc_df["Code"] != "") & krx_desc_df["Sector"].notna() & (krx_desc_df["Sector"] != "")]
            krx_sector = dict(zip(_valid["Code"].astype(str), _valid["Sector"].astype(str), strict=False))
        logger.info("  KRX 섹터 매핑: %d종목", len(krx_sector))
    except Exception as e:
        logger.warning("KRX-DESC 섹터 수집 실패 (무시): %s", e)

    # KOSPI 시가총액 상위
    _pre_kospi = len(tickers)
    try:
        kospi = _fetch_listing_with_retry(fdr, "KOSPI")
        if not kospi.empty and "Marcap" in kospi.columns:
            kospi = kospi[kospi["Marcap"] > 0].nlargest(kospi_top_n, "Marcap")
            _codes = kospi["Code"].values
            _names = kospi["Name"].values
            for _c, _n in zip(_codes, _names, strict=False):
                tk = f"{_c}.KS"
                tickers.append(tk)
                name_map[tk] = _n
                if _c in krx_sector:
                    sector_map[tk] = krx_sector[_c]
        _kospi_added = len(tickers) - _pre_kospi
        logger.info("  KOSPI: %d종목 추가", _kospi_added)
    except Exception as e:
        logger.warning("KOSPI 수집 실패: %s", e)

    # KOSDAQ 시가총액 상위
    _pre_kosdaq = len(tickers)
    try:
        kosdaq = _fetch_listing_with_retry(fdr, "KOSDAQ")
        if not kosdaq.empty and "Marcap" in kosdaq.columns:
            kosdaq = kosdaq[kosdaq["Marcap"] > 0].nlargest(kosdaq_top_n, "Marcap")
            _codes = kosdaq["Code"].values
            _names = kosdaq["Name"].values
            for _c, _n in zip(_codes, _names, strict=False):
                tk = f"{_c}.KQ"
                tickers.append(tk)
                name_map[tk] = _n
                if _c in krx_sector:
                    sector_map[tk] = krx_sector[_c]
        _kosdaq_added = len(tickers) - _pre_kosdaq
        logger.info("  KOSDAQ: %d종목 추가", _kosdaq_added)
    except Exception as e:
        logger.warning("KOSDAQ 수집 실패: %s", e)

    # KOSPI/KOSDAQ 모두 실패 시 KRX-DESC fallback (캐싱된 결과 재사용)
    if not tickers:
        logger.warning("KOSPI/KOSDAQ 수집 실패 — KRX-DESC fallback으로 유니버스 구성")
        try:
            desc = krx_desc_df if not krx_desc_df.empty else _fetch_listing_with_retry(fdr, "KRX-DESC")
            max_n = kospi_top_n + kosdaq_top_n
            if not desc.empty:
                if "Marcap" in desc.columns:
                    desc = desc[desc["Marcap"] > 0].nlargest(max_n, "Marcap")
                else:
                    desc = desc.head(max_n)
                    logger.info("  KRX-DESC Marcap 없음 — 상위 %d종목만 사용", max_n)
                for _, row in desc.iterrows():
                    code = str(row.get("Code", ""))
                    name = str(row.get("Name", code))
                    market = str(row.get("Market", ""))
                    if not code or len(code) != 6:
                        continue
                    suffix = ".KQ" if market in ("KOSDAQ", "코스닥") else ".KS"
                    tk = f"{code}{suffix}"
                    tickers.append(tk)
                    name_map[tk] = name
                    if code in krx_sector:
                        sector_map[tk] = krx_sector[code]
                logger.info("  KRX-DESC fallback: %d종목", len(tickers))
        except Exception as e:
            logger.error("KRX-DESC fallback도 실패: %s", e)

    if not tickers:
        logger.error("KR 유니버스 0종목 — KOSPI/KOSDAQ 수집 모두 실패")
    logger.info("유니버스: %d종목 (섹터 매핑: %d종목)", len(tickers), len(sector_map))
    return tickers, name_map, sector_map


def _fetch_naver_investor_flow(code: str, days: int = 20) -> dict | None:
    """네이버 금융에서 개별 종목의 외국인/기관 순매매량(주)을 수집한다."""
    import re

    import requests
    from bs4 import BeautifulSoup

    headers = {"User-Agent": "Mozilla/5.0"}
    foreign_sum = 0
    inst_sum = 0
    count = 0
    pages_needed = max(1, (days + 9) // 10)  # 페이지당 약 10거래일

    for page in range(1, pages_needed + 1):
        url = f"https://finance.naver.com/item/frgn.naver?code={code}&page={page}"
        resp = None
        for _nv_attempt in range(3):
            try:
                resp = requests.get(url, headers=headers, timeout=15)
                if resp.status_code == 200:
                    break
                if _nv_attempt < 2:
                    import time as _t; _t.sleep(2)
            except Exception as e_net:
                if _nv_attempt < 2:
                    import time as _t; _t.sleep(2)
                    continue
                logger.debug("Naver 외국인 데이터 요청 실패 (%s page %d): %s", code, page, e_net)
        if resp is None or resp.status_code != 200:
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        for table in soup.find_all("table", class_="type2"):
            for row in table.find_all("tr"):
                cols = row.find_all("td")
                if len(cols) < 7:
                    continue
                date_text = cols[0].get_text(strip=True)
                if not re.match(r"\d{4}\.\d{2}\.\d{2}", date_text):
                    continue
                try:
                    inst_text = cols[5].get_text(strip=True).replace(",", "")
                    foreign_text = cols[6].get_text(strip=True).replace(",", "")
                    inst_sum += int(inst_text) if inst_text else 0
                    foreign_sum += int(foreign_text) if foreign_text else 0
                    count += 1
                except (ValueError, IndexError):
                    continue
                if count >= days:
                    break
            if count >= days:
                break
        if count >= days:
            break

    if count == 0:
        return None
    return {"foreign_net": foreign_sum, "inst_net": inst_sum, "days": count}


def fetch_kr_investor_flow(tickers: list[str], days: int = 20) -> pd.DataFrame:
    """KR 종목의 외국인/기관 순매수 데이터를 수집한다.

    1차: pykrx (KRX 직접 API, 금액 기준)
    2차: 네이버 금융 스크래핑 (순매매주수 기준, pykrx 실패 시 fallback)

    Returns:
        DataFrame with columns: foreign_net_flow, inst_net_flow
        Index: yfinance 티커 형식 (예: '005930.KS')
    """
    # 1차: pykrx 시도
    records = _try_pykrx_flow(tickers, days)

    # 2차: pykrx 실패 시 네이버 금융 fallback
    if not records:
        logger.info("pykrx 수급 수집 실패 — 네이버 금융 fallback 시도 (%d종목)", len(tickers))
        records = _try_naver_flow(tickers, days)

    if not records:
        logger.warning("KR 수급 데이터 수집 실패: pykrx + 네이버 모두 0건 (%d종목)", len(tickers))
        return pd.DataFrame()

    result = pd.DataFrame(records).set_index("ticker")
    logger.info("KR 수급 데이터 수집 완료: %d종목 (%d일 누적)", len(result), days)
    return result


def _try_pykrx_flow(tickers: list[str], days: int) -> list[dict]:
    """pykrx로 수급 데이터 수집을 시도한다."""
    try:
        from pykrx import stock as pykrx_stock
    except ImportError:
        return []

    from datetime import datetime, timedelta

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days * 2)).strftime("%Y%m%d")

    records = []
    for i, tk in enumerate(tickers[:3]):  # 3종목만 프로브
        code = tk.replace(".KS", "").replace(".KQ", "")
        try:
            df = pykrx_stock.get_market_trading_value_by_date(
                start_date, end_date, code
            )
            if df is None or df.empty:
                continue
            df = df.tail(days)
            foreign_net = df["외국인합계"].sum() / 1e8 if "외국인합계" in df.columns else 0
            inst_net = df["기관합계"].sum() / 1e8 if "기관합계" in df.columns else 0
            records.append({
                "ticker": tk,
                "foreign_net_flow": round(foreign_net, 1),
                "inst_net_flow": round(inst_net, 1),
            })
        except Exception as e_flow:
            logger.debug("투자자 순매수 %s 실패: %s", tk, e_flow)
            continue
        if (i + 1) % 50 == 0:
            time.sleep(1.0)

    # 프로브 실패 → pykrx API 사용 불가
    if not records:
        return []

    # 프로브 성공 → 나머지 종목도 수집
    for i, tk in enumerate(tickers[3:], start=3):
        code = tk.replace(".KS", "").replace(".KQ", "")
        try:
            df = pykrx_stock.get_market_trading_value_by_date(
                start_date, end_date, code
            )
            if df is None or df.empty:
                continue
            df = df.tail(days)
            foreign_net = df["외국인합계"].sum() / 1e8 if "외국인합계" in df.columns else 0
            inst_net = df["기관합계"].sum() / 1e8 if "기관합계" in df.columns else 0
            records.append({
                "ticker": tk,
                "foreign_net_flow": round(foreign_net, 1),
                "inst_net_flow": round(inst_net, 1),
            })
        except Exception as e:
            logger.warning("수급 데이터 수집 실패 (%s): %s", tk, e)
        if (i + 1) % 50 == 0:
            time.sleep(1.0)

    return records


def _try_naver_flow(tickers: list[str], days: int) -> list[dict]:
    """네이버 금융에서 수급 데이터를 수집한다 (순매매주수 기준)."""
    records = []
    for i, tk in enumerate(tickers):
        code = tk.replace(".KS", "").replace(".KQ", "")
        try:
            result = _fetch_naver_investor_flow(code, days=days)
            if result is None:
                continue
            records.append({
                "ticker": tk,
                "foreign_net_flow": round(result["foreign_net"] / 1e4, 1),  # 만주 단위
                "inst_net_flow": round(result["inst_net"] / 1e4, 1),
            })
        except Exception as e:
            logger.debug("네이버 수급 수집 실패 (%s): %s", tk, e)
        # rate limit: 30건마다 1초 대기
        if (i + 1) % 30 == 0:
            time.sleep(1.0)

    return records
