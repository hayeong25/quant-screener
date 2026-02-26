"""한국 주식 유니버스 수집 — KOSPI 200 + KOSDAQ 150."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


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

    # KRX-DESC에서 섹터/업종 매핑 수집 (Code → Sector)
    krx_sector: dict[str, str] = {}
    try:
        desc = fdr.StockListing("KRX-DESC")
        for _, row in desc.iterrows():
            code = row.get("Code", "")
            sector = row.get("Sector", "")
            if code and sector:
                krx_sector[code] = str(sector)
        logger.info("  KRX 섹터 매핑: %d종목", len(krx_sector))
    except Exception as e:
        logger.warning("KRX-DESC 섹터 수집 실패 (무시): %s", e)

    # KOSPI 시가총액 상위
    try:
        kospi = fdr.StockListing("KOSPI")
        kospi = kospi[kospi["Marcap"] > 0].nlargest(kospi_top_n, "Marcap")
        for _, row in kospi.iterrows():
            code = row["Code"]
            tk = f"{code}.KS"
            tickers.append(tk)
            name_map[tk] = row["Name"]
            if code in krx_sector:
                sector_map[tk] = krx_sector[code]
        logger.info("  KOSPI: %d종목", len(kospi))
    except Exception as e:
        logger.warning("KOSPI 수집 실패: %s", e)

    # KOSDAQ 시가총액 상위
    try:
        kosdaq = fdr.StockListing("KOSDAQ")
        kosdaq = kosdaq[kosdaq["Marcap"] > 0].nlargest(kosdaq_top_n, "Marcap")
        for _, row in kosdaq.iterrows():
            code = row["Code"]
            tk = f"{code}.KQ"
            tickers.append(tk)
            name_map[tk] = row["Name"]
            if code in krx_sector:
                sector_map[tk] = krx_sector[code]
        logger.info("  KOSDAQ: %d종목", len(kosdaq))
    except Exception as e:
        logger.warning("KOSDAQ 수집 실패: %s", e)

    if not tickers:
        logger.error("KR 유니버스 0종목 — KOSPI/KOSDAQ 수집 모두 실패")
    logger.info("유니버스: %d종목 (섹터 매핑: %d종목)", len(tickers), len(sector_map))
    return tickers, name_map, sector_map


def fetch_kr_investor_flow(tickers: list[str], days: int = 20) -> pd.DataFrame:
    """pykrx를 사용하여 KR 종목의 외국인/기관 순매수 데이터를 수집한다.

    Returns:
        DataFrame with columns: foreign_net_flow, inst_net_flow (20일 누적 순매수 금액, 억원)
        Index: yfinance 티커 형식 (예: '005930.KS')
    """
    try:
        from pykrx import stock as pykrx_stock
    except ImportError:
        logger.warning("pykrx 미설치 — KR 수급 데이터 수집 불가 (pip install pykrx)")
        return pd.DataFrame()

    from datetime import datetime, timedelta

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days * 2)).strftime("%Y%m%d")  # 여유있게

    records = []
    for i, tk in enumerate(tickers):
        # yfinance 티커 → 종목코드
        code = tk.replace(".KS", "").replace(".KQ", "")
        try:
            df = pykrx_stock.get_market_trading_value_by_date(
                start_date, end_date, code
            )
            if df is None or df.empty:
                continue
            # 최근 N 거래일
            df = df.tail(days)
            foreign_net = df["외국인합계"].sum() / 1e8 if "외국인합계" in df.columns else 0
            inst_net = df["기관합계"].sum() / 1e8 if "기관합계" in df.columns else 0
            records.append({
                "ticker": tk,
                "foreign_net_flow": round(foreign_net, 1),
                "inst_net_flow": round(inst_net, 1),
            })
        except Exception as e:
            logger.debug("수급 데이터 수집 실패 (%s): %s", tk, e)
        # pykrx rate limit 방어: 50건마다 1초 대기
        if (i + 1) % 50 == 0:
            import time
            time.sleep(1.0)

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records).set_index("ticker")
    logger.info("KR 수급 데이터 수집 완료: %d종목 (%d일 누적)", len(result), days)
    return result
