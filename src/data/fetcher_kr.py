"""한국 주식 유니버스 수집 — KOSPI 200 + KOSDAQ 150."""

from __future__ import annotations

import logging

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

    logger.info("유니버스: %d종목 (섹터 매핑: %d종목)", len(tickers), len(sector_map))
    return tickers, name_map, sector_map
