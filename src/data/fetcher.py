"""데이터 수집 모듈 — yfinance, FRED 등 외부 API에서 주가/재무 데이터를 가져온다."""

from __future__ import annotations

import time
import logging

import pandas as pd
import yfinance as yf
import yaml

logger = logging.getLogger(__name__)


class DataFetcher:
    """외부 API로부터 가격 데이터와 재무 데이터를 수집한다."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path, encoding="utf-8") as f:
            self._cfg = (yaml.safe_load(f) or {}).get("api", {})

    # ------------------------------------------------------------------
    # 가격 데이터
    # ------------------------------------------------------------------
    def fetch_price_history(
        self,
        tickers: list[str],
        period: str = "10y",
    ) -> pd.DataFrame:
        """복수 종목의 일별 OHLCV 데이터를 가져온다.

        Args:
            tickers: 티커 심볼 리스트 (예: ["AAPL", "MSFT"])
            period: 조회 기간 (yfinance 형식: "1y", "5y", "10y", "max")

        Returns:
            멀티인덱스 DataFrame (columns: ticker, rows: date)
        """
        logger.info("가격 데이터 수집 시작: %d개 종목", len(tickers))
        data = yf.download(tickers, period=period, group_by="ticker", auto_adjust=True, timeout=30)
        logger.info("가격 데이터 수집 완료: %s", data.shape)
        return data

    # ------------------------------------------------------------------
    # 재무 데이터
    # ------------------------------------------------------------------
    def fetch_financials(self, ticker: str) -> dict[str, pd.DataFrame]:
        """단일 종목의 재무제표 데이터를 가져온다.

        Args:
            ticker: 티커 심볼

        Returns:
            {"income_stmt": ..., "balance_sheet": ..., "cashflow": ..., "info": ...}
        """
        time.sleep(self._cfg.get("request_delay", 0.5))
        stock = yf.Ticker(ticker)
        return {
            "income_stmt": stock.financials,
            "balance_sheet": stock.balance_sheet,
            "cashflow": stock.cashflow,
            "info": stock.info,
        }

    # ------------------------------------------------------------------
    # 유니버스 (종목 목록)
    # ------------------------------------------------------------------
    def fetch_sp500_tickers(self) -> list[str]:
        """S&P 500 구성 종목 티커 리스트를 반환한다."""
        import io
        import urllib.request
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8")
        table = pd.read_html(io.StringIO(html))
        # Wikipedia 페이지 구조 변경에 대비: "Symbol" 컬럼이 있는 테이블을 순회하여 찾음
        for tbl in table:
            if "Symbol" in tbl.columns:
                return tbl["Symbol"].str.replace(".", "-", regex=False).tolist()
        raise ValueError("S&P 500 구성 종목 테이블에서 'Symbol' 컬럼을 찾을 수 없습니다.")
