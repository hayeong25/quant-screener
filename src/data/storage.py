"""데이터 저장/조회 모듈 — DuckDB를 이용한 로컬 데이터 관리."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class StorageManager:
    """DuckDB 기반 로컬 데이터 저장소를 관리한다."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path, encoding="utf-8") as f:
            cfg = (yaml.safe_load(f) or {}).get("database", {"path": "output/quant.duckdb"})
        db_path = Path(cfg["path"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(db_path))
        self._init_tables()

    def _init_tables(self) -> None:
        """필요한 테이블이 없으면 생성한다."""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS price_history (
                ticker   VARCHAR,
                date     DATE,
                open     DOUBLE,
                high     DOUBLE,
                low      DOUBLE,
                close    DOUBLE,
                volume   BIGINT,
                PRIMARY KEY (ticker, date)
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS fundamentals (
                ticker   VARCHAR,
                date     DATE,
                metric   VARCHAR,
                value    DOUBLE,
                PRIMARY KEY (ticker, date, metric)
            )
        """)

    # ------------------------------------------------------------------
    # 저장
    # ------------------------------------------------------------------
    def save_prices(self, df: pd.DataFrame, ticker: str) -> None:
        """가격 데이터를 저장한다 (upsert)."""
        df = df.copy()
        df["ticker"] = ticker
        self._conn.execute(
            "INSERT OR REPLACE INTO price_history SELECT * FROM df"
        )
        logger.info("가격 데이터 저장 완료: %s (%d rows)", ticker, len(df))

    def save_fundamentals(self, df: pd.DataFrame) -> None:
        """재무 데이터를 저장한다 (upsert)."""
        self._conn.execute(
            "INSERT OR REPLACE INTO fundamentals SELECT * FROM df"
        )

    # ------------------------------------------------------------------
    # 조회
    # ------------------------------------------------------------------
    def load_prices(
        self,
        ticker: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """저장된 가격 데이터를 조회한다."""
        query = "SELECT * FROM price_history WHERE ticker = ?"
        params: list = [ticker]
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        query += " ORDER BY date"
        return self._conn.execute(query, params).fetchdf()

    def load_fundamentals(self, ticker: str) -> pd.DataFrame:
        """저장된 재무 데이터를 조회한다."""
        return self._conn.execute(
            "SELECT * FROM fundamentals WHERE ticker = ? ORDER BY date",
            [ticker],
        ).fetchdf()

    def close(self) -> None:
        """DB 연결을 종료한다."""
        self._conn.close()

    def __enter__(self) -> StorageManager:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
