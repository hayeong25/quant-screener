"""포트폴리오 구성 — 스코어링 결과를 포트폴리오 가중치로 변환한다."""

from __future__ import annotations

import logging

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class PortfolioConstructor:
    """스크리닝 결과로부터 포트폴리오를 구성한다."""

    def __init__(self, config_path: str = "config/universe.yaml"):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self._top_n = cfg.get("top_n", 30)

    def equal_weight(self, scored_df: pd.DataFrame) -> pd.DataFrame:
        """동일 비중 포트폴리오 — 상위 N개 종목에 1/N 비중 배분.

        Args:
            scored_df: composite_score, rank 컬럼을 포함하는 DataFrame (인덱스=ticker)

        Returns:
            ticker, weight, composite_score 컬럼의 DataFrame
        """
        top = scored_df.nsmallest(self._top_n, "rank").copy()
        top["weight"] = 1.0 / len(top)
        logger.info("동일비중 포트폴리오: %d 종목, 종목당 %.2f%%", len(top), 100 / len(top))
        return top[["weight", "composite_score"]]

    def score_weight(self, scored_df: pd.DataFrame) -> pd.DataFrame:
        """점수 비례 가중 포트폴리오 — 복합 점수에 비례하여 비중 배분.

        Args:
            scored_df: composite_score, rank 컬럼을 포함하는 DataFrame

        Returns:
            ticker, weight, composite_score 컬럼의 DataFrame
        """
        top = scored_df.nsmallest(self._top_n, "rank").copy()
        total_score = top["composite_score"].sum()
        if abs(total_score) < 1e-10:
            top["weight"] = 1.0 / len(top)
        else:
            top["weight"] = top["composite_score"] / total_score
        logger.info("점수비례 포트폴리오: %d 종목", len(top))
        return top[["weight", "composite_score"]]

    def apply_constraints(
        self,
        portfolio: pd.DataFrame,
        max_position: float = 0.05,
        max_sector_weight: float = 0.25,
        sector_map: pd.Series | None = None,
    ) -> pd.DataFrame:
        """포트폴리오 제약 조건을 적용한다.

        Args:
            portfolio: weight 컬럼을 포함하는 DataFrame
            max_position: 개별 종목 최대 비중 (기본 5%)
            max_sector_weight: 섹터 최대 비중 (기본 25%)
            sector_map: 티커 -> 섹터 매핑 Series
        """
        result = portfolio.copy()

        # 개별 종목 비중 제한
        result["weight"] = result["weight"].clip(upper=max_position)

        # 비중 합계 1로 재정규화
        result["weight"] = result["weight"] / result["weight"].sum()

        logger.info("제약 적용 후: max=%.2f%%, min=%.2f%%",
                     result["weight"].max() * 100, result["weight"].min() * 100)
        return result
