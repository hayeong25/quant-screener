"""포트폴리오 구성 — 스코어링 결과를 포트폴리오 가중치로 변환한다."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class PortfolioConstructor:
    """스크리닝 결과로부터 포트폴리오를 구성한다."""

    def __init__(self, config_path: str = "config/universe.yaml"):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        self._top_n = cfg.get("top_n", 30)

    def equal_weight(self, scored_df: pd.DataFrame) -> pd.DataFrame:
        """동일 비중 포트폴리오 — 상위 N개 종목에 1/N 비중 배분.

        Args:
            scored_df: composite_score, rank 컬럼을 포함하는 DataFrame (인덱스=ticker)

        Returns:
            ticker, weight, composite_score 컬럼의 DataFrame
        """
        top = scored_df.nsmallest(self._top_n, "rank").copy()
        if top.empty:
            logger.warning("동일비중 포트폴리오: 선별 종목 없음")
            return pd.DataFrame(columns=["weight", "composite_score"])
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
        if top.empty:
            logger.warning("점수비례 포트폴리오: 선별 종목 없음")
            return pd.DataFrame(columns=["weight", "composite_score"])
        scores = top["composite_score"].clip(lower=0)
        total_score = scores.sum()
        if abs(total_score) < 1e-10:
            logger.warning("점수비례: 점수 합계 ≈ 0 — equal_weight 폴백")
            top["weight"] = 1.0 / len(top)
        else:
            top["weight"] = scores / total_score
        logger.info("점수비례 포트폴리오: %d 종목", len(top))
        return top[["weight", "composite_score"]]

    def conviction_weight(
        self,
        scored_df: pd.DataFrame,
        prices: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """확신도 기반 포트폴리오 — composite score와 변동성의 역수로 비중 배분.

        높은 점수 + 낮은 변동성 → 높은 비중 (변동성 조정 확신도)

        Args:
            scored_df: composite_score, rank 컬럼을 포함하는 DataFrame
            prices: 일별 종가 (변동성 계산용, None이면 score_weight fallback)

        Returns:
            ticker, weight, composite_score 컬럼의 DataFrame
        """
        top = scored_df.nsmallest(self._top_n, "rank").copy()
        if top.empty:
            logger.warning("확신도 포트폴리오: 선별 종목 없음")
            return pd.DataFrame(columns=["weight", "composite_score"])

        if prices is None or prices.empty:
            return self.score_weight(scored_df)

        # 각 종목의 연환산 변동성 계산
        vol_series = pd.Series(dtype=float)
        for tk in top.index:
            if tk in prices.columns:
                ret = prices[tk].pct_change(fill_method=None).dropna()
                if len(ret) >= 20:
                    vol_series[tk] = float(ret.std() * np.sqrt(252))

        if vol_series.empty:
            return self.score_weight(scored_df)

        # 변동성의 역수 × composite_score = 확신도 비중
        vol_series = vol_series.reindex(top.index)
        median_vol = vol_series.median()
        if pd.isna(median_vol):
            return self.score_weight(scored_df)
        vol_series = vol_series.fillna(median_vol).clip(lower=0.05)  # 최소 5% vol

        inv_vol = 1.0 / vol_series
        conviction = top["composite_score"] * inv_vol
        conviction = conviction.clip(lower=0)

        total = conviction.sum()
        if abs(total) < 1e-10:
            logger.warning("확신도: conviction 합계 ≈ 0 — equal_weight 폴백")
            top["weight"] = 1.0 / len(top)
        else:
            top["weight"] = conviction / total

        logger.info(
            "확신도 포트폴리오: %d 종목, max=%.2f%%, min=%.2f%%",
            len(top), top["weight"].max() * 100, top["weight"].min() * 100,
        )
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

        # 섹터 비중 제한 (sector_map 있을 때만)
        if sector_map is not None and not sector_map.empty:
            sectors = sector_map.reindex(result.index).fillna("Unknown")
            for _ in range(5):  # 최대 5회 반복 수렴
                sector_weights = result.groupby(sectors)["weight"].sum()
                over = sector_weights[sector_weights > max_sector_weight]
                if over.empty:
                    break
                for sec, sw in over.items():
                    mask = sectors == sec
                    scale = max_sector_weight / sw
                    result.loc[mask, "weight"] *= scale

        # 비중 합계 1로 재정규화 (반복 수렴: 재정규화 후 max_position 재초과 방지)
        for _ in range(5):
            _total = result["weight"].sum()
            if _total > 1e-10:
                result["weight"] = result["weight"] / _total
            else:
                result["weight"] = 1.0 / len(result)
            if result["weight"].max() <= max_position + 1e-10:
                break
            result["weight"] = result["weight"].clip(upper=max_position)
        # 최종 정규화 보장
        _total = result["weight"].sum()
        if abs(_total - 1.0) > 1e-10 and _total > 1e-10:
            result["weight"] = result["weight"] / _total

        logger.info("제약 적용 후: max=%.2f%%, min=%.2f%%",
                     result["weight"].max() * 100, result["weight"].min() * 100)
        return result
