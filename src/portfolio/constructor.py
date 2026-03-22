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
        if scored_df.empty:
            logger.warning("동일비중 포트폴리오: 입력 DataFrame 비어있음")
            return pd.DataFrame(columns=["weight", "composite_score"])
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
        if scored_df.empty:
            logger.warning("점수비례 포트폴리오: 입력 DataFrame 비어있음")
            return pd.DataFrame(columns=["weight", "composite_score"])
        top = scored_df.nsmallest(self._top_n, "rank").copy()
        if top.empty:
            logger.warning("점수비례 포트폴리오: 선별 종목 없음")
            return pd.DataFrame(columns=["weight", "composite_score"])
        scores = top["composite_score"].clip(lower=0)
        # NaN composite_score → 0으로 대체 (현금 취급, 보수적 접근)
        if scores.isna().any():
            logger.warning("점수비례: NaN 점수 %d건 → 0으로 대체", scores.isna().sum())
            scores = scores.fillna(0.0)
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
        if scored_df.empty:
            logger.warning("확신도 포트폴리오: 입력 DataFrame 비어있음")
            return pd.DataFrame(columns=["weight", "composite_score"])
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
        scores_cv = top["composite_score"].clip(lower=0)
        # NaN composite_score → 0으로 대체 (score_weight와 동일 방어, 현금 취급)
        if scores_cv.isna().any():
            logger.warning("확신도: NaN 점수 %d건 → 0으로 대체", scores_cv.isna().sum())
            scores_cv = scores_cv.fillna(0.0)
        conviction = scores_cv * inv_vol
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
        # 파라미터 범위 검증
        max_position = min(max(max_position, 0.01), 1.0)
        max_sector_weight = min(max(max_sector_weight, 0.05), 1.0)

        result = portfolio.copy()
        result["weight"] = result["weight"].fillna(0.0)

        # 개별 종목 비중 제한
        result["weight"] = result["weight"].clip(upper=max_position)

        # Phase 1: 개별 종목 비중 제한 + 정규화 (반복 수렴)
        for _ in range(10):
            _total = result["weight"].sum()
            if _total > 1e-10:
                result["weight"] = result["weight"] / _total
            else:
                if len(result) > 0:
                    result["weight"] = 1.0 / len(result)
                else:
                    break
            if result["weight"].max() <= max_position + 1e-10:
                break
            result["weight"] = result["weight"].clip(upper=max_position)

        # Phase 2: 섹터 비중 제한 (초과분을 미달 섹터로 재분배)
        has_sector = sector_map is not None and not sector_map.empty
        if has_sector:
            sectors = sector_map.reindex(result.index).fillna("Unknown")
            for _ in range(10):
                sector_weights = result.groupby(sectors)["weight"].sum()
                over = sector_weights[sector_weights > max_sector_weight + 1e-10]
                if over.empty:
                    break
                capped_secs = set(over.index)
                for sec in capped_secs:
                    mask = sectors == sec
                    sw = result.loc[mask, "weight"].sum()
                    if sw > 1e-10:
                        result.loc[mask, "weight"] *= max_sector_weight / sw

                # 초과분을 미달 섹터로 재분배
                uncapped_mask = ~sectors.isin(capped_secs)
                uncapped_total = result.loc[uncapped_mask, "weight"].sum()
                capped_total = len(capped_secs) * max_sector_weight
                target_uncapped = 1.0 - capped_total
                if uncapped_total > 1e-10 and target_uncapped > 1e-10:
                    result.loc[uncapped_mask, "weight"] *= target_uncapped / uncapped_total
                else:
                    # 모든 섹터 초과 → 비례 배분 (수학적으로 불가능한 제약)
                    break

            # Phase 2 후 개별 종목 비중 재확인 (섹터 캡 유지하면서)
            for _ in range(5):
                if result["weight"].max() <= max_position + 1e-10:
                    break
                result["weight"] = result["weight"].clip(upper=max_position)
                _total = result["weight"].sum()
                if _total > 1e-10:
                    # 정규화 전 섹터 위반 확인
                    _test_w = result["weight"] / _total
                    _test_sw = _test_w.groupby(sectors).sum()
                    if (_test_sw > max_sector_weight + 0.01).any():
                        break  # 정규화하면 섹터 캡 위반 → 스킵
                    result["weight"] = _test_w

        # 최종 정규화 보장 (섹터 제약이 불가능한 경우 정규화 스킵)
        _total = result["weight"].sum()
        if abs(_total - 1.0) > 1e-10 and _total > 1e-10:
            # 정규화 후 섹터 제약 위반 여부 확인
            _test_weights = result["weight"] / _total
            _would_violate = False
            if has_sector:
                _test_sw = _test_weights.groupby(sectors).sum()
                if (_test_sw > max_sector_weight + 0.01).any():
                    _would_violate = True
                    logger.warning("섹터 수 부족으로 정규화 스킵 (섹터 제약 불가능 — 비중 합 %.2f)", _total)
            if not _would_violate:
                result["weight"] = _test_weights

        if not result.empty:
            logger.info("제약 적용 후: max=%.2f%%, min=%.2f%%",
                         result["weight"].max() * 100, result["weight"].min() * 100)
        else:
            logger.warning("제약 적용: 빈 포트폴리오")
        return result
