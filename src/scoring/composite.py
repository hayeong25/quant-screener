"""복합 점수 계산 — 다중 팩터를 가중 결합하여 최종 순위를 산출한다."""

from __future__ import annotations

import logging

import pandas as pd

from src.factors.registry import FactorRegistry
from src.scoring.normalizer import Normalizer

logger = logging.getLogger(__name__)


class CompositeScorer:
    """정규화된 팩터 값들을 가중 결합하여 복합 점수와 순위를 산출한다."""

    def __init__(self, registry: FactorRegistry):
        self._registry = registry
        self._normalizer = Normalizer()

    def _normalize_factor(
        self,
        series: pd.Series,
        method: str,
        winsorize: bool,
        lower: float,
        upper: float,
        sector_neutral: bool,
        sectors: pd.Series | None,
        sector_groups: dict | None = None,
    ) -> pd.Series:
        """팩터를 정규화한다. sector_neutral이면 섹터별로 정규화."""
        if not sector_neutral or sectors is None:
            return self._normalizer.normalize(
                series, method=method, winsorize=winsorize, lower=lower, upper=upper,
            )

        # 섹터별 정규화 후 합치기 — 전체 정규화를 사전 계산하여 소규모 섹터 재사용
        result = pd.Series(index=series.index, dtype=float)
        global_normed = None  # 소규모 섹터 fallback용 (lazy 계산)
        _groups = sector_groups if sector_groups is not None else sectors.groupby(sectors).groups
        for _sector, group_idx in _groups.items():
            group_vals = series.loc[group_idx].dropna()
            if len(group_vals) < 5:
                # 섹터 종목 수가 너무 적으면 전체 기준 정규화 (1회만 계산)
                if global_normed is None:
                    global_normed = self._normalizer.normalize(
                        series, method=method, winsorize=winsorize,
                        lower=lower, upper=upper,
                    )
                normed = global_normed.loc[group_idx]
            else:
                normed = self._normalizer.normalize(
                    series.loc[group_idx], method=method, winsorize=winsorize,
                    lower=lower, upper=upper,
                )
            result.loc[group_idx] = normed
        return result

    def score(self, factor_df: pd.DataFrame) -> pd.DataFrame:
        """팩터 DataFrame으로부터 복합 점수를 계산한다.

        Args:
            factor_df: 인덱스=ticker, 컬럼=팩터명인 DataFrame.
                       팩터명은 factors.yaml에 정의된 이름과 일치해야 한다.
                       sector_neutral 모드에서는 'sector' 컬럼이 필요하다.

        Returns:
            ticker, 카테고리별 점수, composite_score, rank 컬럼을 포함하는 DataFrame
        """
        norm_cfg = self._registry.normalization
        method = norm_cfg.get("method", "percentile")
        win_cfg = norm_cfg.get("winsorize", {})
        winsorize = win_cfg.get("enabled", True)
        lower = win_cfg.get("lower", 0.025)
        upper = win_cfg.get("upper", 0.975)
        sector_neutral = norm_cfg.get("sector_neutral", False)

        sectors = factor_df.get("sector") if sector_neutral else None
        if sector_neutral and sectors is None:
            logger.warning("sector_neutral=true이나 'sector' 컬럼 없음 — 전체 기준 정규화")
            sector_neutral = False
        if sectors is not None:
            sectors = sectors.fillna("Unknown")

        # 섹터 그룹 사전 계산 (모든 팩터에서 재사용 — groupby 1회만)
        _sector_groups = sectors.groupby(sectors).groups if sectors is not None else None

        result = pd.DataFrame(index=factor_df.index)

        composite = pd.Series(0.0, index=factor_df.index)
        # 종목별로 유효한 카테고리 가중치 합계를 추적 (NaN 카테고리 재분배용)
        cat_weight_sum = pd.Series(0.0, index=factor_df.index)

        for category in self._registry.categories:
            cat_score = pd.Series(0.0, index=factor_df.index)
            # 종목별로 유효한 팩터 가중치 합계 추적 (NaN 팩터 재분배용)
            valid_weight = pd.Series(0.0, index=factor_df.index)

            for factor in category.factors:
                if factor.name not in factor_df.columns:
                    logger.warning("팩터 '%s' 누락 — 건너뜀", factor.name)
                    continue

                raw = factor_df[factor.name]

                # RSI 비선형 변환: 60이 최고점(100), 50/70에서 0, 양 극단 페널티
                if factor.name == "rsi_14":
                    raw = raw.astype(float).copy()  # 원본 DataFrame 보호
                    mid = (raw > 50) & (raw < 70)
                    high = raw >= 70
                    low = raw <= 50
                    # 50~70 구간: 이차함수로 60이 정점(최대 100)
                    raw[mid] = (raw[mid] - 50) * (70 - raw[mid])
                    # 70+ 과매수 페널티: 음수 (70=-0.5부터 시작하여 감소)
                    # RSI=70이 RSI=50(중립, 0)과 동일하지 않도록 -0.5 오프셋 적용
                    raw[high] = -(raw[high] - 70) * 1.5 - 0.5
                    # 50 이하 과매도: 음수 선형 (50=0, 30=-20, 0=-50)
                    # 과매도 깊이를 구분하되 mid 정점보다 항상 낮음
                    raw[low] = (raw[low] - 50)

                normalized = self._normalize_factor(
                    raw,
                    method=method,
                    winsorize=winsorize,
                    lower=lower,
                    upper=upper,
                    sector_neutral=sector_neutral,
                    sectors=sectors,
                    sector_groups=_sector_groups,
                )

                # direction 처리: asc(낮을수록 좋음)이면 점수를 반전
                if factor.direction == "asc":
                    if method == "percentile":
                        normalized = 100 - normalized
                    elif method == "minmax":
                        normalized = 1 - normalized
                    else:
                        normalized = -normalized

                # NaN인 종목은 0으로 더하되 유효 가중치에서 제외
                has_value = normalized.notna()
                cat_score += normalized.fillna(0) * factor.weight
                valid_weight += has_value.astype(float) * factor.weight

            # NaN 팩터 가중치 재분배: 유효 팩터의 가중치 합으로 나눠서 1.0 기준으로 스케일링
            scale = valid_weight.where(valid_weight != 0)
            cat_score = cat_score / scale

            result[f"score_{category.name}"] = cat_score

            # 카테고리 점수가 유효한 종목만 composite에 반영
            cat_valid = cat_score.notna()
            composite = composite + cat_score.fillna(0) * category.weight
            cat_weight_sum += cat_valid.astype(float) * category.weight

        # NaN 카테고리 가중치 재분배
        cat_scale = cat_weight_sum.where(cat_weight_sum != 0)
        result["composite_score"] = composite / cat_scale
        result["rank"] = result["composite_score"].rank(ascending=False, na_option="bottom", method="first").astype(int)
        result["_tk"] = result.index
        result = result.sort_values(["rank", "_tk"]).drop(columns=["_tk"])

        logger.info("스코어링 완료: %d 종목 (sector_neutral=%s)", len(result), sector_neutral)
        return result
