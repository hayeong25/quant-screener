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

    def score(self, factor_df: pd.DataFrame) -> pd.DataFrame:
        """팩터 DataFrame으로부터 복합 점수를 계산한다.

        Args:
            factor_df: 인덱스=ticker, 컬럼=팩터명인 DataFrame.
                       팩터명은 factors.yaml에 정의된 이름과 일치해야 한다.

        Returns:
            ticker, 카테고리별 점수, composite_score, rank 컬럼을 포함하는 DataFrame
        """
        norm_cfg = self._registry.normalization
        method = norm_cfg.get("method", "percentile")
        win_cfg = norm_cfg.get("winsorize", {})
        winsorize = win_cfg.get("enabled", True)
        lower = win_cfg.get("lower", 0.025)
        upper = win_cfg.get("upper", 0.975)

        result = pd.DataFrame(index=factor_df.index)

        composite = pd.Series(0.0, index=factor_df.index)

        for category in self._registry.categories:
            cat_score = pd.Series(0.0, index=factor_df.index)

            for factor in category.factors:
                if factor.name not in factor_df.columns:
                    logger.warning("팩터 '%s' 누락 — 건너뜀", factor.name)
                    continue

                normalized = self._normalizer.normalize(
                    factor_df[factor.name],
                    method=method,
                    winsorize=winsorize,
                    lower=lower,
                    upper=upper,
                )

                # direction 처리: asc(낮을수록 좋음)이면 점수를 반전
                if factor.direction == "asc":
                    normalized = 100 - normalized if method == "percentile" else -normalized

                cat_score += normalized * factor.weight

            result[f"score_{category.name}"] = cat_score
            composite += cat_score * category.weight

        result["composite_score"] = composite
        result["rank"] = composite.rank(ascending=False, na_option="bottom").astype(int)
        result = result.sort_values("rank")

        logger.info("스코어링 완료: %d 종목", len(result))
        return result
