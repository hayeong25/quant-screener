"""팩터 레지스트리 — config/factors.yaml 기반으로 팩터를 동적으로 관리한다."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import yaml

logger = logging.getLogger(__name__)


@dataclass
class FactorDef:
    """단일 팩터 정의."""

    name: str
    category: str           # value | momentum | quality | growth | risk
    weight: float           # 카테고리 내 가중치
    direction: str          # asc (낮을수록 좋음) | desc (높을수록 좋음)


@dataclass
class CategoryDef:
    """팩터 카테고리 정의."""

    name: str
    weight: float           # 전체 복합 점수에서의 가중치
    factors: list[FactorDef]


class FactorRegistry:
    """factors.yaml에서 팩터 설정을 읽어 관리한다."""

    def __init__(self, config_path: str = "config/factors.yaml"):
        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        self.normalization = raw.get("normalization", {})
        self.categories: list[CategoryDef] = []

        for cat_name, cat_cfg in raw.get("categories", {}).items():
            cat_cfg = cat_cfg or {}  # YAML에서 값 없는 키 → None 방어
            factors = []
            for f in cat_cfg.get("factors", []):
                if f is None or "name" not in f:
                    continue
                _dir = f.get("direction", "desc")
                if _dir not in ("asc", "desc"):
                    logger.warning("팩터 '%s' direction='%s' 잘못됨 (asc/desc만 허용) → desc 사용", f["name"], _dir)
                    _dir = "desc"
                factors.append(FactorDef(
                    name=f["name"], category=cat_name,
                    weight=f.get("weight", 1.0), direction=_dir,
                ))
            self.categories.append(
                CategoryDef(name=cat_name, weight=cat_cfg.get("weight", 0.2), factors=factors)
            )
        # 0 가중치 카테고리 경고
        for c in self.categories:
            if abs(c.weight) < 1e-10 and c.factors:
                logger.warning("카테고리 '%s' 가중치=0 (팩터 %d개가 무시됨)", c.name, len(c.factors))
        # 카테고리 가중치 합계 검증 및 정규화
        cat_weight_sum = sum(c.weight for c in self.categories)
        if abs(cat_weight_sum - 1.0) > 0.01:
            logger.warning(
                "카테고리 가중치 합계 %.3f ≠ 1.0 — 정규화 적용", cat_weight_sum
            )
            if cat_weight_sum > 0:
                for c in self.categories:
                    c.weight /= cat_weight_sum

        # 카테고리 내 팩터 가중치 합계 검증 및 정규화
        for cat in self.categories:
            fw_sum = sum(f.weight for f in cat.factors)
            if abs(fw_sum - 1.0) > 0.01:
                logger.warning(
                    "카테고리 '%s' 팩터 가중치 합계 %.3f ≠ 1.0 — 정규화 적용", cat.name, fw_sum
                )
                if fw_sum > 0:
                    for f in cat.factors:
                        f.weight /= fw_sum

        # direction 값 검증
        valid_directions = {"asc", "desc"}
        for cat in self.categories:
            for f in cat.factors:
                if f.direction not in valid_directions:
                    logger.error(
                        "팩터 '%s' direction '%s' 잘못됨 (asc/desc만 허용) — desc로 대체",
                        f.name, f.direction,
                    )
                    f.direction = "desc"

        logger.info(
            "팩터 레지스트리 로드: %d 카테고리, %d 팩터",
            len(self.categories),
            sum(len(c.factors) for c in self.categories),
        )

    def get_category(self, name: str) -> CategoryDef | None:
        """카테고리명으로 카테고리 정의를 반환한다."""
        for cat in self.categories:
            if cat.name == name:
                return cat
        return None

    def all_factor_names(self) -> list[str]:
        """모든 팩터명 리스트를 반환한다."""
        return [f.name for c in self.categories for f in c.factors]
