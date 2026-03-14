"""팩터 레지스트리 YAML 기본값 방어 테스트."""

from __future__ import annotations

import pytest
import yaml

from src.factors.registry import FactorRegistry


def _make_registry(raw: dict, tmp_path) -> FactorRegistry:
    """dict → 임시 YAML → FactorRegistry."""
    cfg_file = tmp_path / "factors.yaml"
    cfg_file.write_text(yaml.dump(raw, allow_unicode=True), encoding="utf-8")
    return FactorRegistry(str(cfg_file))


class TestFactorRegistryDefaults:
    """팩터 정의에서 weight/direction 누락 시 기본값."""

    def test_missing_weight_uses_default(self, tmp_path):
        """weight 누락 → 기본값 1.0."""
        raw = {
            "categories": {
                "test_cat": {
                    "weight": 0.5,
                    "factors": [
                        {"name": "pe_ratio"},  # weight/direction 누락
                    ],
                }
            }
        }
        reg = _make_registry(raw, tmp_path)
        assert len(reg.categories) == 1
        factor = reg.categories[0].factors[0]
        assert factor.name == "pe_ratio"
        assert factor.weight == 1.0  # 기본값
        assert factor.direction == "desc"  # 기본값

    def test_partial_factor_definition(self, tmp_path):
        """일부 필드만 있는 팩터 정의 (가중치 정규화 적용됨)."""
        raw = {
            "categories": {
                "value": {
                    "weight": 1.0,
                    "factors": [
                        {"name": "pe_ratio", "weight": 0.6},  # direction 누락
                        {"name": "pb_ratio", "direction": "asc"},  # weight 누락
                    ],
                }
            }
        }
        reg = _make_registry(raw, tmp_path)
        factors = reg.categories[0].factors
        # 가중치 정규화: 0.6 + 1.0 = 1.6 → 0.6/1.6 ≈ 0.375, 1.0/1.6 ≈ 0.625
        assert abs(factors[0].weight - 0.375) < 0.01
        assert factors[0].direction == "desc"  # 기본값
        assert abs(factors[1].weight - 0.625) < 0.01
        assert factors[1].direction == "asc"

    def test_none_factor_skipped(self, tmp_path):
        """None 팩터 → 건너뜀."""
        raw = {
            "categories": {
                "value": {
                    "weight": 0.3,
                    "factors": [None, {"name": "pe_ratio"}],
                }
            }
        }
        reg = _make_registry(raw, tmp_path)
        assert len(reg.categories[0].factors) == 1

    def test_empty_categories(self, tmp_path):
        """빈 카테고리 → 정상 초기화."""
        reg = _make_registry({"categories": {}}, tmp_path)
        assert len(reg.categories) == 0

    def test_missing_name_skipped(self, tmp_path):
        """name 없는 팩터 → 건너뜀."""
        raw = {
            "categories": {
                "test": {
                    "weight": 0.5,
                    "factors": [{"weight": 0.5, "direction": "desc"}],
                }
            }
        }
        reg = _make_registry(raw, tmp_path)
        assert len(reg.categories[0].factors) == 0
