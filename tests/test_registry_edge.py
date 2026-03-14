"""팩터 레지스트리 엣지 케이스 테스트."""

import pytest
import yaml

from src.factors.registry import FactorRegistry, FactorDef, CategoryDef


class TestFactorRegistryEdge:
    def _write_yaml(self, tmp_path, data):
        p = tmp_path / "factors.yaml"
        with open(p, "w", encoding="utf-8") as f:
            yaml.dump(data, f)
        return str(p)

    def test_empty_categories(self, tmp_path):
        """카테고리 없는 YAML."""
        path = self._write_yaml(tmp_path, {"categories": {}})
        reg = FactorRegistry(path)
        assert len(reg.categories) == 0
        assert reg.all_factor_names() == []

    def test_null_category_value(self, tmp_path):
        """카테고리 값이 None인 경우."""
        path = self._write_yaml(tmp_path, {
            "categories": {"value": None}
        })
        reg = FactorRegistry(path)
        assert len(reg.categories) == 1
        assert len(reg.categories[0].factors) == 0

    def test_weight_normalization(self, tmp_path):
        """가중치 합 ≠ 1 → 자동 정규화."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {"weight": 0.5, "factors": [{"name": "pe", "weight": 1.0}]},
                "quality": {"weight": 0.5, "factors": [{"name": "roe", "weight": 1.0}]},
                "risk": {"weight": 0.5, "factors": [{"name": "vol", "weight": 1.0}]},
            }
        })
        reg = FactorRegistry(path)
        total = sum(c.weight for c in reg.categories)
        assert abs(total - 1.0) < 0.01

    def test_factor_weight_normalization(self, tmp_path):
        """팩터 가중치 합 ≠ 1 → 자동 정규화."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {
                    "weight": 1.0,
                    "factors": [
                        {"name": "pe", "weight": 0.3},
                        {"name": "pb", "weight": 0.3},
                    ]
                }
            }
        })
        reg = FactorRegistry(path)
        fw_sum = sum(f.weight for f in reg.categories[0].factors)
        assert abs(fw_sum - 1.0) < 0.01

    def test_invalid_direction_corrected(self, tmp_path):
        """잘못된 direction → desc로 대체."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {
                    "weight": 1.0,
                    "factors": [
                        {"name": "pe", "weight": 1.0, "direction": "invalid"}
                    ]
                }
            }
        })
        reg = FactorRegistry(path)
        assert reg.categories[0].factors[0].direction == "desc"

    def test_get_category_found(self, tmp_path):
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {"weight": 1.0, "factors": [{"name": "pe", "weight": 1.0}]},
            }
        })
        reg = FactorRegistry(path)
        cat = reg.get_category("value")
        assert cat is not None
        assert cat.name == "value"

    def test_get_category_not_found(self, tmp_path):
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {"weight": 1.0, "factors": []},
            }
        })
        reg = FactorRegistry(path)
        assert reg.get_category("nonexistent") is None

    def test_factor_none_in_list_skipped(self, tmp_path):
        """팩터 리스트에 None 포함 → 무시."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {
                    "weight": 1.0,
                    "factors": [
                        {"name": "pe", "weight": 0.5},
                        None,
                        {"name": "pb", "weight": 0.5},
                    ]
                }
            }
        })
        reg = FactorRegistry(path)
        assert len(reg.categories[0].factors) == 2

    def test_factor_missing_name_skipped(self, tmp_path):
        """name 없는 팩터 → 무시."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {
                    "weight": 1.0,
                    "factors": [
                        {"name": "pe", "weight": 0.5},
                        {"weight": 0.5},  # name 누락
                    ]
                }
            }
        })
        reg = FactorRegistry(path)
        assert len(reg.categories[0].factors) == 1

    def test_default_direction_desc(self, tmp_path):
        """direction 미지정 → desc."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {
                    "weight": 1.0,
                    "factors": [{"name": "pe", "weight": 1.0}]
                }
            }
        })
        reg = FactorRegistry(path)
        assert reg.categories[0].factors[0].direction == "desc"

    def test_asc_direction_preserved(self, tmp_path):
        """asc direction 유지."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "risk": {
                    "weight": 1.0,
                    "factors": [{"name": "vol", "weight": 1.0, "direction": "asc"}]
                }
            }
        })
        reg = FactorRegistry(path)
        assert reg.categories[0].factors[0].direction == "asc"

    def test_all_factor_names(self, tmp_path):
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {"weight": 0.5, "factors": [{"name": "pe"}, {"name": "pb"}]},
                "quality": {"weight": 0.5, "factors": [{"name": "roe"}]},
            }
        })
        reg = FactorRegistry(path)
        names = reg.all_factor_names()
        assert set(names) == {"pe", "pb", "roe"}

    def test_normalization_config(self, tmp_path):
        path = self._write_yaml(tmp_path, {
            "normalization": {"method": "percentile", "winsorize": True},
            "categories": {},
        })
        reg = FactorRegistry(path)
        assert reg.normalization["method"] == "percentile"

    def test_zero_weight_categories(self, tmp_path):
        """모든 카테고리 weight=0 → 정규화 불가 시 원본 유지."""
        path = self._write_yaml(tmp_path, {
            "categories": {
                "value": {"weight": 0, "factors": [{"name": "pe", "weight": 1.0}]},
            }
        })
        reg = FactorRegistry(path)
        # weight 0 → 정규화 건너뜀 (cat_weight_sum=0이면 나누기 안 함)
        assert reg.categories[0].weight == 0
