"""설정 파일과 코드 기본값 일관성 검증 테스트."""

from pathlib import Path

import yaml
import pytest


CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class TestScoringBlendDefaults:
    """auto_screener.py & optimizer.py 기본값이 universe.yaml과 일치하는지 검증."""

    def test_auto_screener_defaults_match_yaml(self):
        """auto_screener.py의 scoring blend 기본값이 universe.yaml과 일치."""
        import ast

        uni = _load_yaml("universe.yaml")
        scoring = uni.get("scoring", {})
        yaml_fw = scoring.get("factor_weight")
        yaml_tw = scoring.get("trend_weight")
        yaml_ur = scoring.get("uptrend_ratio")

        assert yaml_fw is not None, "universe.yaml에 factor_weight 없음"
        assert yaml_tw is not None, "universe.yaml에 trend_weight 없음"
        assert yaml_ur is not None, "universe.yaml에 uptrend_ratio 없음"

        # auto_screener.py 소스에서 기본값 추출
        screener_path = Path(__file__).resolve().parent.parent / "scripts" / "auto_screener.py"
        src = screener_path.read_text(encoding="utf-8")

        # factor_weight 기본값
        assert f'get("factor_weight", {yaml_fw})' in src, (
            f"auto_screener.py factor_weight 기본값이 YAML({yaml_fw})과 불일치"
        )
        assert f'get("trend_weight", {yaml_tw})' in src, (
            f"auto_screener.py trend_weight 기본값이 YAML({yaml_tw})과 불일치"
        )
        assert f'get("uptrend_ratio", {yaml_ur})' in src, (
            f"auto_screener.py uptrend_ratio 기본값이 YAML({yaml_ur})과 불일치"
        )

    def test_optimizer_baseline_matches_yaml(self):
        """optimizer.py의 baseline scoring_blend가 universe.yaml과 일치."""
        uni = _load_yaml("universe.yaml")
        scoring = uni.get("scoring", {})
        yaml_fw = scoring.get("factor_weight")
        yaml_tw = scoring.get("trend_weight")

        from src.feedback.optimizer import _load_baseline_weights

        # optimizer 기본값 로드
        baseline = _load_baseline_weights(str(CONFIG_DIR))
        blend = baseline.get("scoring_blend", {})
        opt_fw = blend.get("factor_weight")
        opt_tw = blend.get("trend_weight")

        assert abs(opt_fw - yaml_fw) < 1e-6, (
            f"optimizer baseline factor_weight({opt_fw}) != YAML({yaml_fw})"
        )
        assert abs(opt_tw - yaml_tw) < 1e-6, (
            f"optimizer baseline trend_weight({opt_tw}) != YAML({yaml_tw})"
        )

    def test_factor_weights_sum(self):
        """factors YAML 파일들의 카테고리 가중치 합이 1.0."""
        for fname in ["factors.yaml", "factors_kr.yaml", "factors_conservative.yaml"]:
            path = CONFIG_DIR / fname
            if not path.exists():
                continue
            cfg = _load_yaml(fname)
            categories = cfg.get("categories", {})
            if isinstance(categories, dict):
                total = sum(v.get("weight", 0) for v in categories.values())
            else:
                total = sum(c.get("weight", 0) for c in categories)
            assert abs(total - 1.0) < 0.01, (
                f"{fname} 카테고리 가중치 합 {total:.4f} != 1.00"
            )

    def test_blend_sum_is_080(self):
        """scoring blend 가중치 합이 0.80."""
        uni = _load_yaml("universe.yaml")
        scoring = uni.get("scoring", {})
        fw = scoring.get("factor_weight", 0)
        tw = scoring.get("trend_weight", 0)
        assert abs(fw + tw - 0.80) < 0.01, (
            f"blend 합 {fw + tw:.2f} != 0.80"
        )
