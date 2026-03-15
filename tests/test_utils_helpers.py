"""src/utils.py 공통 유틸리티 함수 테스트."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import load_yaml_config, safe_read_csv, safe_float


class TestLoadYamlConfig:
    """load_yaml_config 테스트."""

    def test_valid_yaml(self, tmp_path):
        cfg = tmp_path / "test.yaml"
        cfg.write_text("key: value\nnum: 42\n", encoding="utf-8")
        result = load_yaml_config(cfg)
        assert result == {"key": "value", "num": 42}

    def test_empty_yaml(self, tmp_path):
        """빈 파일 → 빈 dict."""
        cfg = tmp_path / "empty.yaml"
        cfg.write_text("", encoding="utf-8")
        result = load_yaml_config(cfg)
        assert result == {}

    def test_null_yaml(self, tmp_path):
        """null 내용 → 빈 dict."""
        cfg = tmp_path / "null.yaml"
        cfg.write_text("null\n", encoding="utf-8")
        result = load_yaml_config(cfg)
        assert result == {}

    def test_missing_file(self, tmp_path):
        """존재하지 않는 파일 → 빈 dict."""
        result = load_yaml_config(tmp_path / "missing.yaml")
        assert result == {}

    def test_nested_config(self, tmp_path):
        cfg = tmp_path / "nested.yaml"
        cfg.write_text(
            "level1:\n  level2:\n    key: val\n",
            encoding="utf-8",
        )
        result = load_yaml_config(cfg)
        assert result["level1"]["level2"]["key"] == "val"


class TestSafeReadCsv:
    """safe_read_csv 테스트."""

    def test_valid_csv(self, tmp_path):
        csv = tmp_path / "data.csv"
        csv.write_text("a,b\n1,2\n3,4\n", encoding="utf-8-sig")
        result = safe_read_csv(csv)
        assert len(result) == 2
        assert list(result.columns) == ["a", "b"]

    def test_empty_csv(self, tmp_path):
        """빈 CSV → 빈 DataFrame."""
        csv = tmp_path / "empty.csv"
        csv.write_text("", encoding="utf-8-sig")
        result = safe_read_csv(csv)
        assert result.empty

    def test_missing_file(self, tmp_path):
        """존재하지 않는 파일 → 빈 DataFrame (FileNotFoundError 안전 처리)."""
        result = safe_read_csv(tmp_path / "nonexistent.csv")
        assert result.empty

    def test_bad_lines_skipped(self, tmp_path):
        """잘못된 행 → 건너뜀."""
        csv = tmp_path / "bad.csv"
        csv.write_text("a,b\n1,2\n1,2,3,4\n5,6\n", encoding="utf-8-sig")
        result = safe_read_csv(csv)
        assert len(result) >= 2  # 잘못된 행 건너뜀

    def test_custom_kwargs(self, tmp_path):
        """kwargs 전달."""
        csv = tmp_path / "custom.csv"
        csv.write_text("a\tb\n1\t2\n", encoding="utf-8-sig")
        result = safe_read_csv(csv, sep="\t")
        assert "a" in result.columns and "b" in result.columns


class TestSafeFloat:
    """safe_float 테스트."""

    def test_normal_values(self):
        assert safe_float(42) == 42.0
        assert safe_float(3.14) == 3.14
        assert safe_float("2.5") == 2.5

    def test_none_returns_default(self):
        assert safe_float(None) == 0.0
        assert safe_float(None, default=-1.0) == -1.0

    def test_nan_returns_default(self):
        assert safe_float(float("nan")) == 0.0
        assert safe_float(np.nan) == 0.0

    def test_string_returns_default(self):
        assert safe_float("abc") == 0.0

    def test_numpy_types(self):
        assert safe_float(np.float64(3.14)) == 3.14
        assert safe_float(np.int64(42)) == 42.0

    def test_inf_returns_default(self):
        """inf는 금융 계산에 유해하므로 default 반환."""
        assert safe_float(float("inf")) == 0.0
        assert safe_float(float("-inf")) == 0.0

    def test_custom_default(self):
        assert safe_float(None, default=50.0) == 50.0
        assert safe_float("x", default=-1.0) == -1.0
