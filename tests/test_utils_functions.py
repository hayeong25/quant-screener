"""공유 유틸리티 함수 테스트 — load_yaml_config, safe_read_csv, safe_float, atomic_csv_write."""

import json

import numpy as np
import pandas as pd
import pytest

from src.utils import (
    load_yaml_config,
    safe_read_csv,
    safe_float,
    _sanitize_for_json,
    atomic_csv_write,
    load_latest_csv,
    load_checklist_data,
)


# ── load_yaml_config ─────────────────────────────────────────────────

class TestLoadYamlConfig:
    def test_nonexistent_file(self, tmp_path):
        result = load_yaml_config(tmp_path / "does_not_exist.yaml")
        assert result == {}

    def test_empty_yaml(self, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text("", encoding="utf-8")
        result = load_yaml_config(p)
        assert result == {}

    def test_valid_yaml(self, tmp_path):
        p = tmp_path / "valid.yaml"
        p.write_text("key: value\nnum: 42", encoding="utf-8")
        result = load_yaml_config(p)
        assert result["key"] == "value"
        assert result["num"] == 42

    def test_yaml_null_content(self, tmp_path):
        p = tmp_path / "null.yaml"
        p.write_text("null", encoding="utf-8")
        result = load_yaml_config(p)
        assert result == {}

    def test_yaml_list_root(self, tmp_path):
        """리스트가 루트인 YAML — dict가 아니면 그대로 반환."""
        p = tmp_path / "list.yaml"
        p.write_text("- a\n- b", encoding="utf-8")
        result = load_yaml_config(p)
        # 함수는 yaml.safe_load(f) or {} 반환 — 리스트면 리스트 그대로
        assert result == ["a", "b"]


# ── safe_read_csv ────────────────────────────────────────────────────

class TestSafeReadCsv:
    def test_nonexistent_file(self, tmp_path):
        result = safe_read_csv(tmp_path / "nope.csv")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_empty_csv(self, tmp_path):
        p = tmp_path / "empty.csv"
        p.write_text("", encoding="utf-8")
        result = safe_read_csv(p)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_valid_csv(self, tmp_path):
        p = tmp_path / "valid.csv"
        p.write_text("a,b\n1,2\n3,4", encoding="utf-8")
        result = safe_read_csv(p)
        assert len(result) == 2
        assert list(result.columns) == ["a", "b"]

    def test_csv_with_bad_lines(self, tmp_path):
        p = tmp_path / "bad.csv"
        p.write_text("a,b\n1,2\n3,4,5,6\n7,8", encoding="utf-8")
        result = safe_read_csv(p)
        assert len(result) >= 1

    def test_csv_utf8_sig(self, tmp_path):
        """UTF-8 BOM 인코딩 CSV."""
        p = tmp_path / "bom.csv"
        p.write_bytes(b"\xef\xbb\xbfa,b\r\n1,2\r\n")
        result = safe_read_csv(p)
        assert "a" in result.columns


# ── safe_float ───────────────────────────────────────────────────────

class TestSafeFloat:
    def test_normal_float(self):
        assert safe_float(3.14) == 3.14

    def test_int(self):
        assert safe_float(42) == 42.0

    def test_string_number(self):
        assert safe_float("3.14") == 3.14

    def test_none(self):
        assert safe_float(None) == 0.0

    def test_none_custom_default(self):
        assert safe_float(None, default=-1.0) == -1.0

    def test_nan(self):
        assert safe_float(float("nan")) == 0.0

    def test_string_invalid(self):
        assert safe_float("abc") == 0.0

    def test_empty_string(self):
        assert safe_float("") == 0.0

    def test_numpy_nan(self):
        assert safe_float(np.nan) == 0.0

    def test_numpy_int(self):
        assert safe_float(np.int64(10)) == 10.0

    def test_numpy_float(self):
        assert safe_float(np.float64(2.5)) == 2.5

    def test_pd_na(self):
        assert safe_float(pd.NA) == 0.0

    def test_inf_returns_default(self):
        # inf는 금융 계산에 유해하므로 default 반환
        assert safe_float(float("inf")) == 0.0
        assert safe_float(float("-inf")) == 0.0
        assert safe_float(float("inf"), default=99.0) == 99.0


# ── _sanitize_for_json ──────────────────────────────────────────────

class TestSanitizeForJson:
    def test_dict_with_numpy(self):
        result = _sanitize_for_json({"a": np.int64(1), "b": np.float64(2.5)})
        assert result == {"a": 1, "b": 2.5}

    def test_nan_to_none(self):
        assert _sanitize_for_json(float("nan")) is None

    def test_inf_to_none(self):
        assert _sanitize_for_json(float("inf")) is None

    def test_neg_inf_to_none(self):
        assert _sanitize_for_json(float("-inf")) is None

    def test_numpy_bool(self):
        assert _sanitize_for_json(np.bool_(True)) is True

    def test_numpy_array(self):
        assert _sanitize_for_json(np.array([1, 2, 3])) == [1, 2, 3]

    def test_nested(self):
        data = {"a": [np.float64("nan"), np.int64(42)]}
        result = _sanitize_for_json(data)
        assert result["a"][0] is None
        assert result["a"][1] == 42

    def test_plain_values_passthrough(self):
        assert _sanitize_for_json("hello") == "hello"
        assert _sanitize_for_json(42) == 42
        assert _sanitize_for_json(None) is None

    def test_tuple(self):
        result = _sanitize_for_json((np.int64(1), np.float64(2.0)))
        assert result == [1, 2.0]

    def test_numpy_nan_float(self):
        assert _sanitize_for_json(np.float64("nan")) is None


# ── atomic_csv_write ─────────────────────────────────────────────────

class TestAtomicCsvWrite:
    def test_basic_write(self, tmp_path):
        p = tmp_path / "test.csv"
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        atomic_csv_write(p, df)
        result = pd.read_csv(p, encoding="utf-8-sig")
        assert len(result) == 2

    def test_creates_parent_dirs(self, tmp_path):
        p = tmp_path / "sub" / "dir" / "test.csv"
        atomic_csv_write(p, pd.DataFrame({"x": [1]}))
        assert p.exists()

    def test_empty_dataframe(self, tmp_path):
        p = tmp_path / "empty.csv"
        atomic_csv_write(p, pd.DataFrame())
        assert p.exists()

    def test_korean_content(self, tmp_path):
        p = tmp_path / "korean.csv"
        df = pd.DataFrame({"종목": ["삼성전자"], "가격": [70000]})
        atomic_csv_write(p, df)
        result = pd.read_csv(p, encoding="utf-8-sig")
        assert result["종목"].iloc[0] == "삼성전자"

    def test_overwrites(self, tmp_path):
        p = tmp_path / "overwrite.csv"
        atomic_csv_write(p, pd.DataFrame({"v": [1]}))
        atomic_csv_write(p, pd.DataFrame({"v": [2]}))
        result = pd.read_csv(p, encoding="utf-8-sig")
        assert result["v"].iloc[0] == 2

    def test_no_temp_file_left(self, tmp_path):
        p = tmp_path / "clean.csv"
        atomic_csv_write(p, pd.DataFrame({"a": [1]}))
        tmp_files = [f for f in tmp_path.iterdir() if f.suffix == ".tmp"]
        assert len(tmp_files) == 0


# ── load_latest_csv ──────────────────────────────────────────────────

class TestLoadLatestCsv:
    def test_no_files(self, tmp_path):
        result = load_latest_csv(tmp_path, "screening", "US")
        assert result.empty

    def test_loads_latest(self, tmp_path):
        # 오래된 파일
        old = tmp_path / "screening_US_20250101.csv"
        old.write_text("ticker,score\nAAPL,60", encoding="utf-8-sig")
        # 최신 파일
        new = tmp_path / "screening_US_20250310.csv"
        new.write_text("ticker,score\nMSFT,70", encoding="utf-8-sig")
        result = load_latest_csv(tmp_path, "screening", "US")
        assert result["ticker"].iloc[0] == "MSFT"

    def test_kr_market(self, tmp_path):
        p = tmp_path / "factors_KR_20250301.csv"
        p.write_text("ticker,pe\n005930.KS,10", encoding="utf-8-sig")
        result = load_latest_csv(tmp_path, "factors", "KR")
        assert len(result) == 1

    def test_corrupted_csv(self, tmp_path):
        p = tmp_path / "screening_US_20250301.csv"
        p.write_bytes(b"\x00\x01\x02\x03")
        result = load_latest_csv(tmp_path, "screening", "US")
        assert isinstance(result, pd.DataFrame)


# ── load_checklist_data ──────────────────────────────────────────────

class TestLoadChecklistData:
    def test_empty_dir(self, tmp_path):
        tickers, factors, trend = load_checklist_data(tmp_path, "US")
        assert tickers is None
        assert factors == {}
        assert trend == {}

    def test_with_screening(self, tmp_path):
        p = tmp_path / "screening_US_20250301.csv"
        p.write_text("ticker,score\nAAPL,70\nMSFT,65", encoding="utf-8-sig")
        tickers, factors, trend = load_checklist_data(tmp_path, "US")
        assert tickers == {"AAPL", "MSFT"}
        assert factors == {}

    def test_with_all_data(self, tmp_path):
        (tmp_path / "screening_US_20250301.csv").write_text(
            "ticker,score\nAAPL,70", encoding="utf-8-sig"
        )
        (tmp_path / "factors_US_20250301.csv").write_text(
            "ticker,pe\nAAPL,15.0", encoding="utf-8-sig"
        )
        (tmp_path / "trend_analysis_US_20250301.csv").write_text(
            "ticker,r_squared\nAAPL,0.85", encoding="utf-8-sig"
        )
        tickers, factors, trend = load_checklist_data(tmp_path, "US")
        assert "AAPL" in tickers
        assert "AAPL" in factors
        assert "AAPL" in trend
        assert abs(factors["AAPL"]["pe"] - 15.0) < 1e-6

    def test_kr_market(self, tmp_path):
        (tmp_path / "screening_KR_20250301.csv").write_text(
            "ticker,score\n005930.KS,80", encoding="utf-8-sig"
        )
        tickers, _, _ = load_checklist_data(tmp_path, "KR")
        assert "005930.KS" in tickers

    def test_empty_csv_handled(self, tmp_path):
        (tmp_path / "screening_US_20250301.csv").write_text("", encoding="utf-8-sig")
        tickers, factors, trend = load_checklist_data(tmp_path, "US")
        assert tickers is None
