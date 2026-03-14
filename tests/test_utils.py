"""src/utils.py 단위 테스트."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

import numpy as np

from src.utils import atomic_csv_write, atomic_json_write


# ── atomic_json_write ───────────────────────────────────────────────


class TestAtomicJsonWrite:
    """atomic_json_write 함수 테스트."""

    def test_basic_write(self, tmp_path: Path) -> None:
        """정상적으로 JSON 파일이 작성되는지 확인."""
        target = tmp_path / "out.json"
        data = {"key": "value", "num": 42}
        atomic_json_write(target, data)

        assert target.exists()
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded == data

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        """부모 디렉토리가 없으면 자동 생성."""
        target = tmp_path / "a" / "b" / "out.json"
        atomic_json_write(target, {"nested": True})
        assert target.exists()

    def test_overwrites_existing(self, tmp_path: Path) -> None:
        """기존 파일을 원자적으로 덮어쓰기."""
        target = tmp_path / "out.json"
        atomic_json_write(target, {"v": 1})
        atomic_json_write(target, {"v": 2})

        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded["v"] == 2

    def test_unicode_content(self, tmp_path: Path) -> None:
        """한국어 등 유니코드가 ensure_ascii=False로 저장."""
        target = tmp_path / "out.json"
        data = {"이름": "테스트", "값": 123}
        atomic_json_write(target, data)

        text = target.read_text(encoding="utf-8")
        assert "이름" in text  # ensure_ascii=False 확인
        loaded = json.loads(text)
        assert loaded["이름"] == "테스트"

    def test_no_temp_file_on_success(self, tmp_path: Path) -> None:
        """성공 시 임시 파일이 남아있지 않아야 한다."""
        target = tmp_path / "out.json"
        atomic_json_write(target, {"ok": True})

        files = list(tmp_path.iterdir())
        assert len(files) == 1
        assert files[0].name == "out.json"

    def test_no_temp_file_on_failure(self, tmp_path: Path) -> None:
        """실패 시 임시 파일이 정리되어야 한다."""

        class BadData:
            """json.dump에서 TypeError를 유발하는 객체."""

        target = tmp_path / "out.json"
        with pytest.raises(TypeError):
            atomic_json_write(target, {"bad": BadData()})

        # 임시 파일이 남아있지 않아야 함
        assert not target.exists()
        tmp_files = [f for f in tmp_path.iterdir() if f.suffix == ".tmp"]
        assert len(tmp_files) == 0

    def test_original_preserved_on_failure(self, tmp_path: Path) -> None:
        """실패 시 원본 파일이 보존되어야 한다."""

        class BadData:
            """json.dump에서 TypeError를 유발하는 객체."""

        target = tmp_path / "out.json"
        atomic_json_write(target, {"original": True})

        with pytest.raises(TypeError):
            atomic_json_write(target, {"bad": BadData()})

        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded == {"original": True}

    def test_numpy_float64(self, tmp_path: Path) -> None:
        """np.float64 값이 정상 직렬화."""
        target = tmp_path / "out.json"
        atomic_json_write(target, {"val": np.float64(3.14)})
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert abs(loaded["val"] - 3.14) < 1e-6

    def test_numpy_int64(self, tmp_path: Path) -> None:
        """np.int64 값이 정상 직렬화."""
        target = tmp_path / "out.json"
        atomic_json_write(target, {"val": np.int64(42)})
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded["val"] == 42

    def test_nan_becomes_null(self, tmp_path: Path) -> None:
        """NaN → null 직렬화."""
        target = tmp_path / "out.json"
        atomic_json_write(target, {"val": float("nan"), "np_nan": np.nan})
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded["val"] is None
        assert loaded["np_nan"] is None

    def test_inf_becomes_null(self, tmp_path: Path) -> None:
        """inf → null 직렬화."""
        target = tmp_path / "out.json"
        atomic_json_write(target, {"val": float("inf"), "neg": float("-inf")})
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded["val"] is None
        assert loaded["neg"] is None

    def test_numpy_bool(self, tmp_path: Path) -> None:
        """np.bool_ 값이 정상 직렬화."""
        target = tmp_path / "out.json"
        atomic_json_write(target, {"val": np.bool_(True)})
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded["val"] is True

    def test_nested_nan_sanitized(self, tmp_path: Path) -> None:
        """중첩 dict/list 내부 NaN도 null로 변환."""
        target = tmp_path / "out.json"
        data = {"a": [1, float("nan"), 3], "b": {"c": np.float64("inf")}}
        atomic_json_write(target, data)
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded["a"] == [1, None, 3]
        assert loaded["b"]["c"] is None


# ── atomic_csv_write ────────────────────────────────────────────────


class TestAtomicCsvWrite:
    """atomic_csv_write 함수 테스트."""

    def test_basic_write(self, tmp_path: Path) -> None:
        """정상적으로 CSV 파일이 작성되는지 확인."""
        target = tmp_path / "out.csv"
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        atomic_csv_write(target, df)

        assert target.exists()
        loaded = pd.read_csv(target)
        assert list(loaded.columns) == ["a", "b"]
        assert len(loaded) == 2

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        """부모 디렉토리가 없으면 자동 생성."""
        target = tmp_path / "x" / "y" / "out.csv"
        df = pd.DataFrame({"col": [1]})
        atomic_csv_write(target, df)
        assert target.exists()

    def test_overwrites_existing(self, tmp_path: Path) -> None:
        """기존 파일을 원자적으로 덮어쓰기."""
        target = tmp_path / "out.csv"
        atomic_csv_write(target, pd.DataFrame({"v": [1]}))
        atomic_csv_write(target, pd.DataFrame({"v": [2]}))

        loaded = pd.read_csv(target)
        assert loaded["v"].iloc[0] == 2

    def test_utf8_bom_default(self, tmp_path: Path) -> None:
        """기본 인코딩이 utf-8-sig (BOM 포함)인지 확인."""
        target = tmp_path / "out.csv"
        df = pd.DataFrame({"종목": ["삼성전자"]})
        atomic_csv_write(target, df)

        raw = target.read_bytes()
        assert raw[:3] == b"\xef\xbb\xbf"  # UTF-8 BOM

    def test_custom_encoding(self, tmp_path: Path) -> None:
        """encoding 파라미터로 인코딩 변경 가능."""
        target = tmp_path / "out.csv"
        df = pd.DataFrame({"a": [1]})
        atomic_csv_write(target, df, encoding="utf-8")

        raw = target.read_bytes()
        assert raw[:3] != b"\xef\xbb\xbf"  # BOM 없음

    def test_empty_dataframe(self, tmp_path: Path) -> None:
        """빈 DataFrame도 정상적으로 작성."""
        target = tmp_path / "out.csv"
        df = pd.DataFrame(columns=["a", "b"])
        atomic_csv_write(target, df)

        loaded = pd.read_csv(target)
        assert len(loaded) == 0
        assert list(loaded.columns) == ["a", "b"]

    def test_no_temp_file_on_success(self, tmp_path: Path) -> None:
        """성공 시 임시 파일이 남아있지 않아야 한다."""
        target = tmp_path / "out.csv"
        atomic_csv_write(target, pd.DataFrame({"x": [1]}))

        files = list(tmp_path.iterdir())
        assert len(files) == 1
