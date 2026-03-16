"""_sanitize_for_json 확장 타입 처리 테스트."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from src.utils import _sanitize_for_json, atomic_json_write


class TestSanitizeTimestamp:
    """pd.Timestamp/Period → str 변환."""

    def test_timestamp(self):
        result = _sanitize_for_json({"ts": pd.Timestamp("2025-01-01")})
        assert isinstance(result["ts"], str)
        assert "2025" in result["ts"]
        json.dumps(result)  # should not raise

    def test_period(self):
        result = _sanitize_for_json({"p": pd.Period("2025-01", "M")})
        assert isinstance(result["p"], str)
        json.dumps(result)

    def test_nested_timestamp(self):
        data = {"outer": {"inner": pd.Timestamp("2025-06-15")}}
        result = _sanitize_for_json(data)
        assert isinstance(result["outer"]["inner"], str)
        json.dumps(result)


class TestSanitizeSet:
    """set → sorted list 변환."""

    def test_set_to_list(self):
        result = _sanitize_for_json({"s": {"b", "a", "c"}})
        assert isinstance(result["s"], list)
        assert result["s"] == ["a", "b", "c"]
        json.dumps(result)

    def test_empty_set(self):
        result = _sanitize_for_json({"s": set()})
        assert result["s"] == []

    def test_nested_set(self):
        data = {"items": [{"tags": {"x", "y"}}]}
        result = _sanitize_for_json(data)
        assert isinstance(result["items"][0]["tags"], list)
        json.dumps(result)


class TestSanitizeNaN:
    """NaN/inf → None 변환."""

    def test_nan_float(self):
        assert _sanitize_for_json(float("nan")) is None

    def test_inf_float(self):
        assert _sanitize_for_json(float("inf")) is None

    def test_neg_inf_float(self):
        assert _sanitize_for_json(float("-inf")) is None

    def test_numpy_nan(self):
        assert _sanitize_for_json(np.float64("nan")) is None

    def test_numpy_inf(self):
        assert _sanitize_for_json(np.float64("inf")) is None


class TestSanitizeNumpyTypes:
    """numpy 타입 → Python 타입."""

    def test_int64(self):
        assert _sanitize_for_json(np.int64(42)) == 42
        assert isinstance(_sanitize_for_json(np.int64(42)), int)

    def test_float64(self):
        result = _sanitize_for_json(np.float64(3.14))
        assert abs(result - 3.14) < 1e-10

    def test_bool_(self):
        assert _sanitize_for_json(np.bool_(True)) is True
        assert isinstance(_sanitize_for_json(np.bool_(True)), bool)

    def test_ndarray(self):
        result = _sanitize_for_json(np.array([1, 2, 3]))
        assert result == [1, 2, 3]
