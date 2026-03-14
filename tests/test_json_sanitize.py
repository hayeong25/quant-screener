"""JSON 직렬화 안전성 통합 테스트 — 파이프라인 출력 경로."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import atomic_json_write, _sanitize_for_json


class TestSanitizeForJson:
    """_sanitize_for_json 함수 직접 테스트."""

    def test_nested_dict_with_numpy(self):
        """중첩 dict 내 numpy 타입 변환."""
        data = {
            "score": np.float64(85.5),
            "count": np.int64(10),
            "active": np.bool_(True),
            "arr": np.array([1.0, 2.0]),
        }
        result = _sanitize_for_json(data)
        assert isinstance(result["score"], float)
        assert isinstance(result["count"], int)
        assert isinstance(result["active"], bool)
        assert isinstance(result["arr"], list)

    def test_nan_in_nested_list(self):
        """중첩 리스트 내 NaN → None."""
        data = {"vals": [1.0, float("nan"), 3.0, np.nan]}
        result = _sanitize_for_json(data)
        assert result["vals"] == [1.0, None, 3.0, None]

    def test_inf_in_nested_dict(self):
        """중첩 dict 내 inf → None."""
        data = {"a": {"b": float("inf"), "c": float("-inf")}}
        result = _sanitize_for_json(data)
        assert result["a"]["b"] is None
        assert result["a"]["c"] is None

    def test_mixed_types(self):
        """다양한 타입 혼합."""
        data = {
            "str": "hello",
            "int": 42,
            "float": 3.14,
            "none": None,
            "list": [1, "two", 3.0],
            "np_float": np.float64(1.5),
            "np_nan": np.float64("nan"),
        }
        result = _sanitize_for_json(data)
        assert result["str"] == "hello"
        assert result["int"] == 42
        assert result["float"] == 3.14
        assert result["none"] is None
        assert result["np_float"] == 1.5
        assert result["np_nan"] is None

    def test_empty_structures(self):
        """빈 구조체."""
        assert _sanitize_for_json({}) == {}
        assert _sanitize_for_json([]) == []
        assert _sanitize_for_json(None) is None

    def test_tuple_to_list(self):
        """튜플 → 리스트 변환."""
        result = _sanitize_for_json({"t": (1, 2, np.float64(3))})
        assert result["t"] == [1, 2, 3.0]

    def test_deeply_nested(self):
        """깊은 중첩에서도 안전 변환."""
        data = {"a": {"b": {"c": {"d": np.float64("inf")}}}}
        result = _sanitize_for_json(data)
        assert result["a"]["b"]["c"]["d"] is None

    def test_meta_like_dict(self):
        """파이프라인 meta dict 시뮬레이션."""
        meta = {
            "updated": "2026-03-14",
            "regime": {"label": "상승장", "confidence": np.float64(0.85)},
            "macro": {
                "vix_level": np.float64(18.5),
                "vix_ma20": np.float64("nan"),
                "yield_curve_spread": None,
            },
            "score_summary": {
                "composite_mean": np.float64(65.3),
                "composite_std": np.float64("inf"),
            },
        }
        result = _sanitize_for_json(meta)
        # JSON 직렬화 가능해야
        json_str = json.dumps(result, ensure_ascii=False)
        loaded = json.loads(json_str)
        assert loaded["regime"]["confidence"] == 0.85
        assert loaded["macro"]["vix_ma20"] is None
        assert loaded["score_summary"]["composite_std"] is None
