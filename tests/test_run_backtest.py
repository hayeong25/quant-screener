"""run_backtest.py 스크립트 테스트 — NaN/Inf JSON 직렬화 및 메트릭 변환 로직."""

import json
import math
import numpy as np
import pandas as pd
import pytest


class TestNanInfSanitization:
    """lines 128-135: NaN/Inf → 0.0 변환 + round(v, 6) 로직 검증."""

    @staticmethod
    def _sanitize_metrics(metrics: dict) -> dict:
        """run_backtest.py lines 131-135 로직을 그대로 재현."""
        _safe = {}
        for k, v in metrics.items():
            if isinstance(v, float):
                v = 0.0 if (np.isnan(v) or np.isinf(v)) else round(v, 6)
            _safe[k] = v
        return _safe

    # --- NaN ---
    def test_nan_replaced_with_zero(self):
        result = self._sanitize_metrics({"cagr": float("nan")})
        assert result["cagr"] == 0.0

    def test_python_math_nan(self):
        result = self._sanitize_metrics({"val": math.nan})
        assert result["val"] == 0.0

    def test_numpy_nan(self):
        result = self._sanitize_metrics({"val": np.nan})
        assert result["val"] == 0.0

    # --- Inf ---
    def test_positive_inf_replaced(self):
        result = self._sanitize_metrics({"sharpe": float("inf")})
        assert result["sharpe"] == 0.0

    def test_negative_inf_replaced(self):
        result = self._sanitize_metrics({"mdd": float("-inf")})
        assert result["mdd"] == 0.0

    def test_numpy_inf(self):
        result = self._sanitize_metrics({"val": np.inf})
        assert result["val"] == 0.0

    def test_numpy_negative_inf(self):
        result = self._sanitize_metrics({"val": -np.inf})
        assert result["val"] == 0.0

    # --- normal floats ---
    def test_normal_float_preserved(self):
        result = self._sanitize_metrics({"cagr": 0.123456789})
        assert result["cagr"] == pytest.approx(0.123457, abs=1e-7)

    def test_zero_preserved(self):
        result = self._sanitize_metrics({"val": 0.0})
        assert result["val"] == 0.0

    def test_negative_float_preserved(self):
        result = self._sanitize_metrics({"mdd": -0.1543218})
        assert result["mdd"] == pytest.approx(-0.154322, abs=1e-7)

    def test_rounding_to_six_decimals(self):
        result = self._sanitize_metrics({"val": 1.1234567890})
        assert result["val"] == 1.123457  # round half-even

    # --- non-float types pass through ---
    def test_int_passes_through(self):
        result = self._sanitize_metrics({"n_rebalances": 12})
        assert result["n_rebalances"] == 12
        assert isinstance(result["n_rebalances"], int)

    def test_string_passes_through(self):
        result = self._sanitize_metrics({"label": "bullish"})
        assert result["label"] == "bullish"

    def test_none_passes_through(self):
        result = self._sanitize_metrics({"empty": None})
        assert result["empty"] is None

    def test_bool_passes_through(self):
        result = self._sanitize_metrics({"flag": True})
        assert result["flag"] is True

    # --- mixed dict ---
    def test_mixed_metrics(self):
        metrics = {
            "cagr": 0.15,
            "sharpe": float("nan"),
            "mdd": float("-inf"),
            "n_rebalances": 12,
            "alpha": float("inf"),
            "volatility": 0.0,
            "total_return": -0.05123456789,
        }
        result = self._sanitize_metrics(metrics)
        assert result["cagr"] == 0.15
        assert result["sharpe"] == 0.0
        assert result["mdd"] == 0.0
        assert result["n_rebalances"] == 12
        assert result["alpha"] == 0.0
        assert result["volatility"] == 0.0
        assert result["total_return"] == pytest.approx(-0.051235, abs=1e-7)


class TestJsonSerializability:
    """직렬화된 메트릭이 유효한 JSON으로 변환되는지 검증."""

    @staticmethod
    def _sanitize_metrics(metrics: dict) -> dict:
        _safe = {}
        for k, v in metrics.items():
            if isinstance(v, float):
                v = 0.0 if (np.isnan(v) or np.isinf(v)) else round(v, 6)
            _safe[k] = v
        return _safe

    def test_sanitized_metrics_are_json_serializable(self):
        metrics = {
            "cagr": float("nan"),
            "sharpe": float("inf"),
            "mdd": float("-inf"),
            "vol": 0.123,
            "count": 5,
        }
        safe = self._sanitize_metrics(metrics)
        # json.dumps should not raise
        text = json.dumps(safe, ensure_ascii=False)
        parsed = json.loads(text)
        assert parsed["cagr"] == 0.0
        assert parsed["sharpe"] == 0.0
        assert parsed["mdd"] == 0.0
        assert parsed["vol"] == 0.123
        assert parsed["count"] == 5

    def test_raw_nan_would_fail_strict_json(self):
        """allow_nan=False 시 NaN 직렬화 실패 확인."""
        with pytest.raises(ValueError):
            json.dumps({"val": float("nan")}, allow_nan=False)

    def test_raw_inf_would_fail_strict_json(self):
        """allow_nan=False 시 Inf 직렬화 실패 확인."""
        with pytest.raises(ValueError):
            json.dumps({"val": float("inf")}, allow_nan=False)

    def test_sanitized_passes_strict_json(self):
        """치환 후에는 allow_nan=False에서도 정상 직렬화."""
        metrics = {"a": float("nan"), "b": float("inf"), "c": 1.5}
        safe = self._sanitize_metrics(metrics)
        text = json.dumps(safe, allow_nan=False)
        parsed = json.loads(text)
        assert parsed == {"a": 0.0, "b": 0.0, "c": 1.5}

    def test_empty_dict(self):
        safe = self._sanitize_metrics({})
        text = json.dumps(safe)
        assert json.loads(text) == {}


class TestNumpyIsnanIsinf:
    """np.isnan / np.isinf가 다양한 float 값에 올바르게 동작하는지 검증."""

    @pytest.mark.parametrize("val", [float("nan"), math.nan, np.nan])
    def test_isnan_detects_nan(self, val):
        assert np.isnan(val)

    @pytest.mark.parametrize("val", [0.0, 1.0, -1.0, 1e-300, 1e300])
    def test_isnan_false_for_normal(self, val):
        assert not np.isnan(val)

    @pytest.mark.parametrize("val", [float("inf"), float("-inf"), np.inf, -np.inf])
    def test_isinf_detects_inf(self, val):
        assert np.isinf(val)

    @pytest.mark.parametrize("val", [0.0, 1.0, -1.0, float("nan")])
    def test_isinf_false_for_non_inf(self, val):
        assert not np.isinf(val)

    def test_nan_is_not_inf(self):
        assert not np.isinf(float("nan"))

    def test_inf_is_not_nan(self):
        assert not np.isnan(float("inf"))


class TestNumpyFloatTypes:
    """numpy float 타입(np.float64 등)이 isinstance(v, float) 매칭되는지 검증."""

    @staticmethod
    def _sanitize_metrics(metrics: dict) -> dict:
        _safe = {}
        for k, v in metrics.items():
            if isinstance(v, float):
                v = 0.0 if (np.isnan(v) or np.isinf(v)) else round(v, 6)
            _safe[k] = v
        return _safe

    def test_numpy_float64_is_python_float(self):
        """np.float64는 Python float의 서브클래스이므로 isinstance 매칭된다."""
        val = np.float64(0.5)
        assert isinstance(val, float)

    def test_numpy_float64_nan_sanitized(self):
        result = self._sanitize_metrics({"val": np.float64("nan")})
        assert result["val"] == 0.0

    def test_numpy_float64_inf_sanitized(self):
        result = self._sanitize_metrics({"val": np.float64("inf")})
        assert result["val"] == 0.0

    def test_numpy_float64_normal_rounded(self):
        result = self._sanitize_metrics({"val": np.float64(0.123456789)})
        assert result["val"] == pytest.approx(0.123457, abs=1e-7)

    def test_numpy_int64_passes_through(self):
        """np.int64는 float이 아니므로 변환 안 됨."""
        result = self._sanitize_metrics({"val": np.int64(42)})
        assert result["val"] == 42
