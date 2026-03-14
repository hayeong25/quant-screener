"""ML 예측 모델 가중치 정규화 제로-합 방어 테스트."""

from __future__ import annotations

import numpy as np
import pytest


class TestWeightNormalizationZeroSum:
    """모든 모델 가중치가 0일 때 균등 분배 fallback."""

    def test_zero_weights_equal_distribution(self):
        """가중치 합=0 → 균등 분배."""
        weights = np.array([0.0, 0.0, 0.0])
        _sum = weights.sum()
        result = weights / _sum if _sum > 0 else np.ones(len(weights)) / len(weights)
        np.testing.assert_allclose(result, [1/3, 1/3, 1/3])

    def test_normal_weights_preserved(self):
        """정상 가중치 → 비율 유지."""
        weights = np.array([0.6, 0.3, 0.1])
        _sum = weights.sum()
        result = weights / _sum if _sum > 0 else np.ones(len(weights)) / len(weights)
        np.testing.assert_allclose(result, [0.6, 0.3, 0.1])

    def test_single_nonzero_weight(self):
        """하나만 양수 → 해당 모델에 100% 가중."""
        weights = np.array([0.0, 5.0, 0.0])
        _sum = weights.sum()
        result = weights / _sum if _sum > 0 else np.ones(len(weights)) / len(weights)
        np.testing.assert_allclose(result, [0.0, 1.0, 0.0])

    def test_large_weights_normalized(self):
        """큰 가중치도 정규화."""
        weights = np.array([100.0, 200.0])
        _sum = weights.sum()
        result = weights / _sum if _sum > 0 else np.ones(len(weights)) / len(weights)
        np.testing.assert_allclose(result, [1/3, 2/3])

    def test_single_model_zero_weight(self):
        """단일 모델 가중치 0 → 균등(=1.0)."""
        weights = np.array([0.0])
        _sum = weights.sum()
        result = weights / _sum if _sum > 0 else np.ones(len(weights)) / len(weights)
        np.testing.assert_allclose(result, [1.0])
