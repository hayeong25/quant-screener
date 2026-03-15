"""_calc_turnover 및 _clamp_weights 정확성 테스트."""

from __future__ import annotations

import pytest
from src.backtest.engine import BacktestEngine
from src.feedback.optimizer import _clamp_weights


class TestCalcTurnover:
    """포트폴리오 회전율 계산 정확성."""

    def test_no_change(self):
        old = {"A": 0.5, "B": 0.5}
        assert BacktestEngine._calc_turnover(old, old) == 0.0

    def test_full_turnover(self):
        """완전히 다른 포트폴리오 → turnover = 1.0."""
        old = {"A": 0.5, "B": 0.5}
        new = {"C": 0.5, "D": 0.5}
        assert abs(BacktestEngine._calc_turnover(old, new) - 1.0) < 1e-10

    def test_first_buy(self):
        """현금 → 포트폴리오 = 편도 turnover 0.5."""
        old = {}
        new = {"A": 0.5, "B": 0.5}
        assert abs(BacktestEngine._calc_turnover(old, new) - 0.5) < 1e-10

    def test_partial_rebalance(self):
        """일부 변경 → 0 < turnover < 1."""
        old = {"A": 0.5, "B": 0.5}
        new = {"A": 0.7, "B": 0.3}
        turnover = BacktestEngine._calc_turnover(old, new)
        assert 0 < turnover < 1
        assert abs(turnover - 0.2) < 1e-10  # |0.2| + |-0.2| / 2


class TestClampWeightsConvergence:
    """_clamp_weights 반복 수렴 테스트."""

    def test_extreme_change_clamped(self):
        """극단적 변경도 max_change 이내로 제한."""
        baseline = {"a": 0.2, "b": 0.2, "c": 0.2, "d": 0.2, "e": 0.2}
        new = {"a": 0.9, "b": 0.025, "c": 0.025, "d": 0.025, "e": 0.025}
        result = _clamp_weights(new, baseline, max_change=0.05)
        for k in result:
            assert abs(result[k] - baseline[k]) <= 0.05 + 1e-6, \
                f"{k}: change={result[k] - baseline[k]:+.4f} exceeds ±0.05"

    def test_sum_equals_one(self):
        """결과 합계는 항상 1.0."""
        baseline = {"x": 0.3, "y": 0.3, "z": 0.4}
        new = {"x": 0.1, "y": 0.8, "z": 0.1}
        result = _clamp_weights(new, baseline, max_change=0.1)
        assert abs(sum(result.values()) - 1.0) < 1e-6

    def test_no_change_needed(self):
        """변경 없으면 원본 유지."""
        baseline = {"a": 0.5, "b": 0.5}
        result = _clamp_weights(baseline, baseline, max_change=0.05)
        for k in baseline:
            assert abs(result[k] - baseline[k]) < 1e-6

    def test_minimum_weight_floor(self):
        """가중치 하한 0.01 적용."""
        baseline = {"a": 0.02, "b": 0.98}
        new = {"a": 0.0, "b": 1.0}
        result = _clamp_weights(new, baseline, max_change=0.05)
        assert result["a"] >= 0.009  # 정규화 후 미세 감소 허용
