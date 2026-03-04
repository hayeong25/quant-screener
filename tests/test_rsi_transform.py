"""RSI 비선형 변환 검증 — 60이 정점, 70+는 페널티."""

import pandas as pd
import numpy as np
import pytest


class TestRsiTransform:
    """composite.py의 RSI 비선형 변환이 의도대로 동작하는지 검증."""

    def _transform_rsi(self, rsi_values):
        """composite.py의 RSI 변환 로직을 재현."""
        raw = pd.Series(rsi_values, dtype=float).copy()
        mid = (raw > 50) & (raw < 70)
        high = raw >= 70
        low = raw <= 50

        raw[mid] = (raw[mid] - 50) * (70 - raw[mid])
        raw[high] = -(raw[high] - 70) * 1.5
        raw[low] = (raw[low] - 50)
        return raw

    def test_rsi_60_is_peak(self):
        """RSI 60이 mid 구간에서 최고 변환값."""
        result = self._transform_rsi([55, 58, 60, 62, 65, 69])
        # 60 → (10)*(10) = 100 (최대)
        assert result.iloc[2] == 100.0
        # 60 양쪽으로 감소
        assert result.iloc[0] < result.iloc[2]  # 55 < 60
        assert result.iloc[4] < result.iloc[2]  # 65 < 60

    def test_rsi_60_higher_than_69(self):
        """RSI 60의 변환값이 RSI 69보다 높음 (핵심 의도)."""
        result = self._transform_rsi([60, 69])
        assert result.iloc[0] > result.iloc[1], (
            f"RSI 60 ({result.iloc[0]}) should score higher than RSI 69 ({result.iloc[1]})"
        )

    def test_rsi_70_plus_penalty(self):
        """RSI 70+ 과매수 → 음수 페널티."""
        result = self._transform_rsi([70, 75, 80])
        assert result.iloc[0] == 0.0   # 70 → -(0)*1.5 = 0
        assert result.iloc[1] < 0      # 75 → -(5)*1.5 = -7.5
        assert result.iloc[2] < result.iloc[1]  # 80 < 75 (더 큰 페널티)

    def test_rsi_50_boundary(self):
        """RSI 50 이하 → 음수 (과매도 깊이 반영)."""
        result = self._transform_rsi([30, 40, 50])
        assert result.iloc[2] == 0.0   # RSI=50 → 50-50 = 0
        assert result.iloc[1] == -10.0  # RSI=40 → 40-50 = -10
        assert result.iloc[0] == -20.0  # RSI=30 → 30-50 = -20
        # 과매도가 깊을수록 더 낮은 점수
        assert result.iloc[0] < result.iloc[1] < result.iloc[2]

    def test_rsi_symmetry_around_60(self):
        """60 중심 대칭: RSI 55와 65가 동일한 변환값."""
        result = self._transform_rsi([55, 65])
        # (55-50)*(70-55) = 5*15 = 75
        # (65-50)*(70-65) = 15*5 = 75
        assert result.iloc[0] == result.iloc[1] == 75.0

    def test_rsi_continuity_at_70(self):
        """70 경계에서 연속: mid(69.9) ≈ 0, high(70) = 0."""
        result = self._transform_rsi([69.9, 70.0, 70.1])
        # mid: (69.9-50)*(70-69.9) = 19.9*0.1 = 1.99
        assert result.iloc[0] == pytest.approx(1.99, abs=0.01)
        assert result.iloc[1] == 0.0
        assert result.iloc[2] == pytest.approx(-0.15, abs=0.01)

    def test_nan_handling(self):
        """NaN 값은 NaN 유지."""
        result = self._transform_rsi([60, np.nan, 70])
        assert result.iloc[0] == 100.0
        assert pd.isna(result.iloc[1])
        assert result.iloc[2] == 0.0
