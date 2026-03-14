"""보유 종목 평가 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.scoring.holdings import upside_label, recommend_qty


# ── upside_label ─────────────────────────────────────────────────────

class TestUpsideLabel:
    @pytest.mark.parametrize("score,expected", [
        (65.0, "매우 높음"),
        (70.0, "매우 높음"),
        (100.0, "매우 높음"),
        (60.0, "높음"),
        (64.9, "높음"),
        (55.0, "보통"),
        (59.9, "보통"),
        (50.0, "낮음"),
        (54.9, "낮음"),
        (49.9, "매우 낮음"),
        (0.0, "매우 낮음"),
        (-10.0, "매우 낮음"),
    ])
    def test_boundaries(self, score, expected):
        assert upside_label(score) == expected


# ── recommend_qty ────────────────────────────────────────────────────

class TestRecommendQty:
    def test_high_score_high_timing(self):
        """composite 70+ → s=3, timing=3 → s=6 → '5주'"""
        result = recommend_qty(70.0, 3)
        assert result == "5주"

    def test_below_55_zero_timing(self):
        """composite < 55 → s=0, timing=0 → '-'"""
        assert recommend_qty(54.9, 0) == "-"

    def test_score_55_timing_2(self):
        """composite=55 → s=0, timing=2 → s=2 → '1주'"""
        assert recommend_qty(55.0, 2) == "1주"

    def test_score_62_5_timing_0(self):
        """composite=62.5 → s=1.5, timing=0 → s=1.5 → '-'"""
        assert recommend_qty(62.5, 0) == "-"

    def test_score_62_5_timing_1(self):
        """composite=62.5 → s=1.5, timing=1 → s=2.5 → '1주'"""
        assert recommend_qty(62.5, 1) == "1주"

    def test_score_70_timing_0(self):
        """composite=70 → s=3, timing=0 → s=3 → '2주'"""
        assert recommend_qty(70.0, 0) == "2주"

    def test_score_70_timing_1(self):
        """composite=70 → s=3, timing=1 → s=4 → '3주'"""
        assert recommend_qty(70.0, 1) == "3주"

    def test_score_0_timing_0(self):
        assert recommend_qty(0.0, 0) == "-"

    def test_negative_score(self):
        assert recommend_qty(-10.0, 0) == "-"

    def test_negative_timing(self):
        """timing이 음수인 경우도 처리"""
        result = recommend_qty(65.0, -2)
        # s = 2.0 + (-2) = 0 → "-"
        assert result == "-"

    def test_linear_interpolation_continuity(self):
        """cliff-effect가 없는 연속적인 보간 확인"""
        qty_64_9 = recommend_qty(64.9, 2)
        qty_65_0 = recommend_qty(65.0, 2)
        # 이전 계단식에서는 1점 급변, 선형 보간에서는 거의 동일
        # 64.9: s = (64.9-55)/15*3 + 2 = 1.98 + 2 = 3.98
        # 65.0: s = (65.0-55)/15*3 + 2 = 2.00 + 2 = 4.00
        # 둘 다 '3주' 범위
        assert qty_64_9 == qty_65_0 or abs(
            {"5주": 5, "3주": 3, "2주": 2, "1주": 1, "-": 0}.get(qty_64_9, 0) -
            {"5주": 5, "3주": 3, "2주": 2, "1주": 1, "-": 0}.get(qty_65_0, 0)
        ) <= 2  # 최대 1단계 차이
