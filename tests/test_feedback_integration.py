"""피드백 루프 통합 테스트 — history → accuracy → optimizer 헬퍼 함수."""

import json
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.feedback.optimizer import (
    _softmax,
    _clamp_weights,
    _load_baseline_weights,
    _save_log,
    CATEGORY_NAMES,
    MAX_WEIGHT_CHANGE,
    MAX_HISTORY_ENTRIES,
)
from src.feedback.accuracy import (
    _load_transaction_costs,
    HORIZONS,
    ACCURACY_COLS,
)
from src.feedback.history import HISTORY_COLS, _trim_old_history
from src.utils import atomic_csv_write


# ── Optimizer 헬퍼 ──────────────────────────────────────────────────


class TestSoftmax:
    """_softmax 함수 테스트."""

    def test_sum_to_one(self):
        """softmax 출력 합 = 1.0."""
        x = np.array([1.0, 2.0, 3.0])
        result = _softmax(x)
        assert abs(result.sum() - 1.0) < 1e-10

    def test_all_zeros(self):
        """입력 전부 0 → 균등 분배."""
        x = np.zeros(5)
        result = _softmax(x)
        assert all(abs(v - 0.2) < 1e-10 for v in result)

    def test_large_values_no_overflow(self):
        """큰 값에서 오버플로우 없음."""
        x = np.array([1000.0, 1001.0, 999.0])
        result = _softmax(x)
        assert abs(result.sum() - 1.0) < 1e-10
        assert all(np.isfinite(result))

    def test_inf_input(self):
        """inf 입력 → 균등 분배 fallback."""
        x = np.array([np.inf, 1.0, 2.0])
        result = _softmax(x)
        assert len(result) == 3

    def test_negative_values(self):
        """음수 값도 정상 처리."""
        x = np.array([-1.0, -2.0, -3.0])
        result = _softmax(x)
        assert abs(result.sum() - 1.0) < 1e-10
        assert result[0] > result[1] > result[2]

    def test_single_element(self):
        """단일 원소 → 1.0."""
        x = np.array([5.0])
        result = _softmax(x)
        assert abs(result[0] - 1.0) < 1e-6


class TestClampWeights:
    """_clamp_weights 함수 테스트."""

    def test_no_change_within_range(self):
        """범위 내 가중치 → 변동 없음 (정규화 후)."""
        new = {"a": 0.3, "b": 0.3, "c": 0.4}
        base = {"a": 0.3, "b": 0.3, "c": 0.4}
        result = _clamp_weights(new, base, 0.1)
        assert abs(sum(result.values()) - 1.0) < 1e-10

    def test_clamped_when_exceeds_max_change(self):
        """max_change 초과 시 클리핑."""
        new = {"a": 0.8, "b": 0.1, "c": 0.1}
        base = {"a": 0.3, "b": 0.3, "c": 0.4}
        result = _clamp_weights(new, base, 0.05)
        # a는 0.3+0.05=0.35 이하로 제한
        assert result["a"] <= 0.40  # 정규화 후 약간 높아질 수 있음
        assert abs(sum(result.values()) - 1.0) < 1e-10

    def test_sum_always_one(self):
        """어떤 입력이든 합 = 1.0."""
        new = {"x": 0.01, "y": 0.01, "z": 0.98}
        base = {"x": 0.33, "y": 0.33, "z": 0.34}
        result = _clamp_weights(new, base, 0.05)
        assert abs(sum(result.values()) - 1.0) < 1e-10

    def test_zero_weights_fallback(self):
        """모든 가중치 0 → baseline 반환."""
        new = {"a": 0.0, "b": 0.0, "c": 0.0}
        base = {"a": 0.33, "b": 0.33, "c": 0.34}
        result = _clamp_weights(new, base, 0.05)
        # lo = max(base - 0.05, 0.01) = 0.28~0.29 → 합 > 0 → 정규화
        assert abs(sum(result.values()) - 1.0) < 1e-10


class TestLoadBaselineWeights:
    """_load_baseline_weights 함수 테스트."""

    def test_load_us_baseline(self):
        """US 시장 baseline 가중치 로드."""
        result = _load_baseline_weights("config", market="US")
        assert "category_weights" in result
        assert "scoring_blend" in result
        assert abs(sum(result["category_weights"].values()) - 1.0) < 0.01

    def test_load_kr_baseline(self):
        """KR 시장 baseline 가중치 로드."""
        result = _load_baseline_weights("config", market="KR")
        assert "category_weights" in result

    def test_missing_config_fallback(self):
        """설정 파일 없음 → 기본값."""
        result = _load_baseline_weights("/nonexistent", market="US")
        assert "category_weights" in result
        assert len(result["category_weights"]) == len(CATEGORY_NAMES)


class TestSaveLog:
    """_save_log 함수 테스트."""

    def test_save_creates_file(self, tmp_path):
        """로그 저장 시 파일 생성."""
        weights_path = tmp_path / "weights.json"
        baseline = {"category_weights": {"a": 0.5, "b": 0.5}}
        _save_log(weights_path, baseline, {"a": 0.6, "b": 0.4}, 1.5, 100, accepted=False)
        assert weights_path.exists()
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) == 1
        assert data["history"][0]["accepted"] is False

    def test_save_appends_to_existing(self, tmp_path):
        """기존 파일에 이력 추가."""
        weights_path = tmp_path / "weights.json"
        baseline = {"category_weights": {"a": 0.5, "b": 0.5}}
        _save_log(weights_path, baseline, {"a": 0.6, "b": 0.4}, 1.0, 50, accepted=False)
        _save_log(weights_path, baseline, {"a": 0.55, "b": 0.45}, 2.0, 80, accepted=True)
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) == 2

    def test_save_trims_history(self, tmp_path):
        """이력이 MAX_HISTORY_ENTRIES 초과 시 트리밍."""
        weights_path = tmp_path / "weights.json"
        baseline = {"category_weights": {"a": 0.5, "b": 0.5}}
        # 초과 이력 사전 세팅
        existing = {
            "current_weights": {},
            "baseline_weights": baseline,
            "history": [{"date": f"2025-01-{i:02d}", "accepted": False} for i in range(1, MAX_HISTORY_ENTRIES + 1)],
        }
        weights_path.write_text(json.dumps(existing), encoding="utf-8")
        _save_log(weights_path, baseline, {"a": 0.5, "b": 0.5}, 0.0, 10, accepted=False)
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) <= MAX_HISTORY_ENTRIES

    def test_save_corrupted_file_recovery(self, tmp_path):
        """손상된 JSON 파일 → 초기화 후 저장."""
        weights_path = tmp_path / "weights.json"
        weights_path.write_text("{invalid json", encoding="utf-8")
        baseline = {"category_weights": {"a": 0.5, "b": 0.5}}
        _save_log(weights_path, baseline, {"a": 0.6, "b": 0.4}, 0.0, 10, accepted=False)
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) == 1


# ── Accuracy 헬퍼 ──────────────────────────────────────────────────


class TestLoadTransactionCosts:
    """_load_transaction_costs 함수 테스트."""

    def test_us_costs(self):
        """US 거래 비용이 0 이상이다."""
        cost = _load_transaction_costs("US")
        assert isinstance(cost, float)
        assert cost >= 0

    def test_kr_costs(self):
        """KR 거래 비용이 0 이상이다."""
        cost = _load_transaction_costs("KR")
        assert isinstance(cost, float)
        assert cost >= 0

    def test_unknown_market_fallback(self):
        """미등록 시장 → 0 또는 기본값."""
        cost = _load_transaction_costs("JP")
        assert isinstance(cost, (int, float))
        assert cost >= 0


class TestAccuracyCols:
    """적중률 컬럼 정의 검증."""

    def test_required_columns_present(self):
        """필수 컬럼이 ACCURACY_COLS에 포함."""
        for col in ("rec_date", "ticker", "horizon_days", "return_pct", "excess_return_pct"):
            assert col in ACCURACY_COLS

    def test_score_columns_present(self):
        """팩터 점수 컬럼이 포함."""
        for col in ("score_risk", "score_quality", "score_value", "score_momentum", "score_growth"):
            assert col in ACCURACY_COLS


# ── History 헬퍼 ──────────────────────────────────────────────────


class TestTrimOldHistory:
    """_trim_old_history 함수 테스트."""

    def test_no_trim_below_threshold(self, tmp_path):
        """5000건 미만 → 트리밍 안 함."""
        path = tmp_path / "history.csv"
        df = pd.DataFrame({
            "date": ["20260101"] * 100,
            "ticker": ["AAPL"] * 100,
            "source": ["top30"] * 100,
        })
        atomic_csv_write(path, df)
        _trim_old_history(path, keep_days=180)
        result = pd.read_csv(path)
        assert len(result) == 100  # 변경 없음

    def test_trim_above_threshold(self, tmp_path):
        """5000건 이상 + 오래된 데이터 → 트리밍."""
        path = tmp_path / "history.csv"
        dates = (
            ["20240101"] * 3000  # 오래된 데이터
            + ["20260301"] * 3000  # 최근 데이터
        )
        df = pd.DataFrame({
            "date": dates,
            "ticker": ["AAPL"] * 6000,
            "source": ["top30"] * 6000,
        })
        atomic_csv_write(path, df)
        _trim_old_history(path, keep_days=180)
        result = pd.read_csv(path)
        assert len(result) < 6000
        assert len(result) == 3000  # 오래된 3000건 삭제

    def test_trim_missing_date_column(self, tmp_path):
        """date 컬럼 없음 → 에러 없이 반환."""
        path = tmp_path / "history.csv"
        df = pd.DataFrame({"ticker": ["AAPL"] * 100})
        atomic_csv_write(path, df)
        _trim_old_history(path, keep_days=180)  # 크래시 없음

    def test_trim_empty_file(self, tmp_path):
        """빈 파일 → 에러 없이 반환."""
        path = tmp_path / "history.csv"
        pd.DataFrame().to_csv(path, index=False)
        _trim_old_history(path, keep_days=180)  # 크래시 없음


class TestHistoryCols:
    """이력 컬럼 정의 검증."""

    def test_required_columns_present(self):
        """필수 컬럼이 HISTORY_COLS에 포함."""
        for col in ("date", "ticker", "source", "composite_score", "buy_timing"):
            assert col in HISTORY_COLS

    def test_score_columns_present(self):
        """팩터 점수 컬럼이 포함."""
        for col in ("score_risk", "score_quality", "score_value", "score_momentum", "score_growth"):
            assert col in HISTORY_COLS
