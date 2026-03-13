"""optimizer._save_log 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.feedback.optimizer import _save_log


class TestSaveLog:
    """_save_log 로그 기록 테스트."""

    def test_creates_new_log_file(self, tmp_path):
        """파일이 없으면 새로 생성."""
        weights_path = tmp_path / "weights.json"
        _save_log(
            weights_path,
            baseline={"category_weights": {"value": 0.3}},
            attempted_weights={"value": 0.4},
            improvement=2.5,
            n_samples=100,
            accepted=True,
        )
        assert weights_path.exists()
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) == 1
        assert data["history"][0]["accepted"] is True
        assert data["history"][0]["improvement_pct"] == 2.5
        assert data["history"][0]["n_samples"] == 100

    def test_appends_to_existing_log(self, tmp_path):
        """기존 파일에 이력 추가."""
        weights_path = tmp_path / "weights.json"
        initial_data = {
            "current_weights": {"value": 0.3},
            "baseline_weights": {"category_weights": {"value": 0.3}},
            "history": [{"date": "2026-01-01", "accepted": True}],
        }
        weights_path.write_text(json.dumps(initial_data), encoding="utf-8")
        _save_log(
            weights_path,
            baseline={"category_weights": {"value": 0.3}},
            attempted_weights={"value": 0.35},
            improvement=1.0,
            n_samples=50,
            accepted=False,
        )
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) == 2
        assert data["history"][-1]["accepted"] is False

    def test_nan_improvement_becomes_zero(self, tmp_path):
        """improvement가 NaN이면 0.0으로 기록."""
        weights_path = tmp_path / "weights.json"
        _save_log(
            weights_path,
            baseline={},
            attempted_weights={},
            improvement=float("nan"),
            n_samples=10,
            accepted=False,
        )
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert data["history"][0]["improvement_pct"] == 0.0

    def test_corrupted_file_reinitializes(self, tmp_path):
        """손상된 JSON 파일이면 초기화."""
        weights_path = tmp_path / "weights.json"
        weights_path.write_text("not valid json{{{", encoding="utf-8")
        _save_log(
            weights_path,
            baseline={"category_weights": {"value": 0.5}},
            attempted_weights={"value": 0.6},
            improvement=3.0,
            n_samples=200,
            accepted=True,
        )
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) == 1

    def test_history_truncation(self, tmp_path):
        """이력이 MAX_HISTORY_ENTRIES를 초과하면 최근 것만 유지."""
        from src.feedback.optimizer import MAX_HISTORY_ENTRIES

        weights_path = tmp_path / "weights.json"
        # MAX_HISTORY_ENTRIES + 5개 이력 미리 생성
        existing = {
            "current_weights": {},
            "baseline_weights": {},
            "history": [
                {"date": f"2026-01-{i:02d}", "accepted": True}
                for i in range(1, MAX_HISTORY_ENTRIES + 5)
            ],
        }
        weights_path.write_text(json.dumps(existing), encoding="utf-8")
        _save_log(
            weights_path, baseline={}, attempted_weights={},
            improvement=0.0, n_samples=1, accepted=False,
        )
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        assert len(data["history"]) <= MAX_HISTORY_ENTRIES
