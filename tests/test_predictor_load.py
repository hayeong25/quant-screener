"""predictor._load_accuracy_data 단위 테스트."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from src.scoring.predictor import _load_accuracy_data


class TestLoadAccuracyData:
    """_load_accuracy_data 파일 로드 테스트."""

    def test_missing_file_returns_empty(self, tmp_path):
        """파일이 없으면 빈 DataFrame."""
        result = _load_accuracy_data(tmp_path, "US")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_valid_csv(self, tmp_path):
        """정상 CSV 파일 로드."""
        fb = tmp_path / "feedback"
        fb.mkdir()
        path = fb / "accuracy_report_US.csv"
        path.write_text("ticker,return_pct\nAAPL,5.0\nGOOG,3.2\n", encoding="utf-8-sig")
        result = _load_accuracy_data(tmp_path, "US")
        assert len(result) == 2
        assert "ticker" in result.columns

    def test_empty_csv(self, tmp_path):
        """빈 CSV 파일 → 빈 DataFrame."""
        fb = tmp_path / "feedback"
        fb.mkdir()
        path = fb / "accuracy_report_KR.csv"
        path.write_text("", encoding="utf-8-sig")
        result = _load_accuracy_data(tmp_path, "KR")
        assert result.empty

    def test_corrupted_csv(self, tmp_path):
        """손상된 CSV → 빈 DataFrame (예외 발생 안 함)."""
        fb = tmp_path / "feedback"
        fb.mkdir()
        path = fb / "accuracy_report_US.csv"
        path.write_bytes(b"\x00\x01\x02\x03\x04")
        result = _load_accuracy_data(tmp_path, "US")
        # Should not raise, returns empty or partial
        assert isinstance(result, pd.DataFrame)

    def test_kr_market(self, tmp_path):
        """KR 마켓 파일 경로 확인."""
        fb = tmp_path / "feedback"
        fb.mkdir()
        path = fb / "accuracy_report_KR.csv"
        path.write_text("ticker,horizon\n005930.KS,30\n", encoding="utf-8-sig")
        result = _load_accuracy_data(tmp_path, "KR")
        assert len(result) == 1
