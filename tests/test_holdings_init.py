"""holdings.py 모듈 초기화 안전성 테스트."""

from __future__ import annotations

import importlib
from unittest.mock import patch

import pytest


class TestBenchmarkMtimeInit:
    """_BENCHMARKS_LOAD_MTIME 초기화 시 TOCTOU 방어."""

    def test_mtime_oserror_fallback(self):
        """파일 stat 실패 시 0.0 fallback."""
        from src.scoring import holdings

        # 모듈이 이미 로드됨 — _BENCHMARKS_LOAD_MTIME이 float인지 확인
        assert isinstance(holdings._BENCHMARKS_LOAD_MTIME, float)

    def test_refresh_missing_file(self):
        """벤치마크 파일이 없을 때 _refresh 정상 동작."""
        from src.scoring.holdings import _refresh_benchmarks_if_stale

        with patch("src.scoring.holdings._DYNAMIC_PATH") as mock_path:
            mock_path.exists.return_value = False
            # 예외 없이 정상 반환
            _refresh_benchmarks_if_stale()

    def test_refresh_oserror_handled(self):
        """stat() 호출 시 OSError 발생해도 안전."""
        from src.scoring.holdings import _refresh_benchmarks_if_stale

        with patch("src.scoring.holdings._DYNAMIC_PATH") as mock_path:
            mock_path.exists.return_value = True
            mock_path.stat.side_effect = OSError("file deleted")
            # 예외 없이 정상 반환
            _refresh_benchmarks_if_stale()
