"""auto_screener.py universe.yaml 캐시 무효화 테스트."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import yaml
import pytest


class TestUniverseCfgCache:
    """_load_universe_cfg mtime 기반 캐시 검증."""

    def test_cache_returns_same_on_unchanged(self, tmp_path):
        """파일 변경 없으면 캐시 반환."""
        from scripts.auto_screener import _load_universe_cfg, _universe_cfg_cache

        cfg_file = tmp_path / "test_universe.yaml"
        cfg_file.write_text("top_n: 30\n", encoding="utf-8")

        key = str(cfg_file)
        _universe_cfg_cache.pop(key, None)  # 기존 캐시 제거

        result1 = _load_universe_cfg(cfg_file)
        result2 = _load_universe_cfg(cfg_file)
        assert result1 == result2 == {"top_n": 30}

    def test_cache_invalidated_on_file_change(self, tmp_path):
        """파일 변경 시 캐시 갱신."""
        from scripts.auto_screener import _load_universe_cfg, _universe_cfg_cache

        cfg_file = tmp_path / "test_universe2.yaml"
        cfg_file.write_text("top_n: 30\n", encoding="utf-8")

        key = str(cfg_file)
        _universe_cfg_cache.pop(key, None)

        result1 = _load_universe_cfg(cfg_file)
        assert result1["top_n"] == 30

        # 파일 수정 (mtime 변경 보장)
        time.sleep(0.05)
        cfg_file.write_text("top_n: 50\n", encoding="utf-8")
        # mtime을 명시적으로 미래로 설정
        future_time = time.time() + 10
        os.utime(str(cfg_file), (future_time, future_time))

        result2 = _load_universe_cfg(cfg_file)
        assert result2["top_n"] == 50

    def test_missing_file_returns_empty(self, tmp_path):
        """존재하지 않는 파일 → 빈 dict."""
        from scripts.auto_screener import _load_universe_cfg, _universe_cfg_cache

        missing = tmp_path / "nonexistent.yaml"
        key = str(missing)
        _universe_cfg_cache.pop(key, None)

        result = _load_universe_cfg(missing)
        assert result == {}

    def test_corrupt_file_returns_empty(self, tmp_path):
        """잘못된 YAML → 빈 dict."""
        from scripts.auto_screener import _load_universe_cfg, _universe_cfg_cache

        cfg_file = tmp_path / "corrupt.yaml"
        cfg_file.write_text("{{invalid yaml:::", encoding="utf-8")

        key = str(cfg_file)
        _universe_cfg_cache.pop(key, None)

        result = _load_universe_cfg(cfg_file)
        assert isinstance(result, dict)
