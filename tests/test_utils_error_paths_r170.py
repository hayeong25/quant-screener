"""R170 utils.py 에러 복구 경로 커버리지."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest


class TestAtomicJsonWriteErrorRecovery:
    """atomic_json_write 실패 시 임시 파일 정리."""

    def test_write_failure_cleans_tmp(self, tmp_path):
        """json.dump 실패 시 임시 파일 제거 후 예외 전파."""
        from src.utils import atomic_json_write

        path = tmp_path / "test.json"
        # json.dump에 직렬화 불가능한 객체 전달
        with pytest.raises(TypeError):
            atomic_json_write(path, {"key": object()})

        # 원본 파일 미생성
        assert not path.exists()
        # 임시 파일도 정리됨
        assert len(list(tmp_path.glob("*.tmp"))) == 0

    def test_replace_failure_cleans_tmp(self, tmp_path):
        """os.replace 실패 시 임시 파일 제거."""
        from src.utils import atomic_json_write

        path = tmp_path / "test.json"

        with patch("os.replace", side_effect=OSError("replace failed")):
            with pytest.raises(OSError, match="replace failed"):
                atomic_json_write(path, {"key": "value"})

        # 임시 파일 정리됨
        assert len(list(tmp_path.glob("*.tmp"))) == 0


class TestAtomicCsvWriteErrorRecovery:
    """atomic_csv_write 실패 시 임시 파일 정리."""

    def test_write_failure_cleans_tmp(self, tmp_path):
        """to_csv 실패 시 임시 파일 제거 후 예외 전파."""
        from src.utils import atomic_csv_write

        path = tmp_path / "test.csv"
        df = pd.DataFrame({"a": [1, 2, 3]})

        with patch("pandas.DataFrame.to_csv", side_effect=RuntimeError("write error")):
            with pytest.raises(RuntimeError, match="write error"):
                atomic_csv_write(path, df)

        assert not path.exists()
        assert len(list(tmp_path.glob("*.tmp"))) == 0

    def test_replace_failure_cleans_tmp(self, tmp_path):
        """os.replace 실패 시 임시 파일 제거."""
        from src.utils import atomic_csv_write

        path = tmp_path / "test.csv"
        df = pd.DataFrame({"a": [1, 2]})

        with patch("os.replace", side_effect=OSError("replace failed")):
            with pytest.raises(OSError, match="replace failed"):
                atomic_csv_write(path, df)

        assert len(list(tmp_path.glob("*.tmp"))) == 0
