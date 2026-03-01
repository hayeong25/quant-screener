"""공유 유틸리티 함수."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd


def atomic_json_write(path: Path, data: dict) -> None:
    """JSON을 임시 파일에 쓴 후 원자적으로 교체한다 (크래시 시 파일 손상 방지)."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, suffix=".tmp", prefix=path.stem + "_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_csv_write(path: Path, df: pd.DataFrame, **kwargs) -> None:
    """DataFrame을 임시 파일에 쓴 후 원자적으로 교체한다 (크래시 시 CSV 손상 방지)."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, suffix=".tmp", prefix=path.stem + "_")
    try:
        with os.fdopen(fd, "w", encoding=kwargs.pop("encoding", "utf-8-sig"), newline="") as f:
            df.to_csv(f, index=kwargs.pop("index", False), **kwargs)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
