"""공유 유틸리티 함수."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def _sanitize_for_json(obj):
    """numpy 타입 + NaN/inf를 JSON 안전 타입으로 변환."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def atomic_json_write(path: Path, data: dict) -> None:
    """JSON을 임시 파일에 쓴 후 원자적으로 교체한다 (크래시 시 파일 손상 방지)."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    safe_data = _sanitize_for_json(data)
    fd, tmp_path = tempfile.mkstemp(dir=parent, suffix=".tmp", prefix=path.stem + "_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(safe_data, f, ensure_ascii=False, indent=2)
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
