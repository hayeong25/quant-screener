"""공유 유틸리티 함수."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_yaml_config(path: Path | str) -> dict:
    """YAML 설정 파일을 안전하게 로드한다 (None → {}, 파일 없음 → {})."""
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("YAML 로드 실패 (%s): %s", path, e)
        return {}


def safe_read_csv(path: Path | str, **kwargs) -> pd.DataFrame:
    """CSV를 표준 에러 처리와 인코딩으로 읽는다."""
    kwargs.setdefault("on_bad_lines", "skip")
    kwargs.setdefault("encoding", "utf-8-sig")
    try:
        return pd.read_csv(path, **kwargs)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, FileNotFoundError, OSError) as e:
        logger.warning("CSV 읽기 실패 (%s): %s", path, e)
        return pd.DataFrame()


def safe_float(val, default: float = 0.0) -> float:
    """값을 안전하게 float으로 변환 (None, NaN, 변환 실패 → default)."""
    try:
        v = float(val)
        return v if pd.notna(v) else default
    except (TypeError, ValueError):
        return default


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
