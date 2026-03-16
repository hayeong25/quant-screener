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

# USD/KRW 환율 fallback 기본값 (yfinance 조회 실패 시 사용)
DEFAULT_FX_RATE_KRW: float = 1450.0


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
    """값을 안전하게 float으로 변환 (None, NaN, inf, 변환 실패 → default)."""
    try:
        v = float(val)
        return v if pd.notna(v) and np.isfinite(v) else default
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
    if isinstance(obj, (pd.Timestamp, pd.Period)):
        return str(obj)
    if isinstance(obj, set):
        return [_sanitize_for_json(v) for v in sorted(obj, key=str)]
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    return obj


def load_latest_csv(
    output_dir: Path,
    prefix: str,
    market_code: str = "US",
) -> pd.DataFrame:
    """output 디렉토리에서 최신 CSV 파일을 찾아 읽는다.

    Args:
        output_dir: 출력 디렉토리 경로
        prefix: 파일명 접두사 (예: "screening", "factors", "trend_analysis")
        market_code: 시장 코드 (예: "US", "KR")

    Returns:
        DataFrame (파일 없거나 에러 시 빈 DataFrame)
    """
    pattern = f"{prefix}_{market_code}_*.csv"
    files = sorted(output_dir.glob(pattern), reverse=True)
    if not files:
        return pd.DataFrame()
    return safe_read_csv(files[0])


def load_checklist_data(
    output_dir: Path,
    market_code: str = "US",
) -> tuple[set[str] | None, dict[str, dict], dict[str, dict]]:
    """건전성 체크리스트용 screening/factors/trend 데이터를 로드한다.

    Returns:
        (screening_tickers, factors_map, trend_map)
    """
    screening_tickers: set[str] | None = None
    factors_map: dict[str, dict] = {}
    trend_map: dict[str, dict] = {}

    try:
        scr_df = load_latest_csv(output_dir, "screening", market_code)
        if not scr_df.empty and len(scr_df.columns) > 0:
            tcol = "ticker" if "ticker" in scr_df.columns else scr_df.columns[0]
            screening_tickers = set(
                t for t in scr_df[tcol].dropna().astype(str).tolist() if t != "nan"
            )
    except Exception as e:
        logger.warning("체크리스트 screening 로드 실패 (매도 시그널 정확도 저하): %s", e)

    try:
        fac_df = load_latest_csv(output_dir, "factors", market_code)
        if not fac_df.empty and len(fac_df.columns) > 0:
            tcol = "ticker" if "ticker" in fac_df.columns else fac_df.columns[0]
            fac_df[tcol] = fac_df[tcol].astype(str)
            factors_map = fac_df.set_index(tcol).to_dict("index")
    except Exception as e:
        logger.warning("체크리스트 factors 로드 실패 (EPS/어닝 체크 불가): %s", e)

    try:
        trend_df = load_latest_csv(output_dir, "trend_analysis", market_code)
        if not trend_df.empty and len(trend_df.columns) > 0:
            tcol = "ticker" if "ticker" in trend_df.columns else trend_df.columns[0]
            trend_df[tcol] = trend_df[tcol].astype(str)
            trend_map = trend_df.set_index(tcol).to_dict("index")
    except Exception as e:
        logger.warning("체크리스트 trend 로드 실패 (MA200 체크 불가): %s", e)

    return screening_tickers, factors_map, trend_map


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
        except OSError as e:
            logger.debug("임시 JSON 파일 삭제 실패: %s", e)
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
        except OSError as e:
            logger.debug("임시 CSV 파일 삭제 실패: %s", e)
        raise
