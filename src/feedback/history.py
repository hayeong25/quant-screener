"""추천 이력 저장 — 매 파이프라인 실행 시 추천 결과를 기록한다."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from src.scoring.holdings import recommend_qty
from src.scoring.timing import classify_buy_style, compute_adx, compute_timing_score
from src.utils import atomic_csv_write, safe_float

logger = logging.getLogger(__name__)

HISTORY_COLS = [
    "date", "run_time", "source", "ticker", "sector", "regime",
    "composite_score", "factor_score", "trend_score", "sector_mult",
    "buy_timing", "timing_score", "buy_style", "recommended_qty",
    "price_local", "rsi_14", "ma20_distance_pct", "adx_14",
    "score_risk", "score_quality", "score_value",
    "score_momentum", "score_growth", "score_sentiment",
    "pred_return", "pred_signal", "prob_up",
]


def save_recommendations(
    screening: pd.DataFrame,
    factors: pd.DataFrame,
    trend: pd.DataFrame,
    sector_outlook: dict[str, float],
    prices: pd.DataFrame,
    spy: pd.Series,
    output_dir: Path,
    date: str,
    market: str = "US",
    regime: str = "",
    volume: pd.DataFrame | None = None,
) -> None:
    """TOP 30 + 보유 종목의 추천 결과를 이력 CSV에 append한다."""
    feedback_dir = output_dir / "feedback"
    feedback_dir.mkdir(exist_ok=True)
    history_path = feedback_dir / f"recommendation_history_{market}.csv"

    run_time = datetime.now().strftime("%H:%M")
    rows: list[dict] = []

    # --- TOP 30 ---
    _safe_float = safe_float  # utils.safe_float 사용 (DRY)

    for ticker in screening.index:
        row = screening.loc[ticker]
        comp = _safe_float(row.get("composite_score", 0))

        # 팩터/추세/섹터 점수
        factor_s = 0.0
        trend_s = 0.0
        sector_m = 1.0
        if ticker in factors.index:
            sector = factors.loc[ticker, "sector"] if "sector" in factors.columns else ""
            sector_m = sector_outlook.get(sector, 1.0)
            score_cats = ["score_risk", "score_quality", "score_value",
                          "score_momentum", "score_growth", "score_sentiment"]
            factor_s = sum(_safe_float(row.get(c, 0)) for c in score_cats if c in row.index)
        if ticker in trend.index:
            tr = trend.loc[ticker]
            trend_s = _safe_float(tr.get("r_squared", 0)) * 40 if "r_squared" in tr.index else 0.0

        # 가격 기반 타이밍 (공유 모듈)
        price_local = 0.0
        timing_label, t_score, rsi_val, ma20_dist = "판단 불가", 0, 0.0, 0.0
        adx_val = 0.0
        if ticker in prices.columns:
            ts = prices[ticker].dropna()
            if len(ts) > 0:
                price_local = _safe_float(ts.iloc[-1], 0.0)
                _vol = volume[ticker].dropna() if volume is not None and ticker in volume.columns else None
                _ep = None
                if ticker in factors.index and "earnings_proximity" in factors.columns:
                    _ep = factors.loc[ticker, "earnings_proximity"]
                timing_label, t_score, rsi_val, ma20_dist = compute_timing_score(ts, volume=_vol, earnings_days=_ep)
                if len(ts) >= 42:
                    adx_val = compute_adx(ts)

        qty = recommend_qty(comp, t_score)

        # 투자 스타일 분류
        _fs = {}
        for _fk in ("score_risk", "score_quality", "score_value", "score_momentum", "score_growth"):
            _fs[_fk] = _safe_float(row.get(_fk, 0))
        _buy_style = "판단 불가"
        if ticker in prices.columns and len(ts) >= 20:
            _buy_style, _ = classify_buy_style(ts, _fs)

        # 섹터 정보
        _sector = ""
        if ticker in factors.index and "sector" in factors.columns:
            _sector = str(factors.loc[ticker, "sector"] or "")

        rows.append({
            "date": date,
            "run_time": run_time,
            "source": "top30",
            "ticker": ticker,
            "sector": _sector,
            "regime": regime,
            "composite_score": round(comp, 2),
            "factor_score": round(factor_s, 2),
            "trend_score": round(trend_s, 2),
            "sector_mult": round(sector_m, 3),
            "buy_timing": timing_label,
            "timing_score": t_score,
            "buy_style": _buy_style,
            "recommended_qty": qty,
            "price_local": round(price_local, 4),
            "rsi_14": round(rsi_val, 1),
            "ma20_distance_pct": round(ma20_dist, 2),
            "adx_14": round(adx_val, 1),
            "score_risk": round(_safe_float(row.get("score_risk", 0)), 2),
            "score_quality": round(_safe_float(row.get("score_quality", 0)), 2),
            "score_value": round(_safe_float(row.get("score_value", 0)), 2),
            "score_momentum": round(_safe_float(row.get("score_momentum", 0)), 2),
            "score_growth": round(_safe_float(row.get("score_growth", 0)), 2),
            "score_sentiment": round(_safe_float(row.get("score_sentiment", 0)), 2),
            "pred_return": round(_safe_float(row.get("pred_return", 0)), 4),
            "pred_signal": str(row.get("pred_signal", "")),
            "prob_up": round(_safe_float(row.get("prob_up", 0)), 4),
        })

    # --- 보유 종목 ---
    _holdings_key = "holdings_kr" if market == "KR" else "holdings"
    holdings_path = output_dir.parent / "config" / "my_holdings.yaml"
    if holdings_path.exists():
        try:
            with open(holdings_path, encoding="utf-8") as f:
                holdings = (yaml.safe_load(f) or {}).get(_holdings_key, [])
        except Exception as e:
            logger.warning("my_holdings.yaml 파싱 실패: %s", e)
            holdings = []

        if not isinstance(holdings, list):
            holdings = []
        for h in holdings:
            if not isinstance(h, dict) or "ticker" not in h:
                logger.warning("보유종목 설정에 ticker 누락: %s", h)
                continue
            ticker = h["ticker"]

            # TOP 30에 이미 포함된 종목은 중복 저장하지 않음
            if ticker in screening.index:
                continue

            comp = 0.0
            s_risk = s_qual = s_val = s_mom = s_grow = 0.0

            price_local = 0.0
            timing_label, t_score, rsi_val, ma20_dist = "판단 불가", 0, 0.0, 0.0
            adx_val_h = 0.0
            if ticker in prices.columns:
                ts = prices[ticker].dropna()
                if len(ts) > 0:
                    price_local = _safe_float(ts.iloc[-1], 0.0)
                    _vol_h = volume[ticker].dropna() if volume is not None and ticker in volume.columns else None
                    _ep_h = None
                    if ticker in factors.index and "earnings_proximity" in factors.columns:
                        _ep_h = factors.loc[ticker, "earnings_proximity"]
                    timing_label, t_score, rsi_val, ma20_dist = compute_timing_score(ts, volume=_vol_h, earnings_days=_ep_h)
                    if len(ts) >= 42:
                        adx_val_h = compute_adx(ts)

            qty = recommend_qty(comp, t_score)

            # 투자 스타일 분류 (보유종목은 팩터 없이 기술적만)
            _buy_style_h = "판단 불가"
            if ticker in prices.columns:
                _ts_h = prices[ticker].dropna()
                if len(_ts_h) >= 20:
                    _buy_style_h, _ = classify_buy_style(_ts_h)

            # 보유 종목 섹터 (factors에 있으면 사용)
            _h_sector = ""
            if ticker in factors.index and "sector" in factors.columns:
                _h_sector = str(factors.loc[ticker, "sector"] or "")

            rows.append({
                "date": date,
                "run_time": run_time,
                "source": "holding",
                "ticker": ticker,
                "sector": _h_sector,
                "regime": regime,
                "composite_score": round(comp, 2),
                "factor_score": 0.0,
                "trend_score": 0.0,
                "sector_mult": 1.0,
                "buy_timing": timing_label,
                "timing_score": t_score,
                "buy_style": _buy_style_h,
                "recommended_qty": qty,
                "price_local": round(price_local, 4),
                "rsi_14": round(rsi_val, 1),
                "ma20_distance_pct": round(ma20_dist, 2),
                "adx_14": round(adx_val_h, 1),
                "score_risk": round(s_risk, 2),
                "score_quality": round(s_qual, 2),
                "score_value": round(s_val, 2),
                "score_momentum": round(s_mom, 2),
                "score_growth": round(s_grow, 2),
                "score_sentiment": 0.0,
                "pred_return": 0.0,
                "pred_signal": "",
                "prob_up": 0.0,
            })

    if not rows:
        return

    new_df = pd.DataFrame(rows, columns=HISTORY_COLS)

    # 중복 방지: (date, ticker, source) 기존 존재 시 스킵
    # 파일 수준 락으로 동시 쓰기 방지 (TOCTOU 방어)
    _lock_path = history_path.parent / f".{history_path.stem}.lock"
    try:
        _lock_fd = os.open(str(_lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(_lock_fd)
    except FileExistsError:
        # stale lock 감지: 10분 이상 된 락 파일은 자동 삭제
        try:
            import time as _time_mod
            _lock_age = _time_mod.time() - _lock_path.stat().st_mtime
            if _lock_age > 600:  # 10분
                logger.warning("추천 이력 stale 락 감지 (%.0f초) — 삭제 후 재시도", _lock_age)
                _lock_path.unlink(missing_ok=True)
                _lock_fd = os.open(str(_lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(_lock_fd)
            else:
                logger.warning("추천 이력 파일 락 경합 — 이번 저장 건너뜀")
                return
        except (OSError, FileExistsError):
            logger.warning("추천 이력 파일 락 경합 — 이번 저장 건너뜀")
            return
    except OSError as _lock_err:
        logger.warning("추천 이력 락 생성 실패 (락 없이 진행): %s", _lock_err)

    try:
        if history_path.exists():
            try:
                existing = pd.read_csv(history_path, on_bad_lines="skip", encoding="utf-8-sig")
            except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                logger.warning("추천 이력 CSV 손상 — 새 파일로 저장: %s", e)
                atomic_csv_write(history_path, new_df)
                logger.info("추천 이력 저장 (복구): %d건 (%s)", len(new_df), date)
                return
            # 필수 컬럼 없으면 손상된 파일로 간주
            if not all(c in existing.columns for c in ("date", "ticker", "source")):
                logger.warning("추천 이력 CSV 컬럼 손상 — 새 파일로 저장")
                atomic_csv_write(history_path, new_df)
                logger.info("추천 이력 저장 (복구): %d건 (%s)", len(new_df), date)
                return
            # 스키마 마이그레이션: 컬럼 누락 또는 순서 불일치 시 전체 재작성
            _needs_rewrite = False
            if not existing.empty and "buy_style" not in existing.columns:
                existing["buy_style"] = ""
                _needs_rewrite = True
                logger.info("추천 이력 CSV 마이그레이션: buy_style 컬럼 추가")
            for _mig_col in ("sector", "regime"):
                if not existing.empty and _mig_col not in existing.columns:
                    existing[_mig_col] = ""
                    _needs_rewrite = True
                    logger.info("추천 이력 CSV 마이그레이션: %s 컬럼 추가", _mig_col)
            if not existing.empty and "adx_14" not in existing.columns:
                existing["adx_14"] = 0.0
                _needs_rewrite = True
                logger.info("추천 이력 CSV 마이그레이션: adx_14 컬럼 추가")
            if not existing.empty and "score_sentiment" not in existing.columns:
                existing["score_sentiment"] = 0.0
                _needs_rewrite = True
                logger.info("추천 이력 CSV 마이그레이션: score_sentiment 컬럼 추가")
            # 컬럼 순서가 HISTORY_COLS와 다르면 재정렬
            _expected_cols = [c for c in HISTORY_COLS if c in existing.columns]
            if list(existing.columns[:len(_expected_cols)]) != _expected_cols:
                _needs_rewrite = True
                logger.info("추천 이력 CSV 컬럼 순서 재정렬")
            if _needs_rewrite and not existing.empty:
                cols = [c for c in HISTORY_COLS if c in existing.columns]
                extra = [c for c in existing.columns if c not in HISTORY_COLS]
                existing = existing[cols + extra]
                atomic_csv_write(history_path, existing)
            if not existing.empty and all(c in existing.columns for c in ("date", "ticker", "source")):
                existing_keys = set(
                    existing[["date", "ticker", "source"]].fillna("").astype(str).agg("|".join, axis=1)
                )
                new_keys = new_df[["date", "ticker", "source"]].fillna("").astype(str).agg("|".join, axis=1)
                new_df = new_df[~new_keys.isin(existing_keys)]
            if new_df.empty:
                logger.info("추천 이력: 중복 — 새 기록 없음 (%s)", date)
                return
            # 빈/all-NA DataFrame 제외 (FutureWarning 방지)
            _dfs = [df for df in (existing, new_df) if not df.empty]
            combined = pd.concat(_dfs, ignore_index=True) if _dfs else new_df
            atomic_csv_write(history_path, combined)
        else:
            atomic_csv_write(history_path, new_df)

        logger.info("추천 이력 저장: %d건 (%s)", len(new_df), date)

        # 이력 무한 성장 방지: 180일 이전 데이터 삭제 (연 2회)
        _trim_old_history(history_path, keep_days=180)
    except OSError as e:
        logger.error("추천 이력 저장 실패 (%s): %s", history_path, e)
    finally:
        # 파일 락 해제
        try:
            _lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _trim_old_history(history_path: Path, keep_days: int = 180) -> None:
    """오래된 추천 이력을 삭제하여 CSV 무한 성장을 방지한다."""
    try:
        df = pd.read_csv(history_path, on_bad_lines="skip", encoding="utf-8-sig")
        if df.empty or "date" not in df.columns:
            return
        # 현재 행 수가 임계값 미만이면 건너뜀 (빈번한 재작성 방지)
        if len(df) < 5000:
            return
        cutoff = (pd.Timestamp.now() - pd.Timedelta(days=keep_days)).strftime("%Y%m%d")
        before = len(df)
        _date_str = df["date"].fillna("").astype(str)
        _valid_date = _date_str.str.match(r"^\d{8}$")
        df = df[_valid_date & (_date_str >= cutoff)]
        if len(df) < before:
            atomic_csv_write(history_path, df)
            logger.info("추천 이력 정리: %d → %d건 (%d일 이전 삭제)", before, len(df), keep_days)
    except Exception as e:
        logger.warning("추천 이력 정리 오류: %s", e)
