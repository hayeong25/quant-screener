"""가중치 자동 조정 — 적중률 데이터를 기반으로 팩터 가중치를 최적화한다."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.utils import atomic_json_write as _atomic_json_write

logger = logging.getLogger(__name__)


# 최적화 상수
MIN_HISTORY_DAYS = 14       # 최소 이력 일수 (2주: 통계적 안정성 확보)
MIN_UNIQUE_DATES = 5        # 최소 고유 추천 날짜 수 (1주치: 과적합 방지)
OPTIMIZE_INTERVAL_DAYS = 7  # 최적화 간격
ROLLING_WINDOW_DAYS = 90    # 롤링 윈도우 (60→90: 시장 사이클 1.5배 커버)
LAMBDA_REG = 0.5            # 정규화 강도
MAX_WEIGHT_CHANGE = 0.05    # 단일 가중치 최대 변동
TRAIN_RATIO = 0.7           # train/validate 분할
MIN_IMPROVEMENT = 0.5       # 최소 개선 (%) — 0.1→0.5: 노이즈 기반 최적화 방지
TOP_N = 30                  # TOP N 선택

CATEGORY_NAMES = ["risk", "quality", "value", "momentum", "growth", "sentiment"]
MAX_HISTORY_ENTRIES = 365  # 이력 최대 보관 수 (무한 성장 방지)


def _load_baseline_weights(config_dir: str, market: str = "US") -> dict:
    """시장에 맞는 factors YAML에서 baseline 가중치를 로드한다."""
    if market == "KR":
        path = Path(config_dir) / "factors_kr.yaml"
        if not path.exists():
            path = Path(config_dir) / "factors_conservative.yaml"
    else:
        path = Path(config_dir) / "factors_conservative.yaml"

    cat_weights = {}
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for cat_name, cat_cfg in raw.get("categories", {}).items():
            cat_weights[cat_name] = cat_cfg.get("weight", 0.2)
    except (OSError, yaml.YAMLError) as e:
        logger.warning("factors YAML 로드 실패 (%s) — 기본 가중치 사용: %s", path, e)
        cat_weights = {c: 0.2 for c in CATEGORY_NAMES}

    return {
        "category_weights": cat_weights,
        "scoring_blend": {"factor_weight": 0.55, "trend_weight": 0.25},
    }


def _softmax(x: np.ndarray) -> np.ndarray:
    """softmax로 합계 1.0 제약 보장."""
    _max = np.max(x)
    if not np.isfinite(_max):
        return np.ones_like(x) / len(x)
    e = np.exp(x - _max)
    return e / (e.sum() + 1e-10)


def _clamp_weights(
    new_weights: dict[str, float],
    baseline: dict[str, float],
    max_change: float,
) -> dict[str, float]:
    """각 가중치의 변동을 max_change 이내로 제한하고 합계 1.0으로 정규화한다.

    반복 수렴: 정규화 후 max_change를 초과하면 재클램핑 (최대 10회).
    """
    clamped = dict(new_weights)
    for _ in range(20):
        # 클램핑
        for k in clamped:
            base = baseline.get(k, clamped[k])
            lo = max(base - max_change, 0.01)
            hi = base + max_change
            clamped[k] = max(lo, min(hi, clamped[k]))
        # 정규화
        total = sum(clamped.values())
        if total > 0:
            clamped = {k: v / total for k, v in clamped.items()}
        else:
            return dict(baseline)
        # 수렴 체크: 모든 가중치가 max_change 이내인지
        if all(abs(clamped[k] - baseline.get(k, clamped[k])) <= max_change + 1e-6
               for k in clamped):
            break
    return clamped


def maybe_optimize_weights(output_dir: Path, config_dir: str, market: str = "US") -> None:
    """조건 충족 시 가중치 최적화를 실행한다."""
    from scipy.optimize import minimize

    feedback_dir = output_dir / "feedback"
    accuracy_path = feedback_dir / f"accuracy_report_{market}.csv"
    weights_path = feedback_dir / f"weight_adjustments_{market}.json"

    if not accuracy_path.exists():
        logger.info("적중률 데이터 없음 — 최적화 건너뜀")
        return

    try:
        accuracy = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        logger.error("적중률 CSV 손상 — 최적화 건너뜀: %s", e)
        return
    if accuracy.empty:
        return

    # 필수 컬럼 존재 확인 (손상 CSV 방어)
    early_required = ["horizon_days", "rec_date", "excess_return_pct"]
    for col in early_required:
        if col not in accuracy.columns:
            logger.warning("필수 컬럼 %s 없음 — %s 최적화 건너뜀", col, market)
            return

    # 다중 horizon 블렌드 — 사용 가능한 가장 긴 horizon 우선
    # 초기(데이터 부족): 단기(7일) 기반, 데이터 축적 시 중장기(30/60일)로 자동 전환
    HORIZON_BLEND = {60: 0.35, 30: 0.30, 14: 0.15, 7: 0.10, 5: 0.05, 3: 0.05}

    # 각 horizon 데이터 준비
    horizon_dfs = {}
    for h in HORIZON_BLEND:
        h_df = accuracy[accuracy["horizon_days"] == h].copy()
        if not h_df.empty:
            h_df["rec_date_dt"] = pd.to_datetime(h_df["rec_date"].astype(str), format="mixed", errors="coerce")
            horizon_dfs[h] = h_df

    if not horizon_dfs:
        logger.info("블렌드 horizon 데이터 없음 — 최적화 건너뜀")
        return

    # 가장 많은 데이터가 있는 horizon 기준으로 조건 확인
    primary_h = max(horizon_dfs, key=lambda h: len(horizon_dfs[h]))
    primary_df = horizon_dfs[primary_h]

    # 고유 추천 날짜 수 확인
    unique_dates = primary_df["rec_date"].nunique()
    if unique_dates < MIN_UNIQUE_DATES:
        logger.info("고유 추천 날짜 %d/%d — 최적화 건너뜀", unique_dates, MIN_UNIQUE_DATES)
        return

    # 최근 실행일 기준 최소 이력 확인
    date_range = (primary_df["rec_date_dt"].max() - primary_df["rec_date_dt"].min()).days
    if date_range < MIN_HISTORY_DAYS:
        logger.info("이력 기간 %d/%d일 — 최적화 건너뜀", date_range, MIN_HISTORY_DAYS)
        return

    # 마지막 최적화로부터 간격 확인
    if weights_path.exists():
        try:
            with open(weights_path, encoding="utf-8") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("가중치 파일 손상, 재생성 예정: %s", e)
            existing = {}
        last_opt = (
            existing.get("current_weights", {}).get("effective_date", "")
            or existing.get("last_attempted_date", "")
        )
        if last_opt:
            try:
                days_since = (datetime.now() - datetime.strptime(last_opt, "%Y-%m-%d")).days
                if days_since < OPTIMIZE_INTERVAL_DAYS:
                    logger.info("마지막 최적화 %d일 전 — 건너뜀", days_since)
                    return
            except ValueError as e:
                logger.debug("최적화 날짜 파싱 실패: %s", e)

    # 롤링 윈도우 적용 — 각 horizon별
    windowed = {}
    for h, h_df in horizon_dfs.items():
        cutoff = h_df["rec_date_dt"].max() - pd.Timedelta(days=ROLLING_WINDOW_DAYS)
        w = h_df[h_df["rec_date_dt"] >= cutoff].copy()
        if len(w) >= 10:
            windowed[h] = w

    if not windowed:
        logger.info("윈도우 내 데이터 부족 — 건너뜀")
        return

    # 블렌드 가중치 재정규화 (사용 가능한 horizon만)
    avail_blend = {h: HORIZON_BLEND[h] for h in windowed}
    blend_total = sum(avail_blend.values())
    if blend_total <= 0:
        logger.warning("블렌드 가중치 합계 0 — 최적화 건너뜀")
        return
    avail_blend = {h: w / blend_total for h, w in avail_blend.items()}

    # window_data 합치기 (train/validate 분할용 — primary horizon 기준)
    window_data = windowed[max(windowed, key=lambda h: len(windowed[h]))]

    min_required = min(TOP_N, 15)  # 초기에는 15건으로도 허용
    if len(window_data) < min_required:
        logger.info("윈도우 내 데이터 부족 (%d/%d건) — 건너뜀", len(window_data), min_required)
        return

    # baseline 가중치 로드
    baseline = _load_baseline_weights(config_dir, market=market)
    baseline_cat = baseline["category_weights"]

    # Train/Validate 분할 (시간 순)
    window_data = window_data.sort_values("rec_date_dt")
    split_idx = int(len(window_data) * TRAIN_RATIO)
    train = window_data.iloc[:split_idx]
    validate = window_data.iloc[split_idx:]

    if len(train) < 10 or len(validate) < 5:
        logger.info("학습/검증 데이터 부족 (train=%d, validate=%d) — 건너뜀",
                     len(train), len(validate))
        return

    # 각 horizon별로도 동일한 시간 기준으로 train/validate 분할
    split_date = train["rec_date_dt"].max()
    windowed_train = {}
    windowed_validate = {}
    for h, h_df in windowed.items():
        tr = h_df[h_df["rec_date_dt"] <= split_date]
        va = h_df[h_df["rec_date_dt"] > split_date]
        if len(tr) >= 10:
            windowed_train[h] = tr
        if len(va) >= 5:
            windowed_validate[h] = va

    if not windowed_train:
        logger.info("horizon별 학습 데이터 부족 — 건너뜀")
        return

    # 카테고리 점수 컬럼 — 존재하는 카테고리만 사용 (새 카테고리 도입 과도기 대응)
    _all_score_cols = [f"score_{c}" for c in CATEGORY_NAMES]
    score_cols = [c for c in _all_score_cols if c in train.columns]
    _active_cats = [c.replace("score_", "") for c in score_cols]
    if len(score_cols) < 3:
        logger.warning("점수 컬럼 %d개뿐 — %s 최적화 건너뜀", len(score_cols), market)
        return
    for col in ["excess_return_pct", "rec_date"]:
        if col not in train.columns:
            logger.warning("컬럼 %s 없음 — %s 최적화 건너뜀", col, market)
            return

    def _precompute_numpy(df: pd.DataFrame) -> dict:
        """DataFrame을 numpy 배열로 사전 변환 (루프 내 .copy() 제거용)."""
        scores = np.column_stack([df[col].values for col in score_cols])
        excess = df["excess_return_pct"].values
        dates = df["rec_date"].values
        unique_dates = np.unique(dates)
        date_indices = {d: np.where(dates == d)[0] for d in unique_dates}
        return {"scores": scores, "excess": excess, "date_indices": date_indices}

    def _evaluate_single(raw_params: np.ndarray, np_data: dict) -> float:
        """사전 계산된 numpy 배열로 초과수익률 계산 — DataFrame.copy() 없음."""
        cat_w = _softmax(raw_params[:len(_active_cats)])
        reconstructed = np_data["scores"] @ cat_w

        total_excess = 0.0
        n_dates = len(np_data["date_indices"])
        for idx in np_data["date_indices"].values():
            recon_grp = reconstructed[idx]
            excess_grp = np_data["excess"][idx]
            # NaN 점수는 순위 계산에서 제외 (argpartition은 NaN을 최댓값으로 취급)
            valid_mask = ~np.isnan(recon_grp)
            recon_valid = recon_grp[valid_mask]
            excess_valid = excess_grp[valid_mask]
            if len(recon_valid) == 0:
                continue
            top_n = min(TOP_N, len(recon_valid))
            top_idx = np.argpartition(recon_valid, -top_n)[-top_n:]
            top_excess = excess_valid[top_idx]
            valid_exc = top_excess[~np.isnan(top_excess)]
            if len(valid_exc) > 0:
                total_excess += float(valid_exc.mean())

        return total_excess / max(n_dates, 1)

    def _evaluate_weights(raw_params: np.ndarray, horizon_data: dict) -> float:
        """다중 horizon 블렌드로 초과수익률을 계산한다."""
        # horizon_data에 존재하는 horizon만 사용, 가중치 재정규화
        present = {h: avail_blend[h] for h in avail_blend if h in horizon_data}
        if not present:
            return 0.0
        p_total = sum(present.values())
        blended_excess = 0.0
        for h, blend_w in present.items():
            excess = _evaluate_single(raw_params, horizon_data[h])
            blended_excess += excess * (blend_w / p_total)

        # 정규화 페널티 (baseline과의 거리)
        cat_w = _softmax(raw_params[:len(_active_cats)])
        baseline_arr = np.array([baseline_cat.get(c, 0.2) for c in _active_cats])
        penalty = LAMBDA_REG * np.sum((cat_w - baseline_arr) ** 2)

        return -(blended_excess - penalty)  # 최소화 → 부호 반전

    # 초기값: 현재 baseline (활성 카테고리 수에 맞게 동적)
    n_cats = len(_active_cats)
    x0 = np.zeros(n_cats)
    for i, c in enumerate(_active_cats):
        x0[i] = np.log(max(baseline_cat.get(c, 0.2), 0.01))

    # DataFrame → numpy 사전 변환 (minimize 루프 내 .copy() 제거)
    np_train = {h: _precompute_numpy(df) for h, df in windowed_train.items()}

    # 최적화 실행
    try:
        result = minimize(_evaluate_weights, x0, args=(np_train,), method="Nelder-Mead",
                          options={"maxiter": 500, "xatol": 1e-4, "fatol": 1e-4})
    except Exception as e:
        logger.error("scipy.minimize 예외 (%s): %s — baseline 유지", market, e)
        _save_log(weights_path, baseline, baseline_cat, 0.0, len(window_data), accepted=False)
        return

    if not result.success:
        logger.warning("최적화 미수렴 (%s): %s — baseline 유지", market, result.message)
        _save_log(weights_path, baseline, baseline_cat, 0.0, len(window_data), accepted=False)
        return

    opt_cat_w = _softmax(result.x[:n_cats])
    new_cat_weights = {c: float(round(opt_cat_w[i], 4)) for i, c in enumerate(_active_cats)}

    # 변동 제한
    new_cat_weights = _clamp_weights(new_cat_weights, baseline_cat, MAX_WEIGHT_CHANGE)

    # 검증: validate에서 개선되었는지 확인
    if not windowed_validate:
        logger.info("검증 데이터 부족 — 과적합 방지를 위해 기존 가중치 유지")
        _save_log(weights_path, baseline, new_cat_weights, 0.0, len(window_data), accepted=False)
        return
    np_val = {h: _precompute_numpy(df) for h, df in windowed_validate.items()}
    old_val_score = -_evaluate_weights(x0, np_val)
    new_x = np.array([np.log(max(new_cat_weights[c], 0.01)) for c in _active_cats])
    new_val_score = -_evaluate_weights(new_x, np_val)

    improvement = new_val_score - old_val_score
    logger.info("최적화 결과: baseline %.4f → optimized %.4f (개선 %.4f%%)",
                old_val_score, new_val_score, improvement)

    if pd.isna(improvement) or improvement < MIN_IMPROVEMENT:
        logger.info("개선 %.4f%% < %.1f%% — 기존 가중치 유지", improvement, MIN_IMPROVEMENT)
        # 로그만 기록
        _save_log(weights_path, baseline, new_cat_weights, improvement, len(window_data), accepted=False)
        return

    # 가중치 저장
    today = datetime.now().strftime("%Y-%m-%d")
    result_data = {
        "current_weights": {
            "category_weights": new_cat_weights,
            "scoring_blend": baseline["scoring_blend"],
            "effective_date": today,
            "data_window": f"{window_data['rec_date_dt'].min().strftime('%Y-%m-%d')} ~ "
                           f"{window_data['rec_date_dt'].max().strftime('%Y-%m-%d')}",
        },
        "baseline_weights": baseline,
        "history": [],
    }

    # 기존 이력 유지
    if weights_path.exists():
        try:
            with open(weights_path, encoding="utf-8") as f:
                old_data = json.load(f)
            result_data["history"] = old_data.get("history", [])
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("가중치 이력 로드 실패 (초기화): %s", e)

    result_data["history"].append({
        "date": today,
        "old_weights": baseline_cat,
        "new_weights": new_cat_weights,
        "improvement_pct": round(improvement, 4),
        "n_samples": len(window_data),
        "accepted": True,
    })
    # 이력 무한 성장 방지: 최근 MAX_HISTORY_ENTRIES건만 보관
    if len(result_data["history"]) > MAX_HISTORY_ENTRIES:
        result_data["history"] = result_data["history"][-MAX_HISTORY_ENTRIES:]

    try:
        _atomic_json_write(weights_path, result_data)
        logger.info("가중치 자동 조정 완료: %s", new_cat_weights)
    except OSError as e:
        logger.error("가중치 저장 실패: %s", e)


def _save_log(
    weights_path: Path,
    baseline: dict,
    attempted_weights: dict,
    improvement: float,
    n_samples: int,
    accepted: bool,
) -> None:
    """최적화 시도 로그를 기록한다 (거부된 경우 포함)."""
    today = datetime.now().strftime("%Y-%m-%d")

    if weights_path.exists():
        try:
            with open(weights_path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("가중치 파일 읽기 실패, 초기화: %s", e)
            data = {"current_weights": {}, "baseline_weights": baseline, "history": []}
    else:
        data = {
            "current_weights": {},
            "baseline_weights": baseline,
            "history": [],
        }

    data["last_attempted_date"] = today
    data["history"].append({
        "date": today,
        "old_weights": baseline.get("category_weights", {}),
        "new_weights": attempted_weights,
        "improvement_pct": round(improvement, 4) if pd.notna(improvement) else 0.0,
        "n_samples": n_samples,
        "accepted": accepted,
    })
    # 이력 무한 성장 방지: 최근 MAX_HISTORY_ENTRIES건만 보관
    if len(data["history"]) > MAX_HISTORY_ENTRIES:
        data["history"] = data["history"][-MAX_HISTORY_ENTRIES:]

    try:
        _atomic_json_write(weights_path, data)
    except OSError as e:
        logger.error("최적화 로그 저장 실패: %s", e)
