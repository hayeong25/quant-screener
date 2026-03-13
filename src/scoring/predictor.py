"""ML 기반 수익률 예측 모듈 — 과거 추천 적중률 데이터로 학습하여 예측한다.

XGBoost 모델로 팩터 점수 → N일 후 수익률을 예측하고,
예측 수익률이 양수인 종목만 추천 (적중률 향상).

학습 데이터: output/feedback/accuracy_report_{market}.csv
피처: composite_score, timing_score, score_risk/quality/value/momentum/growth
타겟: return_pct (N일 후 실제 수익률)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 예측에 사용할 horizon (일)
PREDICT_HORIZONS = [7, 14]
# 최소 학습 데이터 수
MIN_TRAIN_SAMPLES = 50

# 피처 컬럼
FEATURE_COLS = [
    "composite_score",
    "timing_score",
    "score_risk",
    "score_quality",
    "score_value",
    "score_momentum",
    "score_growth",
]


def _load_accuracy_data(output_dir: Path, market: str) -> pd.DataFrame:
    """적중률 데이터를 로드한다."""
    path = output_dir / "feedback" / f"accuracy_report_{market}.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, on_bad_lines="skip", encoding="utf-8-sig")
        return df
    except Exception as e:
        logger.warning("적중률 데이터 로드 실패: %s", e)
        return pd.DataFrame()


def train_predictor(
    output_dir: Path,
    market: str = "US",
    horizons: list[int] | None = None,
) -> dict | None:
    """적중률 데이터로 XGBoost 모델을 학습한다.

    Returns:
        dict: {horizon: {"model": model, "metrics": {...}}} 또는 데이터 부족 시 None
    """
    try:
        from xgboost import XGBRegressor
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import mean_absolute_error, r2_score
    except ImportError:
        logger.warning("xgboost/sklearn 미설치 — 예측 모듈 비활성")
        return None

    horizons = horizons or PREDICT_HORIZONS
    acc = _load_accuracy_data(output_dir, market)
    if acc.empty:
        logger.info("적중률 데이터 없음 — 예측 모델 학습 건너뜀")
        return None

    # 필수 컬럼 확인
    required = FEATURE_COLS + ["return_pct", "horizon_days", "rec_date"]
    missing = [c for c in required if c not in acc.columns]
    if missing:
        logger.warning("적중률 데이터 필수 컬럼 누락: %s", missing)
        return None

    models = {}

    for horizon in horizons:
        df = acc[acc["horizon_days"] == horizon].copy()
        df = df.dropna(subset=FEATURE_COLS + ["return_pct"])

        if len(df) < MIN_TRAIN_SAMPLES:
            logger.info(
                "%s %d일 horizon: 학습 데이터 %d건 < 최소 %d건 — 건너뜀",
                market, horizon, len(df), MIN_TRAIN_SAMPLES,
            )
            continue

        # 시간순 정렬 (look-ahead bias 방지)
        df = df.sort_values("rec_date").reset_index(drop=True)

        X = df[FEATURE_COLS].astype(float)
        y = df["return_pct"].astype(float)

        # 시계열 분할 (70/30)
        split_idx = int(len(df) * 0.7)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        if len(X_val) < 10:
            logger.info("%s %d일: 검증 데이터 부족 — 건너뜀", market, horizon)
            continue

        # XGBoost 학습 (과적합 방지 보수적 설정)
        model = XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            min_child_weight=5,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # 검증 성능
        y_pred_val = model.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred_val)
        r2 = r2_score(y_val, y_pred_val)

        # 방향 적중률 (예측 부호 = 실제 부호)
        direction_correct = np.mean(
            (y_pred_val > 0) == (y_val.values > 0)
        ) * 100

        # 예측 양수 종목만 필터 시 성과
        pos_mask = y_pred_val > 0
        if pos_mask.sum() > 0:
            filtered_return = float(y_val.values[pos_mask].mean())
            unfiltered_return = float(y_val.values.mean())
            improvement = filtered_return - unfiltered_return
        else:
            filtered_return = 0.0
            unfiltered_return = float(y_val.values.mean())
            improvement = 0.0

        metrics = {
            "horizon": horizon,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "direction_accuracy": round(direction_correct, 1),
            "filtered_avg_return": round(filtered_return, 4),
            "unfiltered_avg_return": round(unfiltered_return, 4),
            "improvement_pct": round(improvement, 4),
        }

        # 피처 중요도
        importance = dict(zip(FEATURE_COLS, model.feature_importances_))
        metrics["feature_importance"] = {
            k: round(float(v), 4)
            for k, v in sorted(importance.items(), key=lambda x: -x[1])
        }

        models[horizon] = {"model": model, "metrics": metrics}
        logger.info(
            "%s %d일 예측 모델 학습 완료: MAE=%.4f, R²=%.4f, 방향적중률=%.1f%%, "
            "필터 수익=%.2f%% (개선 %+.2f%%)",
            market, horizon, mae, r2, direction_correct,
            filtered_return, improvement,
        )

    if not models:
        logger.info("학습 가능한 모델 없음 (데이터 부족)")
        return None

    return models


def predict_returns(
    models: dict,
    factor_scores: pd.DataFrame,
) -> pd.DataFrame:
    """학습된 모델로 종목별 예상 수익률을 예측한다.

    Args:
        models: train_predictor()의 반환값
        factor_scores: CompositeScorer.score()의 결과 (score_* 컬럼 포함)

    Returns:
        DataFrame: 인덱스=ticker, 컬럼=pred_{horizon}d, pred_signal
    """
    if models is None or not models:
        return pd.DataFrame(index=factor_scores.index)

    result = pd.DataFrame(index=factor_scores.index)

    # 피처 준비
    available_cols = [c for c in FEATURE_COLS if c in factor_scores.columns]
    missing_cols = [c for c in FEATURE_COLS if c not in factor_scores.columns]

    if len(available_cols) < 3:
        logger.warning("예측 피처 부족 (%d/%d) — 예측 건너뜀", len(available_cols), len(FEATURE_COLS))
        return result

    X = factor_scores[available_cols].copy()
    # 누락 피처는 0으로 채우기
    for mc in missing_cols:
        X[mc] = 0.0
    X = X[FEATURE_COLS].astype(float)

    # NaN 처리
    X = X.fillna(0.0)

    for horizon, model_data in models.items():
        model = model_data["model"]
        preds = model.predict(X)
        col_name = f"pred_{horizon}d"
        result[col_name] = preds

    # 종합 예측 신호: 모든 horizon 예측의 가중 평균
    pred_cols = [c for c in result.columns if c.startswith("pred_")]
    if pred_cols:
        # 장기 horizon에 더 높은 가중치
        weights = []
        for col in pred_cols:
            h = int(col.replace("pred_", "").replace("d", ""))
            weights.append(h)
        weight_sum = sum(weights)
        weighted_avg = sum(
            result[col] * (w / weight_sum)
            for col, w in zip(pred_cols, weights)
        )
        result["pred_return"] = weighted_avg
        result["pred_signal"] = result["pred_return"].apply(
            lambda x: "매수" if x > 0.5 else ("중립" if x > -0.5 else "매도")
        )
        result["pred_confidence"] = result["pred_return"].abs().clip(upper=10)

    return result


def apply_prediction_filter(
    scored_df: pd.DataFrame,
    predictions: pd.DataFrame,
    top_n: int = 30,
) -> pd.DataFrame:
    """예측 수익률로 추천 종목을 필터링/재순위한다.

    기존 composite_score 순위에 예측 수익률을 반영하여
    예측 손실 종목을 제외하고 최종 순위를 산출한다.

    Args:
        scored_df: CompositeScorer.score() 결과
        predictions: predict_returns() 결과
        top_n: 최종 추천 종목 수

    Returns:
        재순위된 DataFrame
    """
    if predictions.empty or "pred_return" not in predictions.columns:
        return scored_df

    result = scored_df.copy()

    # 예측 수익률 병합
    for col in predictions.columns:
        if col in result.columns:
            continue
        result[col] = predictions[col]

    # 예측 기반 복합 점수 조정
    # composite_score의 5%를 예측 수익률로 대체
    if "pred_return" in result.columns and "composite_score" in result.columns:
        pred_norm = result["pred_return"].clip(-5, 5)
        # -5~+5% 예측을 0~100 스케일로 변환
        pred_score = (pred_norm + 5) / 10 * 100

        # 기존 점수 95% + 예측 점수 5% (보수적 반영)
        result["composite_score_original"] = result["composite_score"]
        result["composite_score"] = (
            result["composite_score"] * 0.90 + pred_score * 0.10
        )

        # 예측 손실 종목 페널티: pred_return < -1% 이면 추가 페널티
        penalty_mask = result["pred_return"] < -1.0
        result.loc[penalty_mask, "composite_score"] *= 0.9

        # 재순위
        result["rank"] = (
            result["composite_score"]
            .rank(ascending=False, na_option="bottom", method="first")
            .astype(int)
        )
        result["_tk"] = result.index
        result = result.sort_values(["rank", "_tk"]).drop(columns=["_tk"])

        n_filtered = penalty_mask.sum()
        if n_filtered > 0:
            logger.info("예측 기반 페널티 적용: %d종목 (pred_return < -1%%)", n_filtered)

    return result


def get_prediction_summary(models: dict) -> str:
    """텔레그램/대시보드용 예측 모델 성능 요약."""
    if not models:
        return "예측 모델: 데이터 부족 (학습 미완료)"

    lines = ["📊 예측 모델 성능"]
    for horizon, data in sorted(models.items()):
        m = data["metrics"]
        lines.append(
            f"  {horizon}일: 방향적중 {m['direction_accuracy']:.0f}%"
            f" | 필터수익 {m['filtered_avg_return']:+.2f}%"
            f" (개선 {m['improvement_pct']:+.2f}%)"
        )
        # 상위 3개 중요 피처
        imp = m.get("feature_importance", {})
        top3 = list(imp.items())[:3]
        if top3:
            imp_str = ", ".join(f"{k.replace('score_', '')}({v:.0%})" for k, v in top3)
            lines.append(f"    주요피처: {imp_str}")

    return "\n".join(lines)
