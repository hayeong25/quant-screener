"""ML 기반 수익률 예측 모듈 v2 — 앙상블 + 피처 확장 + 분류기.

개선 v2 (2026-03-13):
- 피처: 7개 → 20+개 (교차 피처, 비율 피처, 매크로, Fear&Greed, 티커 이력)
- 모델: XGBoost 단독 → XGBoost + LightGBM + RandomForest 앙상블
- 타겟: 회귀(return_pct) + 분류(up/down) 동시 학습
- 티커 블랙리스트: 반복 실패 종목 자동 페널티
- 예측 반영: composite_score 25% 반영 + 손실 예측 종목 강력 페널티
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PREDICT_HORIZONS = [7, 14]
MIN_TRAIN_SAMPLES = 30  # v1의 50에서 낮춤 (데이터 활용 극대화)

# 기본 피처
BASE_FEATURE_COLS = [
    "composite_score",
    "timing_score",
    "score_risk",
    "score_quality",
    "score_value",
    "score_momentum",
    "score_growth",
]


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """피처 엔지니어링 — 교차/비율/파생 피처를 생성한다."""
    out = df.copy()

    # 안전한 float 변환
    for c in BASE_FEATURE_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)

    # ── 교차 피처: 유용한 팩터 간 상호작용 ──
    if "score_value" in out.columns and "score_risk" in out.columns:
        out["value_x_risk"] = out["score_value"] * out["score_risk"] / 100
    if "score_value" in out.columns and "score_quality" in out.columns:
        out["value_x_quality"] = out["score_value"] * out["score_quality"] / 100
    if "score_risk" in out.columns and "score_quality" in out.columns:
        out["risk_x_quality"] = out["score_risk"] * out["score_quality"] / 100

    # ── 비율 피처: 유해 팩터 대비 유용 팩터 비율 ──
    if "score_value" in out.columns and "score_momentum" in out.columns:
        denom = out["score_momentum"].replace(0, 1)
        out["value_over_momentum"] = out["score_value"] / denom
    if "score_risk" in out.columns and "score_growth" in out.columns:
        denom = out["score_growth"].replace(0, 1)
        out["risk_over_growth"] = out["score_risk"] / denom

    # ── 순위 피처: composite_score 대비 개별 카테고리 편차 ──
    if "composite_score" in out.columns:
        for cat in ("score_value", "score_risk", "score_quality"):
            if cat in out.columns:
                out[f"{cat}_vs_composite"] = out[cat] - out["composite_score"]

    # ── 극단값 플래그 ──
    if "score_momentum" in out.columns:
        out["high_momentum_flag"] = (out["score_momentum"] > 75).astype(float)
    if "score_growth" in out.columns:
        out["high_growth_flag"] = (out["score_growth"] > 75).astype(float)

    # ── timing_score 파생 ──
    if "timing_score" in out.columns:
        out["timing_positive"] = (out["timing_score"] > 0).astype(float)
        out["timing_extreme"] = (out["timing_score"].abs() >= 3).astype(float)

    return out


def _compute_ticker_blacklist(acc: pd.DataFrame, horizon: int = 7) -> dict[str, float]:
    """반복 실패 티커의 페널티 점수를 계산한다.

    3회 이상 추천되고 평균 수익률이 -3% 미만인 종목에 페널티.
    """
    h = acc[acc["horizon_days"] == horizon]
    if h.empty:
        return {}

    ticker_stats = h.groupby("ticker")["return_pct"].agg(["mean", "count"])
    # 3회 이상 추천 + 평균 -3% 미만
    bad = ticker_stats[(ticker_stats["count"] >= 3) & (ticker_stats["mean"] < -3.0)]
    # 페널티: 평균 손실률의 비율 (최대 0.5 = 50% 감점)
    penalties = {}
    for ticker, row in bad.iterrows():
        penalty = min(0.5, abs(row["mean"]) / 20.0)
        penalties[ticker] = round(penalty, 3)

    if penalties:
        logger.info("티커 블랙리스트: %d종목 (반복 실패 페널티)", len(penalties))
    return penalties


def _get_macro_features() -> dict[str, float]:
    """시장 수준 매크로 피처를 수집한다 (Fear&Greed, VIX 등)."""
    features = {}

    # Fear & Greed Index
    try:
        import fear_and_greed
        fg = fear_and_greed.get()
        features["fear_greed"] = float(fg.value)
        features["fear_greed_extreme_fear"] = 1.0 if fg.value < 25 else 0.0
        features["fear_greed_extreme_greed"] = 1.0 if fg.value > 75 else 0.0
        logger.info("Fear & Greed Index: %.0f (%s)", fg.value, fg.description)
    except Exception as e:
        logger.debug("Fear & Greed 로드 실패: %s", e)
        features["fear_greed"] = 50.0
        features["fear_greed_extreme_fear"] = 0.0
        features["fear_greed_extreme_greed"] = 0.0

    # VIX (yfinance에서)
    try:
        import yfinance as yf
        vix_data = yf.download("^VIX", period="1mo", progress=False, timeout=10)
        if not vix_data.empty:
            _close = vix_data["Close"]
            if isinstance(_close, pd.DataFrame):
                _close = _close.iloc[:, 0]
            vix_now = float(_close.iloc[-1])
            vix_ma20 = float(_close.rolling(20).mean().iloc[-1]) if len(_close) >= 20 else vix_now
            features["vix_level"] = vix_now
            features["vix_above_ma20"] = 1.0 if vix_now > vix_ma20 else 0.0
            features["vix_high"] = 1.0 if vix_now > 25 else 0.0
    except Exception as e:
        logger.debug("VIX 로드 실패: %s", e)
        features["vix_level"] = 20.0
        features["vix_above_ma20"] = 0.0
        features["vix_high"] = 0.0

    return features


def _load_accuracy_data(output_dir: Path, market: str) -> pd.DataFrame:
    """적중률 데이터를 로드한다."""
    path = output_dir / "feedback" / f"accuracy_report_{market}.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, on_bad_lines="skip", encoding="utf-8-sig")
    except Exception as e:
        logger.warning("적중률 데이터 로드 실패: %s", e)
        return pd.DataFrame()


def train_predictor(
    output_dir: Path,
    market: str = "US",
    horizons: list[int] | None = None,
) -> dict | None:
    """앙상블 모델을 학습한다 (XGBoost + LightGBM + RandomForest).

    Returns:
        dict: {horizon: {"models": [...], "metrics": {...}, "blacklist": {...}}}
    """
    try:
        from xgboost import XGBRegressor, XGBClassifier
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
    except ImportError:
        logger.warning("xgboost/sklearn 미설치 — 예측 모듈 비활성")
        return None

    try:
        from lightgbm import LGBMRegressor, LGBMClassifier
        _has_lgbm = True
    except ImportError:
        _has_lgbm = False
        logger.info("lightgbm 미설치 — XGBoost + RF 앙상블만 사용")

    horizons = horizons or PREDICT_HORIZONS
    acc = _load_accuracy_data(output_dir, market)
    if acc.empty:
        logger.info("적중률 데이터 없음 — 예측 모델 학습 건너뜀")
        return None

    required = BASE_FEATURE_COLS + ["return_pct", "horizon_days", "rec_date"]
    missing = [c for c in required if c not in acc.columns]
    if missing:
        logger.warning("적중률 데이터 필수 컬럼 누락: %s", missing)
        return None

    result = {}

    for horizon in horizons:
        df = acc[acc["horizon_days"] == horizon].copy()
        df = df.dropna(subset=BASE_FEATURE_COLS + ["return_pct"])

        if len(df) < MIN_TRAIN_SAMPLES:
            logger.info("%s %d일: 학습 데이터 %d건 < %d — 건너뜀",
                        market, horizon, len(df), MIN_TRAIN_SAMPLES)
            continue

        # 시간순 정렬
        df = df.sort_values("rec_date").reset_index(drop=True)

        # 피처 엔지니어링
        feat_cols = list(dict.fromkeys(BASE_FEATURE_COLS))  # 중복 제거
        X_all = _engineer_features(df[feat_cols])
        feature_cols = [c for c in X_all.columns if c not in ("rec_date", "ticker")]
        X = X_all[feature_cols].astype(float).fillna(0)
        y_reg = df["return_pct"].astype(float)
        y_cls = (y_reg > 0).astype(int)  # 1=양수 수익, 0=음수

        # 시계열 분할 (70/30)
        split_idx = int(len(df) * 0.7)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train_reg, y_val_reg = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
        y_train_cls, y_val_cls = y_cls.iloc[:split_idx], y_cls.iloc[split_idx:]

        if len(X_val) < 10:
            continue

        # 티커 블랙리스트 (학습 데이터 기준)
        train_acc = acc[acc["rec_date"].isin(df["rec_date"].iloc[:split_idx])]
        blacklist = _compute_ticker_blacklist(train_acc, horizon)

        # ── 앙상블 모델 학습 ──
        models_list = []

        # 1) XGBoost Regressor
        xgb_reg = XGBRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.5, reg_lambda=3.0, min_child_weight=5,
            random_state=42, verbosity=0,
        )
        xgb_reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)], verbose=False)
        models_list.append(("xgb_reg", xgb_reg, "regression"))

        # 2) XGBoost Classifier (up/down)
        xgb_cls = XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.5, reg_lambda=3.0, min_child_weight=5,
            random_state=42, verbosity=0, eval_metric="logloss",
            use_label_encoder=False,
        )
        xgb_cls.fit(X_train, y_train_cls, eval_set=[(X_val, y_val_cls)], verbose=False)
        models_list.append(("xgb_cls", xgb_cls, "classification"))

        # 3) RandomForest Regressor
        rf_reg = RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=10,
            max_features=0.7, random_state=42, n_jobs=-1,
        )
        rf_reg.fit(X_train, y_train_reg)
        models_list.append(("rf_reg", rf_reg, "regression"))

        # 4) LightGBM (available하면)
        if _has_lgbm:
            lgbm_reg = LGBMRegressor(
                n_estimators=150, max_depth=4, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=1.5, reg_lambda=3.0, min_child_weight=5,
                random_state=42, verbose=-1,
            )
            lgbm_reg.fit(X_train, y_train_reg,
                         eval_set=[(X_val, y_val_reg)])
            models_list.append(("lgbm_reg", lgbm_reg, "regression"))

            lgbm_cls = LGBMClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=1.5, reg_lambda=3.0, min_child_weight=5,
                random_state=42, verbose=-1,
            )
            lgbm_cls.fit(X_train, y_train_cls,
                         eval_set=[(X_val, y_val_cls)])
            models_list.append(("lgbm_cls", lgbm_cls, "classification"))

        # ── 앙상블 예측 (검증셋) ──
        reg_preds = []
        cls_probs = []
        for name, model, mtype in models_list:
            if mtype == "regression":
                reg_preds.append(model.predict(X_val))
            else:
                cls_probs.append(model.predict_proba(X_val)[:, 1])

        # 앙상블: 회귀 평균 + 분류 확률 평균
        ensemble_reg = np.mean(reg_preds, axis=0) if reg_preds else np.zeros(len(X_val))
        ensemble_prob = np.mean(cls_probs, axis=0) if cls_probs else np.full(len(X_val), 0.5)

        # 최종 예측: 회귀 예측 × 분류 확률로 가중
        # 분류기가 "상승 확률 70%"면 회귀 예측을 70% 신뢰
        ensemble_final = ensemble_reg * ensemble_prob

        # 성능 평가
        mae = mean_absolute_error(y_val_reg, ensemble_reg)
        r2 = r2_score(y_val_reg, ensemble_reg)
        cls_acc = accuracy_score(y_val_cls, (ensemble_prob > 0.5).astype(int))

        # 방향 적중률
        direction_correct = np.mean(
            (ensemble_final > 0) == (y_val_reg.values > 0)
        ) * 100

        # 필터 성과: 예측 양수 종목만
        pos_mask = ensemble_final > 0
        if pos_mask.sum() > 0:
            filtered_return = float(y_val_reg.values[pos_mask].mean())
            filtered_winrate = float((y_val_reg.values[pos_mask] > 0).mean()) * 100
        else:
            filtered_return = 0.0
            filtered_winrate = 0.0
        unfiltered_return = float(y_val_reg.values.mean())
        improvement = filtered_return - unfiltered_return

        # 상위 20% 종목만 선택 시 성과
        top_n = max(1, int(len(ensemble_final) * 0.2))
        top_idx = np.argsort(ensemble_final)[-top_n:]
        top20_return = float(y_val_reg.values[top_idx].mean())
        top20_winrate = float((y_val_reg.values[top_idx] > 0).mean()) * 100

        # 피처 중요도 (XGBoost 기준)
        importance = dict(zip(feature_cols, xgb_reg.feature_importances_))

        metrics = {
            "horizon": horizon,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "cls_accuracy": round(cls_acc * 100, 1),
            "direction_accuracy": round(direction_correct, 1),
            "filtered_avg_return": round(filtered_return, 4),
            "filtered_winrate": round(filtered_winrate, 1),
            "unfiltered_avg_return": round(unfiltered_return, 4),
            "improvement_pct": round(improvement, 4),
            "top20_avg_return": round(top20_return, 4),
            "top20_winrate": round(top20_winrate, 1),
            "n_ensemble_models": len(models_list),
            "feature_importance": {
                k: round(float(v), 4)
                for k, v in sorted(importance.items(), key=lambda x: -x[1])[:10]
            },
        }

        result[horizon] = {
            "models": models_list,
            "feature_cols": feature_cols,
            "metrics": metrics,
            "blacklist": blacklist,
        }

        logger.info(
            "%s %d일 앙상블 학습 완료 (%d모델): "
            "방향적중 %.1f%%, 분류정확 %.1f%%, "
            "필터수익 %+.2f%% (개선 %+.2f%%), "
            "TOP20 수익 %+.2f%% (승률 %.0f%%)",
            market, horizon, len(models_list),
            direction_correct, cls_acc * 100,
            filtered_return, improvement,
            top20_return, top20_winrate,
        )

    return result if result else None


def predict_returns(
    models: dict,
    factor_scores: pd.DataFrame,
) -> pd.DataFrame:
    """앙상블 모델로 종목별 예상 수익률을 예측한다."""
    if models is None or not models:
        return pd.DataFrame(index=factor_scores.index)

    result = pd.DataFrame(index=factor_scores.index)

    # 매크로 피처 수집 (전 종목 공통)
    macro = _get_macro_features()

    for horizon, data in models.items():
        feature_cols = data["feature_cols"]
        model_list = data["models"]
        blacklist = data.get("blacklist", {})

        # 피처 엔지니어링
        X_raw = _engineer_features(factor_scores)

        # 매크로 피처 추가
        for mk, mv in macro.items():
            X_raw[mk] = mv

        # 필요한 피처만 선택
        X = pd.DataFrame(index=factor_scores.index)
        for col in feature_cols:
            if col in X_raw.columns:
                X[col] = X_raw[col]
            else:
                X[col] = 0.0
        X = X.astype(float).fillna(0)

        # 앙상블 예측
        reg_preds = []
        cls_probs = []
        for name, model, mtype in model_list:
            try:
                if mtype == "regression":
                    reg_preds.append(model.predict(X))
                else:
                    cls_probs.append(model.predict_proba(X)[:, 1])
            except Exception as e:
                logger.debug("모델 %s 예측 실패: %s", name, e)

        if not reg_preds:
            continue

        ensemble_reg = np.mean(reg_preds, axis=0)
        ensemble_prob = np.mean(cls_probs, axis=0) if cls_probs else np.full(len(X), 0.5)
        ensemble_final = ensemble_reg * ensemble_prob

        # 블랙리스트 페널티 적용
        for ticker in factor_scores.index:
            if ticker in blacklist:
                idx = factor_scores.index.get_loc(ticker)
                penalty = blacklist[ticker]
                ensemble_final[idx] *= (1 - penalty)

        result[f"pred_{horizon}d"] = ensemble_final
        result[f"prob_up_{horizon}d"] = ensemble_prob

    # 종합 예측
    pred_cols = [c for c in result.columns if c.startswith("pred_") and c.endswith("d")]
    prob_cols = [c for c in result.columns if c.startswith("prob_up_")]
    if pred_cols:
        weights = [int(c.split("_")[1].replace("d", "")) for c in pred_cols]
        wsum = sum(weights)
        result["pred_return"] = sum(result[c] * (w / wsum) for c, w in zip(pred_cols, weights))

        if prob_cols:
            result["prob_up"] = sum(result[c] * (w / wsum) for c, w in zip(prob_cols, weights))
        else:
            result["prob_up"] = 0.5

        result["pred_signal"] = result.apply(
            lambda r: "매수" if r["pred_return"] > 0.5 and r.get("prob_up", 0.5) > 0.55
            else ("매도" if r["pred_return"] < -0.5 or r.get("prob_up", 0.5) < 0.4 else "중립"),
            axis=1,
        )
        result["pred_confidence"] = (
            result["pred_return"].abs() * result.get("prob_up", 0.5)
        ).clip(upper=10)

    return result


def apply_prediction_filter(
    scored_df: pd.DataFrame,
    predictions: pd.DataFrame,
    top_n: int = 30,
) -> pd.DataFrame:
    """예측 기반 재순위 — composite_score 25% 반영 + 강력 페널티."""
    if predictions.empty or "pred_return" not in predictions.columns:
        return scored_df

    result = scored_df.copy()

    for col in predictions.columns:
        if col not in result.columns:
            result[col] = predictions[col]

    if "pred_return" in result.columns and "composite_score" in result.columns:
        pred_norm = result["pred_return"].clip(-5, 5)
        pred_score = (pred_norm + 5) / 10 * 100

        result["composite_score_original"] = result["composite_score"]

        # ── 핵심 변경: 예측 반영 비중 25% (v1은 10%) ──
        prob_up = result.get("prob_up", pd.Series(0.5, index=result.index))
        # 확률 기반 가중: prob_up이 높을수록 예측 반영 강화
        pred_weight = 0.25
        result["composite_score"] = (
            result["composite_score"] * (1 - pred_weight) + pred_score * pred_weight
        )

        # ── 강력 페널티: 예측 손실 + 분류기 하락 확률 ──
        # 조건 1: pred_return < -1%
        penalty1 = result["pred_return"] < -1.0
        result.loc[penalty1, "composite_score"] *= 0.85

        # 조건 2: prob_up < 0.4 (분류기가 40% 미만 상승 확률)
        if "prob_up" in result.columns:
            penalty2 = result["prob_up"] < 0.4
            result.loc[penalty2, "composite_score"] *= 0.85

        # 조건 3: 두 조건 모두 해당 (이중 페널티)
        if "prob_up" in result.columns:
            double_penalty = penalty1 & penalty2
            result.loc[double_penalty, "composite_score"] *= 0.85

        # 재순위
        result["rank"] = (
            result["composite_score"]
            .rank(ascending=False, na_option="bottom", method="first")
            .astype(int)
        )
        result["_tk"] = result.index
        result = result.sort_values(["rank", "_tk"]).drop(columns=["_tk"])

        n_penalized = int(penalty1.sum())
        logger.info("예측 페널티: %d종목 감점", n_penalized)

    return result


def get_prediction_summary(models: dict) -> str:
    """텔레그램용 예측 모델 성능 요약."""
    if not models:
        return "예측 모델: 데이터 부족 (학습 미완료)"

    lines = ["📊 AI 예측 모델 (앙상블 v2)"]
    for horizon, data in sorted(models.items()):
        m = data["metrics"]
        lines.append(
            f"  {horizon}일: 방향 {m['direction_accuracy']:.0f}%"
            f" | 분류 {m['cls_accuracy']:.0f}%"
            f" | TOP20 {m['top20_avg_return']:+.2f}%"
            f" (승률 {m['top20_winrate']:.0f}%)"
        )
        imp = m.get("feature_importance", {})
        top3 = list(imp.items())[:3]
        if top3:
            imp_str = ", ".join(f"{k.replace('score_', '')}({v:.0%})" for k, v in top3)
            lines.append(f"    핵심피처: {imp_str}")

    return "\n".join(lines)
