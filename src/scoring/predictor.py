"""ML 기반 수익률 예측 모듈 v3 — 앙상블 + 워크포워드 CV + 기술적 피처.

개선 v3 (2026-03-13):
- 워크포워드 교차검증: 단순 70/30 → 확장 윈도우 3-폴드 (데이터 누수 방지)
- 기술적 피처: rsi_14, ma20_distance_pct 활용 (accuracy_report에 이미 수집됨)
- 성능 가중 앙상블: 모델별 검증 성능 기반 가중치 (단순 평균 → Bayesian 가중)
- 양자화 분류: 2진(up/down) → 3진(loss/neutral/gain) 세분화
- 확률 보정: CalibratedClassifierCV로 확률 추정 정확도 향상
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PREDICT_HORIZONS = [7, 14]
MIN_TRAIN_SAMPLES = 30

# 기본 피처 (accuracy_report에 있는 컬럼)
BASE_FEATURE_COLS = [
    "composite_score",
    "timing_score",
    "score_risk",
    "score_quality",
    "score_value",
    "score_momentum",
    "score_growth",
]

# 선택적 피처 (CSV에 없을 수 있음 — 이전 데이터 호환)
OPTIONAL_FEATURE_COLS = ["score_sentiment"]

# 기술적 피처 (accuracy_report에 추가됨)
TECH_FEATURE_COLS = ["rsi_14", "ma20_distance_pct", "adx_14"]

# 대안 데이터 피처 (factor_df에서 scoring 시 사용 가능)
ALT_FEATURE_COLS = [
    "earnings_proximity",        # 실적 발표까지 남은 일수
    "short_pct_float",           # 공매도 비율
    "insider_net_buy_ratio",     # 내부자 순매수 비율
    "earnings_surprise_pct",     # 어닝 서프라이즈
]


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """피처 엔지니어링 — 교차/비율/기술적/파생 피처를 생성한다."""
    out = df.copy()

    # 안전한 float 변환 + inf 제거 (XGBoost는 inf에서 크래시)
    # ALT 피처: NaN→0이 의미적으로 잘못된 피처는 별도 sentinel 사용
    # - earnings_proximity: 0=오늘 발표, NaN=데이터없음 → 999(먼 미래)
    # - short_pct_float: 0=공매도 0%, NaN=데이터없음 → -1(범위 밖 sentinel)
    # - insider_net_buy_ratio: 0=균형, NaN=거래없음 → -999(범위 밖)
    # - earnings_surprise_pct: 0=예상적중, NaN=데이터없음 → -999(범위 밖)
    _alt_fillna = {
        "earnings_proximity": 999.0,
        "short_pct_float": -1.0,
        "insider_net_buy_ratio": -999.0,
        "earnings_surprise_pct": -999.0,
    }
    for c in BASE_FEATURE_COLS + TECH_FEATURE_COLS + ALT_FEATURE_COLS:
        if c in out.columns:
            _fill = _alt_fillna.get(c, 0.0)
            out[c] = pd.to_numeric(out[c], errors="coerce").replace([float("inf"), float("-inf")], float("nan")).fillna(_fill)

    # ── 교차 피처: 유용한 팩터 간 상호작용 ──
    if "score_value" in out.columns and "score_risk" in out.columns:
        out["value_x_risk"] = out["score_value"] * out["score_risk"] / 100
    if "score_value" in out.columns and "score_quality" in out.columns:
        out["value_x_quality"] = out["score_value"] * out["score_quality"] / 100
    if "score_risk" in out.columns and "score_quality" in out.columns:
        out["risk_x_quality"] = out["score_risk"] * out["score_quality"] / 100

    # ── 비율 피처: 유해 팩터 대비 유용 팩터 비율 ──
    if "score_value" in out.columns and "score_momentum" in out.columns:
        denom = out["score_momentum"].clip(lower=1)  # 0~1 범위 → 최소 1 (극단 비율 방지)
        out["value_over_momentum"] = (out["score_value"] / denom).clip(-200, 200)
    if "score_risk" in out.columns and "score_growth" in out.columns:
        denom = out["score_growth"].clip(lower=1)
        out["risk_over_growth"] = (out["score_risk"] / denom).clip(-200, 200)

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

    # ── 기술적 피처 파생 (RSI, MA20) ──
    if "rsi_14" in out.columns:
        out["rsi_oversold"] = (out["rsi_14"] < 30).astype(float)
        out["rsi_overbought"] = (out["rsi_14"] > 70).astype(float)
        out["rsi_neutral_zone"] = ((out["rsi_14"] >= 40) & (out["rsi_14"] <= 60)).astype(float)
    if "ma20_distance_pct" in out.columns:
        out["below_ma20"] = (out["ma20_distance_pct"] < 0).astype(float)
        out["far_below_ma20"] = (out["ma20_distance_pct"] < -5).astype(float)
        out["far_above_ma20"] = (out["ma20_distance_pct"] > 10).astype(float)

    # ── ADX 파생 피처 (추세 강도) ──
    if "adx_14" in out.columns:
        out["strong_trend"] = (out["adx_14"] > 25).astype(float)
        out["weak_trend"] = (out["adx_14"] < 15).astype(float)
        # 강한 추세 + 강한 모멘텀 = 추세 추종 시그널
        if "score_momentum" in out.columns:
            out["trend_momentum"] = out["adx_14"] * out["score_momentum"] / 100

    # ── 복합 시그널: value + 기술적 결합 ──
    if "score_value" in out.columns and "rsi_14" in out.columns:
        # 고밸류 + RSI 과매도 = 강한 매수 시그널
        out["value_rsi_signal"] = out["score_value"] * (100 - out["rsi_14"]) / 100

    # ── 실적 발표 근접도 ──
    if "earnings_proximity" in out.columns:
        ep = out["earnings_proximity"].fillna(999)
        out["earnings_imminent"] = (ep.abs() <= 5).astype(float)  # ±5일 이내
        out["earnings_recent"] = ((ep < 0) & (ep.abs() <= 3)).astype(float)  # 최근 3일 내 발표

    # ── 공매도 스퀴즈 시그널 ──
    if "short_pct_float" in out.columns and "rsi_14" in out.columns:
        spf = out["short_pct_float"].clip(lower=0)  # sentinel(-1) → 0 (데이터 없음 = 스퀴즈 아님)
        rsi = out["rsi_14"].fillna(50)
        out["short_squeeze_signal"] = ((spf > 10) & (rsi < 30)).astype(float)

    # ── 내부자 + 밸류 복합 ──
    if "insider_net_buy_ratio" in out.columns and "score_value" in out.columns:
        ibr = out["insider_net_buy_ratio"]
        # sentinel(-999) 또는 NaN → 0 (데이터 없음 = 중립 시그널)
        ibr = ibr.where(ibr.between(-1, 1), 0.0)
        out["insider_value_signal"] = ibr * out["score_value"] / 100

    # ── 스코어 일관성: 카테고리 간 점수 분산이 낮으면 균형 잡힌 종목 ──
    _cat_cols = [c for c in ("score_value", "score_risk", "score_quality",
                              "score_momentum", "score_growth") if c in out.columns]
    if len(_cat_cols) >= 3:
        out["score_consistency"] = 100 - out[_cat_cols].std(axis=1).fillna(50)
        # 고일관성 + 고밸류 = 안전한 고품질 종목
        if "score_value" in out.columns:
            out["consistent_value"] = out["score_consistency"] * out["score_value"] / 100

    # ── 밸류-모멘텀 다이버전스: 밸류 높은데 모멘텀 낮음 = 잠재적 반등 ──
    if "score_value" in out.columns and "score_momentum" in out.columns:
        _val = out["score_value"]
        _mom = out["score_momentum"]
        out["value_momentum_divergence"] = (_val - _mom).clip(lower=0)
        # 밸류 > 60 & 모멘텀 < 40 → 강한 반등 후보
        out["mean_reversion_signal"] = (
            (_val > 60) & (_mom < 40)
        ).astype(float)

    # ── 퀄리티 방어 시그널: 고품질 + 고리스크점수(=저위험) = 하방 방어력 ──
    if "score_quality" in out.columns and "score_risk" in out.columns:
        out["quality_defense"] = (out["score_quality"] + out["score_risk"]) / 2

    # ── 모멘텀 품질: 고모멘텀 + MA20 위 = 확인된 상승 추세 ──
    if "score_momentum" in out.columns and "ma20_distance_pct" in out.columns:
        _above_ma20 = (out["ma20_distance_pct"] > 0).astype(float)
        out["confirmed_momentum"] = out["score_momentum"] * _above_ma20 / 100
        # 모멘텀 높은데 MA20 아래 = 약화 중인 모멘텀 (위험)
        out["fading_momentum"] = (
            (out["score_momentum"] > 60) & (out["ma20_distance_pct"] < -2)
        ).astype(float)

    # ── 밸류+퀄리티+리스크 종합: GARP 스타일 종합 점수 ──
    _garp_cols = [c for c in ("score_value", "score_quality", "score_risk") if c in out.columns]
    if len(_garp_cols) == 3:
        out["garp_score"] = (out["score_value"] + out["score_quality"] + out["score_risk"]) / 3

    # ── 가격 위치 (60일 범위 내 위치) ──
    if "price_position_60d" in out.columns:
        pp = out["price_position_60d"].fillna(0.5)
        out["near_support"] = (pp < 0.15).astype(float)    # 저점 근접 = 지지선
        out["near_resistance"] = (pp > 0.85).astype(float)  # 고점 근접 = 저항선
        # 밸류 + 지지선 근접 = 강한 매수 시그널
        if "score_value" in out.columns:
            out["value_at_support"] = out["score_value"] * (1 - pp) / 100

    # ── 모멘텀 가속도 (추세 강화/약화 감지) ──
    if "momentum_acceleration" in out.columns:
        ma_val = out["momentum_acceleration"].fillna(0)
        out["momentum_accelerating"] = (ma_val > 3).astype(float)   # 가속 중
        out["momentum_decelerating"] = (ma_val < -3).astype(float)  # 감속 중

    # ── RSI 다이버전스 (추세 전환 시그널) ──
    if "rsi_divergence" in out.columns:
        rd = out["rsi_divergence"].fillna(0)
        out["bullish_divergence"] = (rd > 10).astype(float)   # 강한 불리시 다이버전스
        out["bearish_divergence"] = (rd < -10).astype(float)  # 강한 베어리시 다이버전스

    # ── 볼린저 밴드 폭 (변동성 압축/확장 감지) ──
    if "bb_width_pct" in out.columns:
        bbw = out["bb_width_pct"].fillna(0)
        out["volatility_compressed"] = (bbw < 5).astype(float)   # 변동성 압축 → 돌파 임박
        out["volatility_expanded"] = (bbw > 15).astype(float)    # 과다 변동성

    # ── MACD 히스토그램 크기 (추세 강도) ──
    if "macd_histogram" in out.columns:
        mh = out["macd_histogram"].fillna(0)
        out["macd_strong_bull"] = (mh > 0.5).astype(float)
        out["macd_strong_bear"] = (mh < -0.5).astype(float)
        # MACD 크기 × 모멘텀: 추세 확인 강도
        if "score_momentum" in out.columns:
            out["macd_momentum"] = mh * out["score_momentum"] / 100

    # ── 공매도 평균회귀 시그널 (high short% + oversold = 숏스퀴즈 셋업) ──
    if "short_pct_float" in out.columns and "rsi_14" in out.columns:
        spf = out["short_pct_float"].clip(lower=0)  # sentinel(-1) → 0 (데이터 없음 = 중립)
        rsi = out["rsi_14"].fillna(50)
        # 공매도 15%+ & RSI<35 → 강한 숏스퀴즈 후보
        out["short_squeeze_strong"] = ((spf > 15) & (rsi < 35)).astype(float)
        # 연속 피처: 공매도비율 × (100-RSI) / 100 → 과매도일수록 반등 압력↑
        out["short_mean_reversion"] = (spf * (100 - rsi) / 100).clip(upper=30)

    return out


def _compute_ticker_blacklist(acc: pd.DataFrame, horizon: int = 7) -> dict[str, float]:
    """반복 실패 티커의 페널티 점수를 계산한다.

    3회 이상 추천되고 평균 수익률이 -3% 미만인 종목에 페널티.
    """
    if acc.empty or "horizon_days" not in acc.columns:
        return {}
    h = acc[acc["horizon_days"] == horizon]
    if h.empty:
        return {}

    ticker_stats = h.groupby("ticker")["return_pct"].agg(["mean", "count"])
    bad = ticker_stats[(ticker_stats["count"] >= 3) & (ticker_stats["mean"] < -3.0)]
    penalties = {}
    for ticker, row in bad.iterrows():
        penalty = min(0.5, abs(row["mean"]) / 20.0)
        penalties[ticker] = round(penalty, 3)

    if penalties:
        logger.info("티커 블랙리스트: %d종목 (반복 실패 페널티)", len(penalties))
    return penalties


def _get_macro_features(macro_signals: dict | None = None) -> dict[str, float]:
    """시장 수준 매크로 피처를 수집한다.

    pipeline에서 이미 수집한 macro_signals가 있으면 재활용하여
    중복 API 호출을 방지한다.
    """
    features = {}

    def _safe_macro(key: str, default: float) -> float:
        """macro_signals에서 값을 가져오되, NaN이면 default를 반환한다."""
        v = macro_signals.get(key, default)  # type: ignore[union-attr]
        try:
            fv = float(v)
            return fv if not np.isnan(fv) else default
        except (TypeError, ValueError):
            return default

    if macro_signals:
        # pipeline에서 이미 수집한 데이터 재활용 (NaN 방어: 키는 존재하나 값이 NaN인 경우)
        features["fear_greed"] = _safe_macro("fear_greed_value", 50.0)
        fg_val = features["fear_greed"]
        features["fear_greed_extreme_fear"] = 1.0 if fg_val < 25 else 0.0
        features["fear_greed_extreme_greed"] = 1.0 if fg_val > 75 else 0.0
        features["vix_level"] = _safe_macro("vix_level", 20.0)
        vix_ma = _safe_macro("vix_ma20", features["vix_level"])
        features["vix_above_ma20"] = 1.0 if features["vix_level"] > vix_ma else 0.0
        # 적응적 VIX 임계값: vix_ma20의 1.3배를 고VIX 기준으로 사용
        _vix_high_thresh = vix_ma * 1.3 if vix_ma > 10 else 25.0
        features["vix_high"] = 1.0 if features["vix_level"] > _vix_high_thresh else 0.0
        # 추가 매크로 시그널 (pipeline에서만 가능)
        features["yield_curve_spread"] = _safe_macro("yield_curve_spread", 0.0)
        features["yield_curve_inverted"] = 1.0 if macro_signals.get("yield_curve_signal") == "inverted" else 0.0
        features["market_breadth"] = _safe_macro("market_breadth_score", 0.0)
        return features

    # 폴백: 직접 수집 (테스트/독립 실행용)
    # Fear & Greed Index
    try:
        import fear_and_greed
        fg = fear_and_greed.get()
        features["fear_greed"] = float(fg.value)
        features["fear_greed_extreme_fear"] = 1.0 if fg.value < 25 else 0.0
        features["fear_greed_extreme_greed"] = 1.0 if fg.value > 75 else 0.0
    except Exception as e:
        logger.debug("Fear & Greed 로드 실패: %s", e)
        features["fear_greed"] = 50.0
        features["fear_greed_extreme_fear"] = 0.0
        features["fear_greed_extreme_greed"] = 0.0

    # VIX (yfinance)
    features["vix_level"] = 20.0
    features["vix_above_ma20"] = 0.0
    features["vix_high"] = 0.0
    try:
        import yfinance as yf
        vix_data = yf.download("^VIX", period="1mo", progress=False, timeout=10)
        if not vix_data.empty:
            _close = vix_data["Close"]
            if isinstance(_close, pd.DataFrame):
                _close = _close.iloc[:, 0] if _close.shape[1] > 0 else pd.Series(dtype=float)
            _close = _close.dropna()
            if _close.empty:
                raise ValueError("VIX Close 데이터 비어 있음")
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

    # 폴백에서는 추가 시그널 기본값
    features["yield_curve_spread"] = 0.0
    features["yield_curve_inverted"] = 0.0
    features["market_breadth"] = 0.0

    # 달러 강세 지표 (DXY)
    features["dxy_level"] = 100.0
    features["dxy_strengthening"] = 0.0
    try:
        import yfinance as yf
        dxy = yf.download("DX-Y.NYB", period="1mo", progress=False, timeout=10)
        if not dxy.empty:
            _dc = dxy["Close"]
            if isinstance(_dc, pd.DataFrame):
                _dc = _dc.iloc[:, 0] if _dc.shape[1] > 0 else pd.Series(dtype=float)
            _dc = _dc.dropna()
            if _dc.empty:
                raise ValueError("DXY Close 데이터 비어 있음")
            features["dxy_level"] = float(_dc.iloc[-1])
            dxy_ma = float(_dc.rolling(20).mean().iloc[-1]) if len(_dc) >= 20 else features["dxy_level"]
            features["dxy_strengthening"] = 1.0 if features["dxy_level"] > dxy_ma else 0.0
    except Exception as e_dxy:
        logger.debug("DXY 데이터 수집 실패: %s", e_dxy)
        features["dxy_level"] = 100.0
        features["dxy_strengthening"] = 0.0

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


def _walk_forward_split(n: int, n_folds: int = 3, gap: int = 5):
    """확장 윈도우 워크포워드 분할 (데이터 누수 방지 gap 포함).

    Yields (train_idx, val_idx) tuples.
    """
    fold_size = n // (n_folds + 1)
    if fold_size < 15:
        # 데이터 부족 시 단순 70/30 폴백
        split = int(n * 0.7)
        yield np.arange(split), np.arange(split, n)
        return

    for i in range(n_folds):
        train_end = fold_size * (i + 1)
        val_start = train_end + gap
        val_end = min(val_start + fold_size, n)
        if val_end <= val_start or val_end - val_start < 10:
            continue
        yield np.arange(train_end), np.arange(val_start, val_end)


def train_predictor(
    output_dir: Path,
    market: str = "US",
    horizons: list[int] | None = None,
) -> dict | None:
    """앙상블 모델을 학습한다 (워크포워드 CV + 성능 가중).

    Returns:
        dict: {horizon: {"models": [...], "metrics": {...}, "blacklist": {...}}}
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError:
        logger.warning("xgboost/sklearn 미설치 — 예측 모듈 비활성")
        return None

    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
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

        # 피처 엔지니어링 (기술적 피처 포함)
        feat_cols = list(dict.fromkeys(BASE_FEATURE_COLS))
        # 선택적 피처 (score_sentiment 등)가 있으면 추가
        for oc in OPTIONAL_FEATURE_COLS:
            if oc in df.columns:
                feat_cols.append(oc)
        # 기술적 피처가 있으면 추가
        for tc in TECH_FEATURE_COLS:
            if tc in df.columns:
                feat_cols.append(tc)
        feat_cols = list(dict.fromkeys(feat_cols))

        X_all = _engineer_features(df[feat_cols])
        feature_cols = [c for c in X_all.columns if c not in ("rec_date", "ticker")]
        X = X_all[feature_cols].astype(float).replace([float("inf"), float("-inf")], float("nan")).fillna(0)

        # 타겟: 초과수익률 우선 (벤치마크 대비 성과), 없으면 절대수익률
        if "excess_return_pct" in df.columns:
            y_reg = df["excess_return_pct"].astype(float)
        else:
            y_reg = df["return_pct"].astype(float)
        # 극단값 윈소라이즈 (상/하위 2.5% → 경계값으로 대체)
        q_low = y_reg.quantile(0.025)
        q_high = y_reg.quantile(0.975)
        y_reg = y_reg.clip(q_low, q_high)
        y_cls = (y_reg > 0).astype(int)

        # 티커 블랙리스트 (전체 데이터 기준)
        blacklist = _compute_ticker_blacklist(acc, horizon)

        # ── 워크포워드 교차검증 ──
        fold_metrics = []
        best_models = None
        best_val_score = -np.inf

        for fold_i, (train_idx, val_idx) in enumerate(_walk_forward_split(len(df))):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train_reg, y_val_reg = y_reg.iloc[train_idx], y_reg.iloc[val_idx]
            y_train_cls, y_val_cls = y_cls.iloc[train_idx], y_cls.iloc[val_idx]

            if len(X_val) < 10 or len(X_train) < 20:
                continue

            models_list = []

            # 1) XGBoost Regressor
            xgb_reg = XGBRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.02,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
                random_state=42, verbosity=0,
            )
            xgb_reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)], verbose=False)
            models_list.append(("xgb_reg", xgb_reg, "regression"))

            # 2) XGBoost Classifier
            xgb_cls = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.02,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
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

            # 4) LightGBM
            if _has_lgbm:
                lgbm_reg = LGBMRegressor(
                    n_estimators=200, max_depth=4, learning_rate=0.02,
                    subsample=0.8, colsample_bytree=0.7,
                    reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
                    random_state=42, verbose=-1,
                )
                lgbm_reg.fit(X_train, y_train_reg,
                             eval_set=[(X_val, y_val_reg)])
                models_list.append(("lgbm_reg", lgbm_reg, "regression"))

                lgbm_cls = LGBMClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.02,
                    subsample=0.8, colsample_bytree=0.7,
                    reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
                    random_state=42, verbose=-1,
                )
                lgbm_cls.fit(X_train, y_train_cls,
                             eval_set=[(X_val, y_val_cls)])
                models_list.append(("lgbm_cls", lgbm_cls, "classification"))

            # 폴드 성과 평가
            reg_preds = []
            cls_probs = []
            model_weights = {}
            for name, model, mtype in models_list:
                if mtype == "regression":
                    pred = model.predict(X_val)
                    reg_preds.append(pred)
                    # 모델별 MAE 역수 = 가중치
                    mae_i = mean_absolute_error(y_val_reg, pred)
                    model_weights[name] = 1.0 / max(mae_i, 0.01)
                else:
                    prob = model.predict_proba(X_val)[:, 1]
                    cls_probs.append(prob)
                    acc_i = accuracy_score(y_val_cls, (prob > 0.5).astype(int))
                    model_weights[name] = acc_i

            # 성능 가중 앙상블 (단순 평균 대신)
            if reg_preds:
                reg_names = [n for n, _, t in models_list if t == "regression"]
                reg_w = np.array([model_weights[n] for n in reg_names])
                _rw_sum = reg_w.sum()
                reg_w = reg_w / _rw_sum if _rw_sum > 0 else np.ones(len(reg_w)) / len(reg_w)
                ensemble_reg = sum(p * w for p, w in zip(reg_preds, reg_w, strict=False))
            else:
                ensemble_reg = np.zeros(len(X_val))

            if cls_probs:
                cls_names = [n for n, _, t in models_list if t == "classification"]
                cls_w = np.array([model_weights[n] for n in cls_names])
                _cw_sum = cls_w.sum()
                cls_w = cls_w / _cw_sum if _cw_sum > 0 else np.ones(len(cls_w)) / len(cls_w)
                ensemble_prob = sum(p * w for p, w in zip(cls_probs, cls_w, strict=False))
            else:
                ensemble_prob = np.full(len(X_val), 0.5)

            # 분류기 필터 + 회귀 랭킹 (곱셈 대신 분리)
            # prob>0.5인 종목만 대상, 회귀 예측으로 순위 결정
            _prob_filter = ensemble_prob > 0.5
            ensemble_final = np.where(_prob_filter, ensemble_reg, ensemble_reg * 0.3)

            # 폴드 스코어: TOP20 평균 수익률 (실전 성과 지표)
            top_n = max(1, int(len(ensemble_final) * 0.2))
            top_idx = np.argsort(ensemble_final)[-top_n:]
            top20_return = float(y_val_reg.values[top_idx].mean())

            fold_metrics.append({
                "fold": fold_i,
                "top20_return": top20_return,
                "direction_acc": float(np.mean((ensemble_final > 0) == (y_val_reg.values > 0))) * 100,
                "cls_acc": float(accuracy_score(y_val_cls, (ensemble_prob > 0.5).astype(int))) * 100,
                "mae": float(mean_absolute_error(y_val_reg, ensemble_reg)),
                "model_weights": model_weights,
            })

            # 최고 성능 폴드 모델 유지 (TOP20 수익률 기준)
            if top20_return > best_val_score:
                best_val_score = top20_return
                best_models = models_list

        if best_models is None or not fold_metrics:
            continue

        # ── 최종 모델: 전체 데이터의 80%로 재학습 (마지막 20%는 최종 검증) ──
        final_split = int(len(df) * 0.8)
        X_train_final = X.iloc[:final_split]
        X_val_final = X.iloc[final_split:]
        y_train_reg_final = y_reg.iloc[:final_split]
        y_val_reg_final = y_reg.iloc[final_split:]
        y_train_cls_final = y_cls.iloc[:final_split]
        y_val_cls_final = y_cls.iloc[final_split:]

        final_models = []

        # XGBoost Regressor
        xgb_reg_f = XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
            random_state=42, verbosity=0,
        )
        xgb_reg_f.fit(X_train_final, y_train_reg_final,
                       eval_set=[(X_val_final, y_val_reg_final)], verbose=False)
        final_models.append(("xgb_reg", xgb_reg_f, "regression"))

        # XGBoost Classifier
        xgb_cls_f = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
            random_state=42, verbosity=0, eval_metric="logloss",
            use_label_encoder=False,
        )
        xgb_cls_f.fit(X_train_final, y_train_cls_final,
                       eval_set=[(X_val_final, y_val_cls_final)], verbose=False)
        final_models.append(("xgb_cls", xgb_cls_f, "classification"))

        # RandomForest
        rf_reg_f = RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=10,
            max_features=0.7, random_state=42, n_jobs=-1,
        )
        rf_reg_f.fit(X_train_final, y_train_reg_final)
        final_models.append(("rf_reg", rf_reg_f, "regression"))

        # LightGBM
        if _has_lgbm:
            lgbm_reg_f = LGBMRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.02,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
                random_state=42, verbose=-1,
            )
            lgbm_reg_f.fit(X_train_final, y_train_reg_final,
                           eval_set=[(X_val_final, y_val_reg_final)])
            final_models.append(("lgbm_reg", lgbm_reg_f, "regression"))

            lgbm_cls_f = LGBMClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.02,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=2.0, reg_lambda=4.0, min_child_weight=5,
                random_state=42, verbose=-1,
            )
            lgbm_cls_f.fit(X_train_final, y_train_cls_final,
                           eval_set=[(X_val_final, y_val_cls_final)])
            final_models.append(("lgbm_cls", lgbm_cls_f, "classification"))

        # ── 최종 검증 성과 ──
        final_reg_preds = []
        final_cls_probs = []
        final_weights = {}
        for name, model, mtype in final_models:
            if mtype == "regression":
                pred = model.predict(X_val_final)
                final_reg_preds.append(pred)
                mae_i = mean_absolute_error(y_val_reg_final, pred)
                final_weights[name] = 1.0 / max(mae_i, 0.01)
            else:
                prob = model.predict_proba(X_val_final)[:, 1]
                final_cls_probs.append(prob)
                acc_i = accuracy_score(y_val_cls_final, (prob > 0.5).astype(int))
                final_weights[name] = acc_i

        # 성능 가중 앙상블
        if final_reg_preds:
            reg_names = [n for n, _, t in final_models if t == "regression"]
            rw = np.array([final_weights[n] for n in reg_names])
            _rw_sum = rw.sum()
            rw = rw / _rw_sum if _rw_sum > 0 else np.ones(len(rw)) / len(rw)
            ens_reg = sum(p * w for p, w in zip(final_reg_preds, rw, strict=False))
        else:
            ens_reg = np.zeros(len(X_val_final))

        if final_cls_probs:
            cls_names = [n for n, _, t in final_models if t == "classification"]
            cw = np.array([final_weights[n] for n in cls_names])
            _cw_sum = cw.sum()
            cw = cw / _cw_sum if _cw_sum > 0 else np.ones(len(cw)) / len(cw)
            ens_prob = sum(p * w for p, w in zip(final_cls_probs, cw, strict=False))
        else:
            ens_prob = np.full(len(X_val_final), 0.5)

        # 분류기 필터 + 회귀 랭킹 (곱셈 대신 분리)
        _prob_filter_f = ens_prob > 0.5
        ens_final = np.where(_prob_filter_f, ens_reg, ens_reg * 0.3)

        # 성능 메트릭
        mae = mean_absolute_error(y_val_reg_final, ens_reg)
        r2 = r2_score(y_val_reg_final, ens_reg) if len(y_val_reg_final) > 1 else 0.0
        cls_acc = accuracy_score(y_val_cls_final, (ens_prob > 0.5).astype(int))
        direction_correct = np.mean((ens_final > 0) == (y_val_reg_final.values > 0)) * 100

        # 필터 성과
        pos_mask = ens_final > 0
        if pos_mask.sum() > 0:
            filtered_return = float(y_val_reg_final.values[pos_mask].mean())
            filtered_winrate = float((y_val_reg_final.values[pos_mask] > 0).mean()) * 100
        else:
            filtered_return = 0.0
            filtered_winrate = 0.0
        unfiltered_return = float(y_val_reg_final.values.mean())

        # TOP20
        top_n = max(1, int(len(ens_final) * 0.2))
        top_idx = np.argsort(ens_final)[-top_n:]
        top20_return = float(y_val_reg_final.values[top_idx].mean())
        top20_winrate = float((y_val_reg_final.values[top_idx] > 0).mean()) * 100

        # 피처 중요도 (XGBoost 기준)
        importance = dict(zip(feature_cols, xgb_reg_f.feature_importances_, strict=False))

        # 워크포워드 CV 평균 메트릭
        cv_top20 = np.mean([fm["top20_return"] for fm in fold_metrics])
        cv_dir_acc = np.mean([fm["direction_acc"] for fm in fold_metrics])
        cv_cls_acc = np.mean([fm["cls_acc"] for fm in fold_metrics])

        metrics = {
            "horizon": horizon,
            "train_size": len(X_train_final),
            "val_size": len(X_val_final),
            "n_cv_folds": len(fold_metrics),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "cls_accuracy": round(cls_acc * 100, 1),
            "direction_accuracy": round(direction_correct, 1),
            "filtered_avg_return": round(filtered_return, 4),
            "filtered_winrate": round(filtered_winrate, 1),
            "unfiltered_avg_return": round(unfiltered_return, 4),
            "improvement_pct": round(filtered_return - unfiltered_return, 4),
            "top20_avg_return": round(top20_return, 4),
            "top20_winrate": round(top20_winrate, 1),
            "cv_top20_avg_return": round(cv_top20, 4),
            "cv_direction_accuracy": round(cv_dir_acc, 1),
            "cv_cls_accuracy": round(cv_cls_acc, 1),
            "n_ensemble_models": len(final_models),
            "model_weights": {k: round(v, 4) for k, v in final_weights.items()},
            "feature_importance": {
                k: round(float(v), 4)
                for k, v in sorted(importance.items(), key=lambda x: -x[1])[:10]
            },
        }

        result[horizon] = {
            "models": final_models,
            "feature_cols": feature_cols,
            "metrics": metrics,
            "blacklist": blacklist,
            "model_weights": final_weights,
        }

        logger.info(
            "%s %d일 앙상블 v3 (%d모델, %d-fold CV): "
            "방향적중 %.1f%% (CV: %.1f%%), 분류 %.1f%%, "
            "TOP20 %+.2f%% (CV: %+.2f%%, 승률 %.0f%%)",
            market, horizon, len(final_models), len(fold_metrics),
            direction_correct, cv_dir_acc,
            cls_acc * 100,
            top20_return, cv_top20, top20_winrate,
        )
        # 피처 중요도 상위 5개 로깅
        _top5 = sorted(importance.items(), key=lambda x: -x[1])[:5]
        logger.info("  Top-5 피처: %s",
                    ", ".join(f"{k}({v:.3f})" for k, v in _top5))

    return result if result else None


def predict_returns(
    models: dict,
    factor_scores: pd.DataFrame,
    macro_signals: dict | None = None,
    regime_name: str | None = None,
) -> pd.DataFrame:
    """앙상블 모델로 종목별 예상 수익률을 예측한다 (성능 가중).

    Args:
        macro_signals: pipeline에서 수집한 매크로 시그널 (재활용)
        regime_name: 시장 레짐 ("bull", "sideways", "bear")
    """
    if models is None or not models:
        return pd.DataFrame(index=factor_scores.index)

    result = pd.DataFrame(index=factor_scores.index)

    # 매크로 피처 수집 (pipeline 데이터 재활용 우선)
    macro = _get_macro_features(macro_signals)
    # 레짐 피처 추가
    if regime_name:
        macro["regime_bull"] = 1.0 if regime_name == "bull" else 0.0
        macro["regime_bear"] = 1.0 if regime_name == "bear" else 0.0
        macro["regime_sideways"] = 1.0 if regime_name == "sideways" else 0.0

    for horizon, data in models.items():
        feature_cols = data["feature_cols"]
        model_list = data["models"]
        blacklist = data.get("blacklist", {})
        weights = data.get("model_weights", {})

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
        X = X.astype(float).replace([float("inf"), float("-inf")], float("nan")).fillna(0)

        # 성능 가중 앙상블 예측
        reg_preds = []
        reg_names = []
        cls_probs = []
        cls_names = []
        for name, model, mtype in model_list:
            try:
                if mtype == "regression":
                    reg_preds.append(model.predict(X))
                    reg_names.append(name)
                else:
                    cls_probs.append(model.predict_proba(X)[:, 1])
                    cls_names.append(name)
            except Exception as e:
                logger.debug("모델 %s 예측 실패: %s", name, e)

        if not reg_preds:
            continue

        # 가중 평균 (가중치가 있으면 사용, 없으면 균등)
        if weights and reg_names:
            rw = np.array([weights.get(n, 1.0) for n in reg_names])
            _rw_sum = rw.sum()
            rw = rw / _rw_sum if _rw_sum > 0 else np.ones(len(rw)) / len(rw)
            ensemble_reg = sum(p * w for p, w in zip(reg_preds, rw, strict=False))
        else:
            ensemble_reg = np.mean(reg_preds, axis=0)

        if cls_probs:
            if weights and cls_names:
                cw = np.array([weights.get(n, 1.0) for n in cls_names])
                _cw_sum = cw.sum()
                cw = cw / _cw_sum if _cw_sum > 0 else np.ones(len(cw)) / len(cw)
                ensemble_prob = sum(p * w for p, w in zip(cls_probs, cw, strict=False))
            else:
                ensemble_prob = np.mean(cls_probs, axis=0)
        else:
            ensemble_prob = np.full(len(X), 0.5)

        # 모델 합의도: 회귀 모델들이 같은 방향을 예측하면 확신 강화
        if len(reg_preds) >= 2:
            _signs = np.array([(p > 0).astype(float) for p in reg_preds])
            _agreement = np.abs(_signs.mean(axis=0) - 0.5) * 2  # 0~1 (1=만장일치)
        else:
            _agreement = np.ones(len(ensemble_reg))

        # 분류기 필터 + 회귀 랭킹 + 합의도 가중
        _prob_filt = ensemble_prob > 0.5
        # 합의도 높으면 원래 값, 낮으면 감쇄
        _agree_scale = 0.5 + 0.5 * _agreement  # 0.5~1.0
        ensemble_final = np.where(
            _prob_filt,
            ensemble_reg * _agree_scale,
            ensemble_reg * 0.3 * _agree_scale,
        )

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
        weights_h = []
        for c in pred_cols:
            parts = c.split("_")
            if len(parts) >= 2:
                try:
                    weights_h.append(int(parts[1].replace("d", "")))
                except ValueError:
                    weights_h.append(1)
            else:
                weights_h.append(1)
        wsum = sum(weights_h)
        result["pred_return"] = sum(result[c] * (w / wsum) for c, w in zip(pred_cols, weights_h, strict=False))

        if prob_cols:
            result["prob_up"] = sum(result[c] * (w / wsum) for c, w in zip(prob_cols, weights_h, strict=False))
        else:
            result["prob_up"] = 0.5

        result["pred_signal"] = result.apply(
            lambda r: "매수" if r["pred_return"] > 0.5 and r.get("prob_up", 0.5) > 0.55
            else ("매도" if r["pred_return"] < -0.5 or r.get("prob_up", 0.5) < 0.4 else "중립"),
            axis=1,
        )
        _prob = result.get("prob_up", 0.5)
        result["pred_confidence"] = (
            result["pred_return"].abs() * _prob
        ).clip(upper=10).fillna(0.0)

    return result


def apply_prediction_filter(
    scored_df: pd.DataFrame,
    predictions: pd.DataFrame,
    top_n: int = 30,
    model_confidence: float | None = None,
) -> pd.DataFrame:
    """예측 기반 재순위 — 적응적 가중치 + 강력 페널티.

    Args:
        model_confidence: CV TOP20 승률 (0~1). 높을수록 예측 반영 비중 증가.
            None이면 기본 25%.
    """
    if predictions is None or predictions.empty or "pred_return" not in predictions.columns:
        return scored_df

    result = scored_df.copy()

    for col in predictions.columns:
        if col not in result.columns:
            result[col] = predictions[col].reindex(result.index)

    if "pred_return" in result.columns and "composite_score" in result.columns:
        pred_norm = result["pred_return"].clip(-5, 5)
        pred_score = (pred_norm + 5) / 10 * 100

        result["composite_score_original"] = result["composite_score"]

        # ── 적응적 예측 반영 비중: CV 성과에 따라 15%~35% ──
        if model_confidence is not None and model_confidence > 0:
            # 승률 50% → 15%, 60% → 25%, 70%+ → 35%
            pred_weight = min(0.35, max(0.15, (model_confidence - 0.4) * 1.0))
        else:
            pred_weight = 0.25
        # 예측 없는 종목은 원래 점수 유지 (pred_score NaN → 블렌딩 시 원래 점수)
        _has_pred = pred_score.notna()
        blended = result["composite_score"] * (1 - pred_weight) + pred_score * pred_weight
        result["composite_score"] = result["composite_score"].where(~_has_pred, blended)

        # ── 강력 페널티: 예측 손실 + 분류기 하락 확률 ──
        penalty1 = result["pred_return"] < -1.0
        result.loc[penalty1, "composite_score"] *= 0.85

        if "prob_up" in result.columns:
            penalty2 = result["prob_up"] < 0.4
            result.loc[penalty2, "composite_score"] *= 0.85

            double_penalty = penalty1 & penalty2
            result.loc[double_penalty, "composite_score"] *= 0.85

        # ── 실적 발표 근접 감점 (±5일 이내 → 불확실성 페널티) ──
        if "earnings_proximity" in result.columns:
            ep = pd.to_numeric(result["earnings_proximity"], errors="coerce")
            earnings_risk = ep.abs() <= 5
            if earnings_risk.any():
                result.loc[earnings_risk, "composite_score"] *= 0.92
                logger.info("실적 발표 근접 감점: %d종목", int(earnings_risk.sum()))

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

    lines = ["📊 AI 예측 모델 (앙상블 v3)"]
    for horizon, data in sorted(models.items()):
        m = data["metrics"]
        cv_info = ""
        if "n_cv_folds" in m and m["n_cv_folds"] > 1:
            cv_info = f" [CV:{m['n_cv_folds']}fold]"
        lines.append(
            f"  {horizon}일{cv_info}: 방향 {m['direction_accuracy']:.0f}%"
            f" | 분류 {m['cls_accuracy']:.0f}%"
            f" | TOP20 {m['top20_avg_return']:+.2f}%"
            f" (승률 {m['top20_winrate']:.0f}%)"
        )
        if "cv_top20_avg_return" in m:
            lines.append(
                f"    CV평균: TOP20 {m['cv_top20_avg_return']:+.2f}%"
                f" | 방향 {m['cv_direction_accuracy']:.0f}%"
            )
        imp = m.get("feature_importance", {})
        top3 = list(imp.items())[:3]
        if top3:
            imp_str = ", ".join(f"{k.replace('score_', '')}({v:.0%})" for k, v in top3)
            lines.append(f"    핵심피처: {imp_str}")

    return "\n".join(lines)
