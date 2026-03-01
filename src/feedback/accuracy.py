"""적중률 평가 — 과거 추천 vs 실제 주가를 비교하여 정확도를 측정한다."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from src.utils import atomic_csv_write

logger = logging.getLogger(__name__)

HORIZONS = [1, 3, 5, 7, 14, 30, 60, 90, 180]

# 거래 비용 로드 (수익률에서 차감)
_SETTINGS_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "settings.yaml"


def _load_transaction_costs(market: str = "US") -> float:
    """왕복 총 거래비용(%)을 반환한다."""
    try:
        with open(_SETTINGS_PATH, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        tc = cfg.get("transaction_costs", {}).get(market.lower(), {})
        # 매수 + 매도 왕복 비용
        commission = tc.get("commission_pct", 0)
        tax = tc.get("tax_pct", 0) + tc.get("sec_fee_pct", 0)
        slippage = tc.get("slippage_pct", 0)
        fx = tc.get("fx_conversion_pct", 0)
        # 매수: commission + slippage + fx, 매도: commission + tax + slippage
        round_trip = commission * 2 + tax + slippage * 2 + fx
        return round_trip
    except Exception as e:
        logger.warning("거래 비용 로드 실패 — 기본값(0%%) 사용: %s", e)
        return 0.0

ACCURACY_COLS = [
    "rec_date", "eval_date", "ticker", "source", "horizon_days",
    "price_at_rec", "price_at_eval",
    "return_pct", "benchmark_return_pct", "excess_return_pct",
    "was_positive", "beat_benchmark",
    "composite_score", "timing_score", "recommended_qty",
    "score_risk", "score_quality", "score_value",
    "score_momentum", "score_growth",
]


def evaluate_accuracy(
    prices: pd.DataFrame,
    spy_prices: pd.Series,
    output_dir: Path,
    market: str = "US",
) -> None:
    """이미 다운로드된 가격 데이터로 과거 추천의 적중률을 평가한다."""
    feedback_dir = output_dir / "feedback"
    history_path = feedback_dir / f"recommendation_history_{market}.csv"
    accuracy_path = feedback_dir / f"accuracy_report_{market}.csv"

    # 거래 비용 (루프 밖에서 1회만 로드)
    _tc = _load_transaction_costs(market)

    if not history_path.exists():
        logger.info("추천 이력 없음 — 적중률 평가 건너뜀")
        return

    try:
        history = pd.read_csv(history_path, on_bad_lines="skip", encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        logger.error("추천 이력 CSV 손상 — 적중률 평가 건너뜀: %s", e)
        return
    if history.empty:
        return

    # 기존 평가 결과 로드 (중복 방지)
    evaluated = set()
    if accuracy_path.exists():
        try:
            existing = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            logger.warning("적중률 CSV 손상 — 초기화 후 재평가: %s", e)
            existing = pd.DataFrame()
        if not existing.empty and all(c in existing.columns for c in ("rec_date", "ticker", "horizon_days")):
            evaluated = set(
                zip(existing["rec_date"].astype(str), existing["ticker"], existing["horizon_days"])
            )

    new_rows: list[dict] = []

    # SPY 타입 변환 (루프 밖에서 1회만)
    if isinstance(spy_prices, pd.DataFrame):
        spy_series = spy_prices.iloc[:, 0] if len(spy_prices.columns) > 0 else pd.Series(dtype=float)
    else:
        spy_series = spy_prices
    spy_valid = spy_series.dropna()
    # tz 정규화도 루프 밖에서 1회만
    if spy_valid.index.tz is not None:
        spy_valid = spy_valid.copy()
        spy_valid.index = spy_valid.index.tz_localize(None)

    for _, rec in history.iterrows():
        rec_date_str = str(rec["date"])
        ticker = rec["ticker"]

        # 가격 데이터에서 추천일 가격 확인
        if ticker not in prices.columns:
            continue

        ticker_prices = prices[ticker].dropna()
        if ticker_prices.empty:
            continue

        # 추천일 가격 — YYYYMMDD → datetime 변환
        try:
            if len(rec_date_str) == 8:
                rec_dt = pd.Timestamp(f"{rec_date_str[:4]}-{rec_date_str[4:6]}-{rec_date_str[6:8]}")
            else:
                rec_dt = pd.Timestamp(rec_date_str)
        except Exception as e:
            logger.debug("날짜 파싱 실패 (ticker=%s, date=%s): %s", ticker, rec_date_str, e)
            continue

        # 시간대 정규화 — 모든 인덱스를 tz-naive로 통일 (혼합 tz 비교 방어)
        if ticker_prices.index.tz is not None:
            ticker_prices = ticker_prices.copy()
            ticker_prices.index = ticker_prices.index.tz_localize(None)
        if rec_dt.tz is not None:
            rec_dt = rec_dt.tz_localize(None)

        # 추천일에 가장 가까운 거래일 찾기
        valid_dates = ticker_prices.index[ticker_prices.index <= rec_dt]
        if valid_dates.empty:
            continue
        rec_trade_date = valid_dates[-1]
        price_at_rec = float(ticker_prices.loc[rec_trade_date])

        if price_at_rec <= 0:
            continue

        # SPY 추천일 가격
        spy_rec_dates = spy_valid.index[spy_valid.index <= rec_dt]
        if spy_rec_dates.empty:
            continue
        spy_at_rec = float(spy_valid.loc[spy_rec_dates[-1]])
        if spy_at_rec <= 0:
            continue

        for horizon in HORIZONS:
            key = (rec_date_str, ticker, horizon)
            if key in evaluated:
                continue

            # 평가일 계산
            eval_dt = rec_dt + pd.Timedelta(days=horizon)

            # 평가일에 가장 가까운 거래일 찾기
            eval_valid = ticker_prices.index[ticker_prices.index >= eval_dt]
            if eval_valid.empty:
                continue  # 아직 해당 horizon에 도달하지 않음
            eval_trade_date = eval_valid[0]
            # 평가일이 목표일에서 너무 멀면 무시 (상장폐지/유동성 부족)
            if (eval_trade_date - eval_dt).days > max(horizon, 7):
                continue

            price_at_eval = float(ticker_prices.loc[eval_trade_date])

            # SPY 평가일 가격 — 종목과 동일한 거래일 기준 (기간 불일치 방지)
            # 종목의 실제 평가 거래일(eval_trade_date)에 가장 가까운 벤치마크 거래일 사용
            spy_eval_dates = spy_valid.index[spy_valid.index <= eval_trade_date]
            if spy_eval_dates.empty:
                # fallback: eval_trade_date 이후 가장 가까운 거래일
                spy_eval_dates = spy_valid.index[spy_valid.index >= eval_trade_date]
                if spy_eval_dates.empty:
                    continue
                spy_at_eval = float(spy_valid.loc[spy_eval_dates[0]])
            else:
                spy_at_eval = float(spy_valid.loc[spy_eval_dates[-1]])

            return_pct = (price_at_eval - price_at_rec) / price_at_rec * 100
            # 거래 비용 차감 (매수+매도 왕복)
            return_pct_net = return_pct - _tc
            benchmark_return_pct = (spy_at_eval - spy_at_rec) / spy_at_rec * 100
            excess_return_pct = return_pct_net - benchmark_return_pct

            new_rows.append({
                "rec_date": rec_date_str,
                "eval_date": eval_trade_date.strftime("%Y-%m-%d"),
                "ticker": ticker,
                "source": rec.get("source", "top30"),
                "horizon_days": horizon,
                "price_at_rec": round(price_at_rec, 4),
                "price_at_eval": round(price_at_eval, 4),
                "return_pct": round(return_pct_net, 4),
                "benchmark_return_pct": round(benchmark_return_pct, 4),
                "excess_return_pct": round(excess_return_pct, 4),
                "was_positive": return_pct_net > 0,
                "beat_benchmark": excess_return_pct > 0,
                "composite_score": rec.get("composite_score", 0),
                "timing_score": rec.get("timing_score", 0),
                "recommended_qty": rec.get("recommended_qty", "-"),
                "score_risk": rec.get("score_risk", 0),
                "score_quality": rec.get("score_quality", 0),
                "score_value": rec.get("score_value", 0),
                "score_momentum": rec.get("score_momentum", 0),
                "score_growth": rec.get("score_growth", 0),
            })

    if not new_rows:
        logger.info("새로 평가할 추천 없음")
        return

    new_df = pd.DataFrame(new_rows, columns=ACCURACY_COLS)

    try:
        if accuracy_path.exists():
            new_df.to_csv(accuracy_path, mode="a", header=False, index=False, encoding="utf-8-sig")
        else:
            new_df.to_csv(accuracy_path, index=False, encoding="utf-8-sig")
        logger.info("적중률 평가 완료: %d건 추가", len(new_rows))

        # 적중률 CSV 무한 성장 방지: 360일 이전 데이터 삭제
        _trim_old_accuracy(accuracy_path, keep_days=360)
    except OSError as e:
        logger.error("적중률 평가 저장 실패: %s", e)


def _trim_old_accuracy(accuracy_path: Path, keep_days: int = 360) -> None:
    """오래된 적중률 데이터를 삭제하여 CSV 무한 성장을 방지한다."""
    try:
        df = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
        if df.empty or "rec_date" not in df.columns:
            return
        # 현재 행 수가 임계값 미만이면 건너뜀 (빈번한 재작성 방지)
        if len(df) < 10000:
            return
        cutoff = (pd.Timestamp.now() - pd.Timedelta(days=keep_days)).strftime("%Y%m%d")
        before = len(df)
        df = df[df["rec_date"].astype(str) >= cutoff]
        if len(df) < before:
            atomic_csv_write(accuracy_path, df)
            logger.info("적중률 데이터 정리: %d → %d건 (%d일 이전 삭제)", before, len(df), keep_days)
    except Exception as e:
        logger.debug("적중률 데이터 정리 오류 (무시): %s", e)
