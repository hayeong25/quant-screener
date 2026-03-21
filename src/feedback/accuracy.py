"""적중률 평가 — 과거 추천 vs 실제 주가를 비교하여 정확도를 측정한다."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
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
        # 매수: commission + slippage + fx, 매도: commission + tax + slippage + fx
        round_trip = commission * 2 + tax + slippage * 2 + fx * 2
        return round_trip
    except Exception as e:
        logger.warning("거래 비용 로드 실패 — 기본값(0%%) 사용: %s", e)
        return 0.0

ACCURACY_COLS = [
    "rec_date", "eval_date", "ticker", "source", "sector", "regime",
    "horizon_days",
    "price_at_rec", "price_at_eval",
    "return_pct", "benchmark_return_pct", "excess_return_pct",
    "was_positive", "beat_benchmark",
    "composite_score", "timing_score", "recommended_qty",
    "score_risk", "score_quality", "score_value",
    "score_momentum", "score_growth", "score_sentiment",
    "rsi_14", "ma20_distance_pct", "adx_14",
    "pred_return", "prob_up",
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
                zip(existing["rec_date"].astype(str), existing["ticker"], existing["horizon_days"], strict=False)
            )

    new_rows: list[dict] = []

    # SPY 타입 변환 (루프 밖에서 1회만)
    if isinstance(spy_prices, pd.DataFrame):
        spy_series = spy_prices.iloc[:, 0] if len(spy_prices.columns) > 0 else pd.Series(dtype=float)
    else:
        spy_series = spy_prices
    spy_valid = spy_series.dropna()
    # tz 정규화도 루프 밖에서 1회만
    if hasattr(spy_valid.index, "tz") and spy_valid.index.tz is not None:
        spy_valid = spy_valid.copy()
        spy_valid.index = spy_valid.index.tz_localize(None)

    # 티커별 가격 캐시 (dropna + tz 정규화를 루프 밖에서 1회만)
    _ticker_cache: dict[str, pd.Series] = {}

    def _get_ticker_prices(ticker: str) -> pd.Series | None:
        if ticker in _ticker_cache:
            return _ticker_cache[ticker]
        if ticker not in prices.columns:
            _ticker_cache[ticker] = None  # type: ignore[assignment]
            return None
        tp = prices[ticker].dropna()
        if tp.empty:
            _ticker_cache[ticker] = None  # type: ignore[assignment]
            return None
        if hasattr(tp.index, "tz") and tp.index.tz is not None:
            tp = tp.copy()
            tp.index = tp.index.tz_localize(None)
        _ticker_cache[ticker] = tp
        return tp

    for _, rec in history.iterrows():
        rec_date_str = str(rec["date"])
        ticker = rec["ticker"]

        ticker_prices = _get_ticker_prices(ticker)
        if ticker_prices is None:
            continue

        # 추천일 가격 — YYYYMMDD → datetime 변환
        try:
            if len(rec_date_str) == 8:
                rec_dt = pd.Timestamp(f"{rec_date_str[:4]}-{rec_date_str[4:6]}-{rec_date_str[6:8]}")
            else:
                rec_dt = pd.Timestamp(rec_date_str)
        except Exception as e:
            logger.warning("날짜 파싱 실패 (ticker=%s, date=%s): %s", ticker, rec_date_str, e)
            continue

        if pd.isna(rec_dt):
            logger.warning("날짜 NaT (ticker=%s, date=%s) — 건너뜀", ticker, rec_date_str)
            continue
        if rec_dt.tz is not None:
            rec_dt = rec_dt.tz_localize(None)

        # 추천일에 가장 가까운 거래일 찾기 (searchsorted 사용)
        idx_pos = ticker_prices.index.searchsorted(rec_dt, side="right")
        if idx_pos == 0:
            continue
        price_at_rec = float(ticker_prices.iloc[idx_pos - 1])

        if price_at_rec <= 0:
            continue

        # SPY 추천일 가격 (searchsorted)
        spy_idx = spy_valid.index.searchsorted(rec_dt, side="right")
        if spy_idx == 0:
            continue
        spy_at_rec = float(spy_valid.iloc[spy_idx - 1])
        if spy_at_rec <= 0:
            continue

        for horizon in HORIZONS:
            key = (rec_date_str, ticker, horizon)
            if key in evaluated:
                continue

            # 평가일 계산
            eval_dt = rec_dt + pd.Timedelta(days=horizon)

            # 평가일에 가장 가까운 거래일 찾기 (searchsorted)
            eval_idx = ticker_prices.index.searchsorted(eval_dt, side="left")
            if eval_idx >= len(ticker_prices):
                continue  # 아직 해당 horizon에 도달하지 않음
            eval_trade_date = ticker_prices.index[eval_idx]
            # 평가일이 목표일에서 너무 멀면 무시 (상장폐지/유동성 부족)
            if (eval_trade_date - eval_dt).days > max(horizon, 7):
                continue

            price_at_eval = float(ticker_prices.loc[eval_trade_date])

            # SPY 평가일 가격 — searchsorted (종목 평가 거래일 기준)
            spy_eval_idx = spy_valid.index.searchsorted(eval_trade_date, side="right")
            if spy_eval_idx == 0:
                # fallback: eval_trade_date 이후 가장 가까운 거래일
                spy_eval_fwd = spy_valid.index.searchsorted(eval_trade_date, side="left")
                if spy_eval_fwd >= len(spy_valid):
                    continue
                spy_at_eval = float(spy_valid.iloc[spy_eval_fwd])
            else:
                spy_at_eval = float(spy_valid.iloc[spy_eval_idx - 1])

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
                "sector": rec.get("sector", ""),
                "regime": rec.get("regime", ""),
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
                "score_sentiment": rec.get("score_sentiment", 0),
                "rsi_14": rec.get("rsi_14", np.nan),
                "ma20_distance_pct": rec.get("ma20_distance_pct", np.nan),
                "adx_14": rec.get("adx_14", np.nan),
                "pred_return": rec.get("pred_return", np.nan),
                "prob_up": rec.get("prob_up", np.nan),
            })

    if not new_rows:
        logger.info("새로 평가할 추천 없음")
        return

    new_df = pd.DataFrame(new_rows, columns=ACCURACY_COLS)

    # 파일 수준 락으로 동시 쓰기 방어 (TOCTOU 방지)
    _acc_lock = accuracy_path.with_suffix(".lock")
    try:
        _lock_fd = os.open(str(_acc_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(_lock_fd)
    except FileExistsError:
        # stale lock 감지: 10분 이상 된 락 파일은 자동 삭제
        try:
            import time as _time_mod
            _lock_age = _time_mod.time() - _acc_lock.stat().st_mtime
            if _lock_age > 600:
                logger.warning("적중률 stale 락 감지 (%.0f초) — 삭제 후 재시도", _lock_age)
                _acc_lock.unlink(missing_ok=True)
                _lock_fd = os.open(str(_acc_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(_lock_fd)
            else:
                logger.warning("적중률 파일 락 경합 — 이번 평가 건너뜀")
                return
        except (OSError, FileExistsError):
            logger.warning("적중률 파일 락 경합 — 이번 평가 건너뜀")
            return
    except OSError as _lock_err:
        logger.warning("적중률 락 생성 실패 (락 없이 진행): %s", _lock_err)

    try:
        if accuracy_path.exists():
            existing_df = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
            combined = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            combined = new_df
        atomic_csv_write(accuracy_path, combined)
        logger.info("적중률 평가 완료: %d건 추가 (총 %d건)", len(new_rows), len(combined))

        # ML 예측 정확도 평가 (pred_return vs actual return_pct)
        _evaluate_prediction_accuracy(accuracy_path)

        # 팩터-수익률 상관관계 분석 (어떤 팩터가 실제 수익을 예측하는지 모니터링)
        _evaluate_factor_correlations(accuracy_path)

        # 섹터별/레짐별 적중률 분석
        _evaluate_sector_regime_accuracy(accuracy_path)

        # 종합 포트폴리오 성과 (샤프비율 등)
        _evaluate_portfolio_performance(accuracy_path)

        # 적중률 CSV 무한 성장 방지: 360일 이전 데이터 삭제
        _trim_old_accuracy(accuracy_path, keep_days=360)
    except OSError as e:
        logger.error("적중률 평가 저장 실패: %s", e)
    finally:
        # 파일 락 해제
        try:
            _acc_lock.unlink(missing_ok=True)
        except OSError:
            pass


def _evaluate_prediction_accuracy(accuracy_path: Path) -> None:
    """저장된 ML 예측의 실제 정확도를 평가하여 로그에 기록한다."""
    try:
        df = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
        if df.empty or "pred_return" not in df.columns or "return_pct" not in df.columns:
            return

        # pred_return이 있는 행만 (ML 예측이 저장된 후의 데이터)
        has_pred = df["pred_return"].notna() & (df["pred_return"].abs() > 0.001)
        pred_df = df[has_pred]
        if len(pred_df) < 10:
            return

        for horizon in pred_df["horizon_days"].unique():
            h_df = pred_df[pred_df["horizon_days"] == horizon]
            if len(h_df) < 5:
                continue

            actual = h_df["return_pct"].astype(float)
            predicted = h_df["pred_return"].astype(float)

            # 방향 적중률
            direction_correct = ((predicted > 0) == (actual > 0)).mean() * 100

            # 예측 양수 종목의 실제 수익률
            pred_pos = predicted > 0
            if pred_pos.sum() > 0:
                actual_pos_return = actual[pred_pos].mean()
            else:
                actual_pos_return = 0.0

            logger.info(
                "ML 예측 검증 (%d일, %d건): 방향적중 %.1f%%, "
                "예측↑종목 실제수익 %+.2f%%",
                int(horizon), len(h_df), direction_correct, actual_pos_return,
            )
    except Exception as e:
        logger.debug("ML 예측 정확도 평가 오류: %s", e)


def _evaluate_factor_correlations(accuracy_path: Path) -> None:
    """팩터 점수와 실제 초과수익률의 상관관계를 분석한다.

    어떤 팩터가 실제로 수익을 예측하는지 모니터링하여
    가중치 최적화의 근거 데이터를 제공한다.
    """
    try:
        df = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
        if df.empty or "excess_return_pct" not in df.columns:
            return

        _score_cols = [c for c in df.columns if c.startswith("score_")]
        if len(_score_cols) < 3:
            return

        # 7일, 14일 horizon에서 분석 (단기 적중률 위주)
        for horizon in (7, 14):
            h_df = df[df["horizon_days"] == horizon].copy()
            if len(h_df) < 30:
                continue

            corrs = {}
            for sc in _score_cols:
                _vals = pd.to_numeric(h_df[sc], errors="coerce")
                _ret = pd.to_numeric(h_df["excess_return_pct"], errors="coerce")
                _valid = _vals.notna() & _ret.notna()
                if _valid.sum() < 20:
                    continue
                corr = _vals[_valid].corr(_ret[_valid])
                if pd.notna(corr):
                    corrs[sc.replace("score_", "")] = round(corr, 3)

            if corrs:
                # 양의 상관 = 유용한 팩터, 음의 상관 = 해로운 팩터
                sorted_corrs = sorted(corrs.items(), key=lambda x: -x[1])
                _pos = [f"{k}({v:+.3f})" for k, v in sorted_corrs if v > 0]
                _neg = [f"{k}({v:+.3f})" for k, v in sorted_corrs if v < 0]
                logger.info(
                    "팩터-수익률 상관 (%d일, %d건): 양(+)=%s, 음(-)=%s",
                    horizon, len(h_df),
                    ", ".join(_pos) if _pos else "없음",
                    ", ".join(_neg) if _neg else "없음",
                )
    except Exception as e:
        logger.debug("팩터-수익률 상관 분석 오류: %s", e)


def _evaluate_sector_regime_accuracy(accuracy_path: Path) -> None:
    """섹터별, 레짐별 적중률을 분석하여 로그에 기록한다."""
    try:
        df = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
        if df.empty or "excess_return_pct" not in df.columns:
            return

        # 7일 horizon만 분석 (단기 적중률)
        h_df = df[df["horizon_days"] == 7].copy()
        if len(h_df) < 20:
            return

        # 섹터별 적중률
        if "sector" in h_df.columns:
            _sectors = h_df["sector"].fillna("").replace("", "Unknown")
            for sector, grp in h_df.groupby(_sectors):
                if len(grp) < 10:
                    continue
                _ret = pd.to_numeric(grp["excess_return_pct"], errors="coerce")
                _valid = _ret.dropna()
                if len(_valid) < 10:
                    continue
                _mean = float(_valid.mean())
                _win = float((_valid > 0).mean() * 100)
                logger.info(
                    "섹터별 적중률 (7일): %s — %d건, 초과수익 %+.2f%%, 승률 %.0f%%",
                    sector, len(_valid), _mean, _win,
                )

        # 레짐별 적중률
        if "regime" in h_df.columns:
            _regimes = h_df["regime"].fillna("").replace("", "unknown")
            for regime, grp in h_df.groupby(_regimes):
                if len(grp) < 10:
                    continue
                _ret = pd.to_numeric(grp["excess_return_pct"], errors="coerce")
                _valid = _ret.dropna()
                if len(_valid) < 10:
                    continue
                _mean = float(_valid.mean())
                _win = float((_valid > 0).mean() * 100)
                logger.info(
                    "레짐별 적중률 (7일): %s — %d건, 초과수익 %+.2f%%, 승률 %.0f%%",
                    regime, len(_valid), _mean, _win,
                )
    except Exception as e:
        logger.debug("섹터/레짐별 적중률 분석 오류: %s", e)


def _evaluate_portfolio_performance(accuracy_path: Path) -> None:
    """추천 포트폴리오의 종합 성과를 평가하여 로그에 기록한다.

    샤프 비율, 최대 낙폭 등 핵심 성과 지표를 산출한다.
    """
    try:
        df = pd.read_csv(accuracy_path, on_bad_lines="skip", encoding="utf-8-sig")
        if df.empty or "return_pct" not in df.columns:
            return

        for horizon in (7, 14, 30):
            h_df = df[df["horizon_days"] == horizon].copy()
            if len(h_df) < 30:
                continue

            ret = pd.to_numeric(h_df["return_pct"], errors="coerce").dropna()
            excess = pd.to_numeric(h_df.get("excess_return_pct", pd.Series(dtype=float)), errors="coerce").dropna()
            if len(ret) < 30:
                continue

            avg_ret = float(ret.mean())
            std_ret = float(ret.std())
            # 샤프 비율 (연율화 근사: √(252/horizon) 스케일링)
            _ann_factor = (252 / horizon) ** 0.5
            sharpe = (avg_ret / std_ret * _ann_factor) if std_ret > 0.001 else 0.0
            win_rate = float((ret > 0).mean() * 100)
            # 연속 손실 최대 횟수
            _losses = (ret < 0).astype(int)
            _consec = _losses.groupby((_losses != _losses.shift()).cumsum()).sum()
            max_consec_loss = int(_consec.max()) if len(_consec) > 0 else 0
            # 평균 초과수익
            avg_excess = float(excess.mean()) if len(excess) > 10 else 0.0

            logger.info(
                "포트폴리오 성과 (%d일, %d건): 평균 %+.2f%%, 샤프 %.2f, "
                "승률 %.0f%%, 최대연속손실 %d건, 초과수익 %+.2f%%",
                horizon, len(ret), avg_ret, sharpe,
                win_rate, max_consec_loss, avg_excess,
            )
    except Exception as e:
        logger.debug("포트폴리오 성과 평가 오류: %s", e)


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
        _date_str = df["rec_date"].fillna("").astype(str)
        _valid_date = _date_str.str.match(r"^\d{8}$")
        df = df[_valid_date & (_date_str >= cutoff)]
        if len(df) < before:
            atomic_csv_write(accuracy_path, df)
            logger.info("적중률 데이터 정리: %d → %d건 (%d일 이전 삭제)", before, len(df), keep_days)
    except Exception as e:
        logger.warning("적중률 데이터 정리 오류: %s", e)
