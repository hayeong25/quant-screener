"""Walk-forward 백테스팅 엔진.

흐름:
  1. 전체 기간을 리밸런싱 구간으로 분할 (월간/분기)
  2. 각 리밸런싱 시점에서 과거 데이터만으로 팩터 스코어링
  3. TOP N 종목 동일비중 포트폴리오 구성
  4. 다음 리밸런싱까지 일별 수익률 계산 (거래비용 차감)
  5. 전 기간 성과 지표 산출

핵심 원칙:
  - Point-in-time 무결성: 각 리밸런싱 시점에서 미래 데이터 사용 불가
  - 거래비용·슬리피지 반영
  - 벤치마크(SPY) 대비 알파 측정
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest.metrics import PerformanceMetrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """백테스트 결과 컨테이너."""

    portfolio_returns: pd.Series      # 일별 포트폴리오 수익률
    benchmark_returns: pd.Series      # 일별 벤치마크 수익률
    cumulative_portfolio: pd.Series   # 누적 수익률 (1 기준)
    cumulative_benchmark: pd.Series   # 누적 벤치마크
    metrics: dict[str, float]         # 성과 지표
    trades: pd.DataFrame              # 리밸런싱 이력
    period_returns: pd.DataFrame      # 구간별 수익률 비교

    @classmethod
    def empty(cls) -> "BacktestResult":
        """빈 백테스트 결과를 생성한다."""
        _empty = pd.Series(dtype=float)
        return cls(
            portfolio_returns=_empty,
            benchmark_returns=_empty,
            cumulative_portfolio=_empty,
            cumulative_benchmark=_empty,
            metrics=PerformanceMetrics.calculate_all(_empty),
            trades=pd.DataFrame(),
            period_returns=pd.DataFrame(),
        )


class BacktestEngine:
    """팩터 기반 전략의 Walk-forward 백테스트."""

    def __init__(self, config_path: str = "config/settings.yaml", market: str = "us"):
        with open(config_path, encoding="utf-8") as f:
            full_cfg = yaml.safe_load(f) or {}
        cfg = full_cfg.get("backtest", {})
        # 상세 거래비용 사용 (accuracy.py와 동일 로직)
        tc = full_cfg.get("transaction_costs", {}).get(market.lower(), {})
        if tc:
            commission = tc.get("commission_pct", 0)
            tax = tc.get("tax_pct", 0) + tc.get("sec_fee_pct", 0)
            slippage = tc.get("slippage_pct", 0)
            fx = tc.get("fx_conversion_pct", 0)
            # 왕복(매수+매도): commission×2 + tax(매도만) + slippage×2 + fx×2
            self._round_trip_cost = (commission * 2 + tax + slippage * 2 + fx * 2) / 100
        else:
            # fallback: 기존 backtest 섹션
            self._round_trip_cost = (
                cfg.get("transaction_cost", 0.1) + cfg.get("slippage", 0.05)
            ) * 2 / 100

    def run(
        self,
        signals: pd.DataFrame,
        prices: pd.DataFrame,
        benchmark_prices: pd.Series | None = None,
        rebalance_freq: str = "M",
        top_n: int = 30,
    ) -> BacktestResult:
        """Walk-forward 백테스트를 실행한다.

        Args:
            signals: MultiIndex(date, ticker) DataFrame, 'composite_score' 컬럼 필수.
                     각 date는 리밸런싱 시점에서 해당 시점까지의 데이터만으로
                     산출된 스코어여야 한다 (point-in-time).
            prices: 인덱스=date, 컬럼=ticker의 일별 종가.
            benchmark_prices: 벤치마크 일별 종가 Series.
            rebalance_freq: 리밸런싱 빈도 ("M": 월간, "Q": 분기).
            top_n: 포트폴리오 종목 수.

        Returns:
            BacktestResult
        """
        logger.info(
            "백테스트 시작: freq=%s, top_n=%d, round_trip_cost=%.4f%%",
            rebalance_freq, top_n,
            self._round_trip_cost * 100,
        )

        # 일별 수익률
        daily_returns = prices.pct_change(fill_method=None)

        # 벤치마크 수익률
        if benchmark_prices is not None:
            bench_ret = benchmark_prices.pct_change(fill_method=None)
        else:
            bench_ret = pd.Series(0.0, index=prices.index)

        # 시그널이 있는 리밸런싱 날짜 추출
        signal_dates = sorted(signals.index.get_level_values(0).unique())
        if len(signal_dates) < 2:
            logger.warning("시그널 날짜 %d개 — 최소 2개 필요", len(signal_dates))
            return BacktestResult.empty()

        # 전체 기간 일별 포트폴리오 수익률 저장
        all_port_returns: list[pd.Series] = []
        all_bench_returns: list[pd.Series] = []
        trade_records: list[dict] = []
        period_records: list[dict] = []

        prev_holdings: dict[str, float] = {}  # ticker -> weight

        for i, reb_date in enumerate(signal_dates):
            # 다음 리밸런싱 날짜 (또는 데이터 마지막)
            if i + 1 < len(signal_dates):
                next_date = signal_dates[i + 1]
            else:
                # 마지막 시그널 이후 가격 데이터 끝까지
                next_date = prices.index[-1]

            # 해당 날짜의 TOP N 종목 선택
            try:
                day_scores = signals.loc[reb_date]
            except KeyError:
                continue

            # 단일 ticker → Series 반환 시 DataFrame으로 변환
            if isinstance(day_scores, pd.Series):
                day_scores = day_scores.to_frame().T

            if "composite_score" not in day_scores.columns:
                continue

            # 유효 점수가 없으면 건너뜀 (nlargest는 all-NaN에도 비어있지 않은 결과 반환)
            _valid_scores = day_scores["composite_score"].dropna()
            if _valid_scores.empty:
                continue
            top_stocks = day_scores.nlargest(top_n, "composite_score")
            if top_stocks.empty:
                continue
            new_holdings = {
                tk: 1.0 / len(top_stocks) for tk in top_stocks.index
            }

            # 리밸런싱 ~ 다음 리밸런싱 구간의 일별 수익률
            mask = (daily_returns.index > reb_date) & (daily_returns.index <= next_date)
            period_ret = daily_returns.loc[mask]
            period_bench = bench_ret.reindex(period_ret.index).fillna(0)

            if period_ret.empty:
                prev_holdings = new_holdings
                continue

            # 포트폴리오 일별 수익률 = 종목별 수익률의 가중 평균
            avail_tickers = [t for t in new_holdings
                           if t in period_ret.columns and period_ret[t].notna().any()]
            if not avail_tickers:
                prev_holdings = new_holdings
                continue

            weights = pd.Series(
                {t: new_holdings[t] for t in avail_tickers}
            )
            weights = weights / weights.sum()  # 사용 가능 종목으로 재정규화
            actual_new_holdings = weights.to_dict()

            # 거래비용 계산: 실제 집행 가중치 기준 회전율 × 왕복 총 비용
            # prev_holdings도 이전 기간의 실제 집행 가중치이므로 정확한 회전율 계산 가능
            turnover = self._calc_turnover(prev_holdings, actual_new_holdings)
            round_trip_cost = turnover * self._round_trip_cost

            # NaN 종목 가중치 재정규화: 특정 일에 가격 데이터 누락 시 나머지 종목으로 보정
            _daily_ret = period_ret[avail_tickers]
            _valid = _daily_ret.notna()
            _adj_w = (weights * _valid).div((weights * _valid).sum(axis=1).replace(0, 1.0), axis=0)
            port_daily = (_daily_ret.fillna(0) * _adj_w).sum(axis=1)

            # 리밸런싱 첫 날에 거래비용 차감
            if len(port_daily) > 0:
                port_daily.iloc[0] -= round_trip_cost

            all_port_returns.append(port_daily)
            all_bench_returns.append(period_bench)

            # 구간 수익률 기록
            period_port_ret = float((1 + port_daily).prod() - 1)
            period_bench_ret = float(
                (1 + period_bench.reindex(port_daily.index).fillna(0)).prod() - 1
            )
            period_records.append({
                "rebalance_date": reb_date,
                "end_date": next_date,
                "n_stocks": len(avail_tickers),
                "turnover": round(turnover, 4),
                "cost": round(round_trip_cost, 6),
                "port_return": round(period_port_ret, 6),
                "bench_return": round(period_bench_ret, 6),
                "excess_return": round(period_port_ret - period_bench_ret, 6),
            })

            # 트레이드 기록
            for tk in avail_tickers:
                is_new = tk not in prev_holdings
                trade_records.append({
                    "date": reb_date,
                    "ticker": tk,
                    "weight": round(weights[tk], 4),
                    "action": "BUY" if is_new else "HOLD",
                    "score": float(top_stocks.loc[tk, "composite_score"])
                    if tk in top_stocks.index else 0.0,
                })
            for tk in prev_holdings:
                if tk not in actual_new_holdings:
                    trade_records.append({
                        "date": reb_date,
                        "ticker": tk,
                        "weight": 0.0,
                        "action": "SELL",
                        "score": 0.0,
                    })

            # 실제 집행된 가중치를 저장 — 다음 리밸런싱 회전율 계산이
            # intended 배분이 아닌 실제 포지션 기준으로 이루어지도록 보장
            prev_holdings = actual_new_holdings

        # 전체 기간 결합
        if not all_port_returns:
            return BacktestResult.empty()

        portfolio_returns = pd.concat(all_port_returns)
        benchmark_returns = pd.concat(all_bench_returns).reindex(
            portfolio_returns.index
        ).fillna(0)

        # 누적 수익률
        cum_port = (1 + portfolio_returns).cumprod()
        cum_bench = (1 + benchmark_returns).cumprod()

        # 성과 지표
        metrics = PerformanceMetrics.calculate_all(portfolio_returns, benchmark_returns)

        # 추가 지표
        metrics["n_rebalances"] = len(period_records)
        metrics["avg_turnover"] = float(
            np.mean([p["turnover"] for p in period_records])
        ) if period_records else 0.0
        metrics["total_cost"] = float(
            np.sum([p["cost"] for p in period_records])
        ) if period_records else 0.0
        metrics["win_rate"] = float(
            np.mean([p["excess_return"] > 0 for p in period_records])
        ) if period_records else 0.0
        metrics["avg_excess_return"] = float(
            np.mean([p["excess_return"] for p in period_records])
        ) if period_records else 0.0

        # Information Ratio = 연율화(초과수익 평균) / 연율화(초과수익 std)
        excess = (portfolio_returns - benchmark_returns).dropna()
        if len(excess) > 20 and abs(excess.std()) >= 1e-10:
            metrics["information_ratio"] = float(
                excess.mean() / excess.std() * np.sqrt(252)
            )
        else:
            metrics["information_ratio"] = 0.0

        logger.info(
            "백테스트 완료: %d일, %d회 리밸런싱, CAGR=%.2f%%, Alpha=%.2f%%, "
            "Sharpe=%.2f, MDD=%.2f%%, IR=%.2f, Win Rate=%.1f%%",
            len(portfolio_returns), len(period_records),
            metrics["cagr"] * 100,
            metrics.get("alpha", 0) * 100,
            metrics["sharpe_ratio"],
            metrics["max_drawdown"] * 100,
            metrics["information_ratio"],
            metrics["win_rate"] * 100,
        )

        return BacktestResult(
            portfolio_returns=portfolio_returns,
            benchmark_returns=benchmark_returns,
            cumulative_portfolio=cum_port,
            cumulative_benchmark=cum_bench,
            metrics=metrics,
            trades=pd.DataFrame(trade_records),
            period_returns=pd.DataFrame(period_records),
        )

    @staticmethod
    def _calc_turnover(
        old: dict[str, float], new: dict[str, float]
    ) -> float:
        """포트폴리오 회전율 = 변경된 비중의 절대값 합 / 2."""
        all_tickers = set(old) | set(new)
        total_change = sum(
            abs(new.get(t, 0) - old.get(t, 0)) for t in all_tickers
        )
        return total_change / 2  # 편도 기준


def run_walkforward_backtest(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    fundamentals_fetcher,
    factor_calculator,
    rebalance_freq: str = "M",
    top_n: int = 30,
    lookback_months: int = 12,
    config_path: str = "config/settings.yaml",
    market: str = "us",
) -> BacktestResult:
    """Walk-forward 백테스트를 end-to-end로 실행한다.

    매 리밸런싱 시점마다:
      1. 해당 시점까지의 가격만으로 모멘텀/리스크 팩터 계산
      2. 최신 재무데이터(info)로 밸류/퀄리티/성장 팩터 계산
         (Point-in-time 제약: info는 현재 스냅샷이므로 과거 시점 정확도 보장 불가)
      3. 스코어링 → TOP N 선택

    Args:
        prices: 전 종목 일별 종가 (최소 2년)
        benchmark_prices: 벤치마크 일별 종가
        fundamentals_fetcher: fetch_fundamentals(tickers) → DataFrame
        factor_calculator: calculate_factors(fundamentals, prices, benchmark) → DataFrame
        rebalance_freq: "M" (월간) 또는 "Q" (분기)
        top_n: 포트폴리오 종목 수
        lookback_months: 팩터 계산용 과거 기간 (월)
        config_path: 설정 파일 경로

    Returns:
        BacktestResult
    """
    from src.factors.registry import FactorRegistry
    from src.scoring.composite import CompositeScorer

    logger.info(
        "Walk-forward 백테스트: freq=%s, top_n=%d, lookback=%d개월",
        rebalance_freq, top_n, lookback_months,
    )

    engine = BacktestEngine(config_path, market=market)

    if prices.empty:
        logger.warning("가격 데이터 없음 — 백테스트 중단")
        return BacktestResult.empty()

    # 리밸런싱 날짜 생성
    date_range = prices.index
    reb_dates = pd.date_range(
        start=date_range[0] + pd.DateOffset(months=lookback_months),
        end=date_range[-1],
        freq={"M": "BME", "Q": "BQE"}.get(rebalance_freq, "BME"),
    )

    # 가격 데이터에 존재하는 날짜로 매핑
    valid_reb_dates = []
    for d in reb_dates:
        closest = date_range[date_range <= d]
        if len(closest) > 0:
            valid_reb_dates.append(closest[-1])
    valid_reb_dates = sorted(set(valid_reb_dates))

    logger.info("리밸런싱 날짜: %d회 (%s ~ %s)",
                len(valid_reb_dates),
                valid_reb_dates[0].strftime("%Y-%m-%d") if valid_reb_dates else "N/A",
                valid_reb_dates[-1].strftime("%Y-%m-%d") if valid_reb_dates else "N/A")

    # 재무 데이터: 전체 유니버스에 대해 1회 조회 (point-in-time 제약 주의)
    all_tickers = prices.columns.tolist()
    logger.info("재무 데이터 수집 중 (point-in-time 제약: 현재 스냅샷 사용)...")
    fundamentals = fundamentals_fetcher(all_tickers)

    # 팩터 YAML 로드 (config_path에서 디렉토리 추론)
    _config_dir = Path(config_path).parent
    registry = FactorRegistry(str(_config_dir / "factors.yaml"))
    scorer = CompositeScorer(registry)

    # 각 리밸런싱 시점에서 스코어링
    all_signals = []

    for reb_date in valid_reb_dates:
        # 해당 시점까지의 가격만 사용 (미래 가격 누출 방지)
        hist_prices = prices.loc[:reb_date]
        hist_bench = benchmark_prices.loc[:reb_date]

        if len(hist_prices) < 253:
            continue

        # 팩터 계산 (가격 기반 팩터는 해당 시점까지만 사용)
        try:
            factors = factor_calculator(fundamentals, hist_prices, hist_bench)
        except Exception as e:
            logger.warning("팩터 계산 실패 (%s): %s", reb_date, e, exc_info=True)
            continue

        # 스코어링
        scoring_names = registry.all_factor_names()
        scoring_cols = [c for c in scoring_names if c in factors.columns]
        scoring_input = factors[scoring_cols].copy()
        _n_sc = len(scoring_cols)
        scoring_input = scoring_input.dropna(thresh=(_n_sc + 1) // 2)
        # sector 컬럼은 dropna 후에 추가 (sector_neutral 정규화용)
        if "sector" in factors.columns:
            scoring_input["sector"] = factors["sector"].reindex(scoring_input.index)

        if scoring_input.empty:
            continue

        try:
            scored = scorer.score(scoring_input)
        except Exception as e:
            logger.warning("스코어링 실패 (%s): %s", reb_date, e, exc_info=True)
            continue

        # MultiIndex signal 추가
        scored_with_date = scored.copy()
        scored_with_date["date"] = reb_date
        scored_with_date = scored_with_date.set_index("date", append=True)
        scored_with_date = scored_with_date.reorder_levels([1, 0])
        all_signals.append(scored_with_date)

        logger.info("  %s: %d종목 스코어링 완료",
                     reb_date.strftime("%Y-%m-%d"), len(scored))

    if not all_signals:
        logger.warning("유효한 시그널 없음 — 백테스트 중단")
        return BacktestResult.empty()

    signals = pd.concat(all_signals)

    # 백테스트 실행
    return engine.run(
        signals=signals,
        prices=prices,
        benchmark_prices=benchmark_prices,
        rebalance_freq=rebalance_freq,
        top_n=top_n,
    )
