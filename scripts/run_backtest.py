"""Walk-forward 백테스트 실행 스크립트.

사용법:
  python scripts/run_backtest.py [--freq M|Q] [--top-n 30] [--lookback 12]

동작:
  1. 2년 가격 데이터 다운로드
  2. 재무 데이터 수집
  3. 매월(또는 분기) 리밸런싱 시점에서 과거 데이터만으로 팩터 계산 → 스코어링
  4. TOP N 동일비중 포트폴리오 구성 → 다음 리밸런싱까지 보유
  5. 벤치마크(SPY) 대비 성과 측정

주의:
  - 재무 데이터는 현재 스냅샷 사용 (yfinance 제약)
  - 가격 기반 팩터(모멘텀, 변동성, MDD)는 point-in-time 무결
  - 재무 기반 팩터(PE, ROE, ROIC)는 look-ahead bias 가능성 존재
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr is not None:
        sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import yfinance as yf

from src.backtest import run_walkforward_backtest
from src.scoring.regime import detect_regime, fetch_vix

logger = logging.getLogger("backtest")


def main():
    parser = argparse.ArgumentParser(description="Walk-forward 백테스트")
    parser.add_argument("--freq", default="M", choices=["M", "Q"],
                        help="리밸런싱 빈도 (M=월간, Q=분기)")
    parser.add_argument("--top-n", type=int, default=30,
                        help="포트폴리오 종목 수")
    parser.add_argument("--lookback", type=int, default=12,
                        help="팩터 계산 최소 과거 기간 (월)")
    parser.add_argument("--period", default="2y",
                        help="가격 데이터 기간 (yfinance format)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error(f"--top-n은 1 이상이어야 합니다 (입력값: {args.top_n})")
    if args.lookback < 1:
        parser.error(f"--lookback은 1 이상이어야 합니다 (입력값: {args.lookback})")

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )

    start = time.time()

    # 1. 유니버스 수집
    from scripts.run_screener import fetch_universe, fetch_fundamentals, fetch_prices, calculate_factors

    logger.info("=" * 70)
    logger.info("  WALK-FORWARD BACKTEST")
    logger.info("  freq=%s, top_n=%d, lookback=%d months, period=%s",
                args.freq, args.top_n, args.lookback, args.period)
    logger.info("=" * 70)

    tickers, name_map = fetch_universe()

    # 2. 가격 데이터
    close_prices, volume_data = fetch_prices(tickers, period=args.period)
    _spy_raw = yf.download("SPY", period=args.period, auto_adjust=True, progress=False, timeout=30)
    if _spy_raw.empty:
        logger.error("SPY 벤치마크 데이터 수집 실패 — 백테스트 중단")
        return
    spy = _spy_raw["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0] if spy.shape[1] > 0 else pd.Series(dtype=float)

    # 3. 백테스트 실행
    # calculate_factors에 volume 전달하는 wrapper
    # prices는 walk-forward 루프에서 reb_date까지 슬라이스된 DataFrame이므로
    # volume도 동일 기간으로 잘라야 미래 거래량 누출(look-ahead bias)을 방지한다.
    def _calc_factors(fund, prices, bench):
        hist_volume = volume_data.loc[:prices.index[-1]] if volume_data is not None and not prices.empty else volume_data
        return calculate_factors(fund, prices, bench, volume=hist_volume)

    result = run_walkforward_backtest(
        prices=close_prices,
        benchmark_prices=spy,
        fundamentals_fetcher=fetch_fundamentals,
        factor_calculator=_calc_factors,
        rebalance_freq=args.freq,
        top_n=args.top_n,
        lookback_months=args.lookback,
        config_path=str(PROJECT_ROOT / "config" / "settings.yaml"),
    )

    # 4. 결과 출력
    elapsed = time.time() - start
    _print_results(result, elapsed)

    # 5. 시장 레짐 분석
    logger.info("시장 레짐 분석 중...")
    vix = fetch_vix(args.period)
    regime = detect_regime(spy, vix)
    logger.info("현재 시장 레짐: %s (확신도 %.0f%%)", regime.label, regime.confidence * 100)
    for k, v in regime.signals.items():
        logger.info("  %s: %s", k, v)

    # 6. 결과 저장
    output_dir = PROJECT_ROOT / "output" / "backtest"
    output_dir.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now().strftime("%Y%m%d")

    result.portfolio_returns.to_csv(output_dir / f"returns_{today}.csv", encoding="utf-8-sig")
    result.period_returns.to_csv(output_dir / f"periods_{today}.csv", index=False, encoding="utf-8-sig")
    result.trades.to_csv(output_dir / f"trades_{today}.csv", index=False, encoding="utf-8-sig")

    # 누적 수익률 저장
    cum_df = pd.DataFrame({
        "portfolio": result.cumulative_portfolio,
        "benchmark": result.cumulative_benchmark,
    })
    cum_df.to_csv(output_dir / f"cumulative_{today}.csv", encoding="utf-8-sig")

    # 메트릭 저장
    import json
    with open(output_dir / f"metrics_{today}.json", "w", encoding="utf-8") as f:
        _safe_metrics = {}
        for k, v in result.metrics.items():
            if isinstance(v, float):
                v = 0.0 if (np.isnan(v) or np.isinf(v)) else round(v, 6)
            _safe_metrics[k] = v
        json.dump(_safe_metrics, f, ensure_ascii=False, indent=2)

    # 시장 레짐 저장
    with open(output_dir / f"regime_{today}.json", "w", encoding="utf-8") as f:
        json.dump({
            "regime": regime.regime,
            "label": regime.label,
            "confidence": round(regime.confidence, 3),
            "signals": regime.signals,
            "adjustments": regime.adjustments,
        }, f, ensure_ascii=False, indent=2)

    logger.info("결과 저장: %s", output_dir)


def _print_results(result, elapsed: float):
    """백테스트 결과를 터미널에 출력한다."""
    m = result.metrics

    print("\n" + "=" * 70)
    print("  WALK-FORWARD BACKTEST RESULTS")
    print("=" * 70)

    if not result.portfolio_returns.empty:
        print(f"\n  기간: {result.portfolio_returns.index[0].strftime('%Y-%m-%d')}"
              f" ~ {result.portfolio_returns.index[-1].strftime('%Y-%m-%d')}"
              f" ({len(result.portfolio_returns)}거래일)")
    print(f"  리밸런싱: {m.get('n_rebalances', 0)}회")
    print(f"  소요 시간: {elapsed:.0f}초")

    print(f"\n  {'지표':<25s} {'포트폴리오':>12s} {'벤치마크':>12s}")
    print("  " + "-" * 50)
    print(f"  {'CAGR':<25s} {m.get('cagr', 0)*100:>11.2f}% {m.get('benchmark_cagr', 0)*100:>11.2f}%")
    print(f"  {'Total Return':<25s} {m.get('total_return', 0)*100:>11.2f}%")
    print(f"  {'Alpha (vs Benchmark)':<25s} {m.get('alpha', 0)*100:>11.2f}%")
    print(f"  {'Sharpe Ratio':<25s} {m.get('sharpe_ratio', 0):>12.3f}")
    print(f"  {'Sortino Ratio':<25s} {m.get('sortino_ratio', 0):>12.3f}")
    print(f"  {'Max Drawdown':<25s} {m.get('max_drawdown', 0)*100:>11.2f}%")
    print(f"  {'Calmar Ratio':<25s} {m.get('calmar_ratio', 0):>12.3f}")
    print(f"  {'Volatility (Annual)':<25s} {m.get('volatility', 0)*100:>11.2f}%")
    print(f"  {'Information Ratio':<25s} {m.get('information_ratio', 0):>12.3f}")

    print(f"\n  {'Win Rate (vs Bench)':<25s} {m.get('win_rate', 0)*100:>11.1f}%")
    print(f"  {'Avg Excess Return':<25s} {m.get('avg_excess_return', 0)*100:>11.4f}%")
    print(f"  {'Avg Turnover':<25s} {m.get('avg_turnover', 0)*100:>11.1f}%")
    print(f"  {'Total Cost':<25s} {m.get('total_cost', 0)*100:>11.4f}%")

    # 구간별 수익률
    if not result.period_returns.empty:
        pr = result.period_returns
        print(f"\n  {'구간별 수익률 (최근 6회)':}")
        print(f"  {'리밸런싱일':<12s} {'포트폴리오':>10s} {'벤치마크':>10s} {'초과':>10s} {'종목수':>6s}")
        print("  " + "-" * 50)
        for _, row in pr.tail(6).iterrows():
            d = pd.Timestamp(row["rebalance_date"]).strftime("%Y-%m-%d")
            print(f"  {d:<12s} {row['port_return']*100:>9.2f}% "
                  f"{row['bench_return']*100:>9.2f}% "
                  f"{row['excess_return']*100:>9.2f}% "
                  f"{int(row['n_stocks']):>6d}")

    print("\n" + "=" * 70)

    # 판정
    alpha = m.get("alpha", 0) * 100
    sharpe = m.get("sharpe_ratio", 0)
    ir = m.get("information_ratio", 0)
    win = m.get("win_rate", 0) * 100

    print("\n  [판정]")
    if alpha > 3 and sharpe > 1.0 and ir > 0.5:
        print("  *** 우수: Alpha %.2f%%, Sharpe %.2f, IR %.2f — 실전 검토 가치 있음" % (alpha, sharpe, ir))
    elif alpha > 0 and sharpe > 0.5:
        print("  ** 양호: Alpha %.2f%%, Sharpe %.2f — 추가 개선 필요" % (alpha, sharpe))
    elif alpha > 0:
        print("  * 미흡: Alpha %.2f%%로 양수이나 Sharpe %.2f 낮음 — 리스크 대비 수익 불충분" % (alpha, sharpe))
    else:
        print("  - 부진: Alpha %.2f%% — 벤치마크 미달. 팩터/가중치 재검토 필요" % alpha)

    print(f"  Win Rate: {win:.1f}% (벤치마크 초과 구간 비율)")
    print()


if __name__ == "__main__":
    main()
