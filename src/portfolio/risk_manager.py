"""포트폴리오 레벨 리스크 관리 — 섹터 집중도, 상관관계, 드로다운 제한.

포트폴리오 전체의 리스크를 모니터링하고, 제약 조건을 적용한다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class RiskReport:
    """포트폴리오 리스크 분석 결과."""

    sector_weights: dict[str, float]       # 섹터별 비중
    sector_violations: list[str]           # 섹터 집중도 위반
    correlation_avg: float                 # 평균 종목간 상관계수
    diversification_score: float           # 분산투자 점수 (0~100)
    portfolio_volatility: float            # 포트폴리오 연환산 변동성
    portfolio_beta: float                  # 포트폴리오 베타
    max_drawdown_limit_ok: bool            # MDD 제한 통과 여부
    warnings: list[str] = field(default_factory=list)


# ── 기본 제약 ──────────────────────────────────────────────────────────

DEFAULT_CONSTRAINTS = {
    "max_sector_weight": 0.25,     # 섹터 최대 25% (config/universe.yaml 동기화)
    "max_single_position": 0.05,   # 단일 종목 최대 5% (config/universe.yaml 동기화)
    "max_correlation": 0.70,       # 평균 상관계수 경고 기준
    "max_portfolio_vol": 0.30,     # 포트폴리오 최대 연환산 변동성 30%
    "max_portfolio_beta": 1.3,     # 포트폴리오 최대 베타
    "max_drawdown_limit": -0.25,   # 포트폴리오 최대 낙폭 -25%
    "min_stocks": 10,              # 최소 종목 수
}


def analyze_portfolio_risk(
    weights: pd.Series,
    prices: pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
    sector_map: pd.Series | None = None,
    constraints: dict | None = None,
) -> RiskReport:
    """포트폴리오 리스크를 분석한다.

    Args:
        weights: 종목별 비중 (인덱스=ticker)
        prices: 일별 종가 (최소 60일)
        benchmark_prices: 벤치마크 일별 종가
        sector_map: 티커 → 섹터 매핑 Series
        constraints: 리스크 제약 (None이면 기본값)

    Returns:
        RiskReport
    """
    cfg = {**DEFAULT_CONSTRAINTS, **(constraints or {})}
    warnings: list[str] = []

    # 보유 종목만 필터
    held = weights[weights > 0]
    tickers = [t for t in held.index if t in prices.columns]

    if len(tickers) < 2:
        return RiskReport(
            sector_weights={}, sector_violations=[], correlation_avg=0.0,
            diversification_score=0.0, portfolio_volatility=0.0,
            portfolio_beta=0.0, max_drawdown_limit_ok=True,
            warnings=["종목 수 부족"],
        )

    w = held.reindex(tickers).fillna(0)
    w = w / w.sum()  # 정규화

    # ── 1) 섹터 집중도 ──
    sector_weights: dict[str, float] = {}
    sector_violations: list[str] = []

    if sector_map is not None:
        for tk in tickers:
            sec = sector_map.get(tk, "Unknown")
            sector_weights[sec] = sector_weights.get(sec, 0) + w[tk]
        for sec, sw in sector_weights.items():
            if sw > cfg["max_sector_weight"]:
                sector_violations.append(
                    f"{sec}: {sw:.1%} (한도 {cfg['max_sector_weight']:.0%})"
                )
                warnings.append(f"섹터 집중 - {sec} {sw:.1%}")

    # ── 2) 상관관계 분석 ──
    returns = prices[tickers].pct_change().dropna()
    if len(returns) >= 30:
        corr_matrix = returns.corr()
        # 대각선 제외 평균
        mask = np.ones_like(corr_matrix, dtype=bool)
        np.fill_diagonal(mask, False)
        correlation_avg = float(corr_matrix.values[mask].mean())
    else:
        correlation_avg = 0.0

    if correlation_avg > cfg["max_correlation"]:
        warnings.append(f"높은 평균 상관관계: {correlation_avg:.2f}")

    # ── 3) 분산투자 점수 (0~100) ──
    # HHI (Herfindahl-Hirschman Index) 기반
    hhi = float((w ** 2).sum())
    n_effective = 1 / hhi if hhi > 0 else len(tickers)
    # 1/N이면 HHI=1/N, 집중이면 HHI→1
    diversification_score = min(100, max(0, (1 - hhi) * 100))

    if len(tickers) < cfg["min_stocks"]:
        warnings.append(f"종목 수 부족: {len(tickers)}개 (최소 {cfg['min_stocks']})")

    # ── 4) 포트폴리오 변동성 ──
    if len(returns) >= 30:
        cov_matrix = returns.cov() * 252  # 연환산
        w_arr = w.reindex(tickers).values
        port_var = float(w_arr @ cov_matrix.values @ w_arr)
        portfolio_volatility = float(np.sqrt(max(port_var, 0)))
    else:
        portfolio_volatility = 0.0

    if portfolio_volatility > cfg["max_portfolio_vol"]:
        warnings.append(f"높은 포트폴리오 변동성: {portfolio_volatility:.1%}")

    # ── 5) 포트폴리오 베타 ──
    portfolio_beta = 0.0
    if benchmark_prices is not None and len(benchmark_prices) >= 60:
        bench_ret = benchmark_prices.pct_change().dropna()
        port_ret = (returns[tickers] * w.reindex(tickers).values).sum(axis=1)
        common_idx = port_ret.index.intersection(bench_ret.index)
        if len(common_idx) >= 30:
            pr = port_ret.reindex(common_idx)
            br = bench_ret.reindex(common_idx)
            cov_pb = float(pr.cov(br))
            var_b = float(br.var())
            if abs(var_b) > 1e-10:
                portfolio_beta = cov_pb / var_b

    if portfolio_beta > cfg["max_portfolio_beta"]:
        warnings.append(f"높은 포트폴리오 베타: {portfolio_beta:.2f}")

    # ── 6) MDD 체크 ──
    max_drawdown_limit_ok = True
    if len(returns) >= 30:
        port_ret = (returns[tickers] * w.reindex(tickers).values).sum(axis=1)
        cum = (1 + port_ret).cumprod()
        peak = cum.cummax()
        dd = ((cum - peak) / peak).min()
        if dd < cfg["max_drawdown_limit"]:
            max_drawdown_limit_ok = False
            warnings.append(f"MDD 제한 초과: {dd:.1%} (한도 {cfg['max_drawdown_limit']:.0%})")

    return RiskReport(
        sector_weights=sector_weights,
        sector_violations=sector_violations,
        correlation_avg=correlation_avg,
        diversification_score=diversification_score,
        portfolio_volatility=portfolio_volatility,
        portfolio_beta=portfolio_beta,
        max_drawdown_limit_ok=max_drawdown_limit_ok,
        warnings=warnings,
    )


def apply_risk_constraints(
    portfolio: pd.DataFrame,
    sector_map: pd.Series | None = None,
    max_sector: float = 0.25,
    max_position: float = 0.05,
) -> pd.DataFrame:
    """리스크 제약을 적용하여 포트폴리오 비중을 조정한다.

    Args:
        portfolio: weight 컬럼 포함 DataFrame
        sector_map: 티커 → 섹터
        max_sector: 섹터 최대 비중
        max_position: 개별 종목 최대 비중

    Returns:
        조정된 포트폴리오
    """
    result = portfolio.copy()

    # 개별 종목 제한
    result["weight"] = result["weight"].clip(upper=max_position)

    # 섹터 제한
    if sector_map is not None and "weight" in result.columns:
        for _ in range(5):  # 반복 수렴
            sectors = sector_map.reindex(result.index).fillna("Unknown")
            for sec in sectors.unique():
                mask = sectors == sec
                sec_total = result.loc[mask, "weight"].sum()
                if sec_total > max_sector:
                    scale = max_sector / sec_total
                    result.loc[mask, "weight"] *= scale

    # 재정규화
    total = result["weight"].sum()
    if total > 1e-10:
        result["weight"] = result["weight"] / total

    return result
