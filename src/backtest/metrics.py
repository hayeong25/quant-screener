"""성과 지표 계산 — CAGR, 샤프, MDD, 소르티노 등."""

from __future__ import annotations

import numpy as np
import pandas as pd


class PerformanceMetrics:
    """포트폴리오 성과 지표를 계산한다."""

    TRADING_DAYS = 252
    RISK_FREE_RATE = 0.04  # 연 4% 기본값

    @staticmethod
    def cagr(returns: pd.Series) -> float:
        """연평균 복합 성장률 (CAGR)."""
        if returns.empty or returns.isna().all():
            return 0.0
        _clean = returns.dropna()
        if _clean.empty:
            return 0.0
        total_return = (1 + _clean).prod()
        if pd.isna(total_return) or total_return <= 0:
            return 0.0
        years = len(_clean) / PerformanceMetrics.TRADING_DAYS
        if years <= 0:
            return 0.0
        return float(np.power(total_return, 1 / years) - 1)

    @staticmethod
    def sharpe_ratio(returns: pd.Series, risk_free: float | None = None) -> float:
        """샤프 비율 = (연환산 수익 - 무위험이자율) / 연환산 변동성."""
        _std = returns.std()
        if returns.empty or pd.isna(_std) or abs(_std) < 1e-10:
            return 0.0
        rf = risk_free if risk_free is not None else PerformanceMetrics.RISK_FREE_RATE
        excess = returns.mean() - rf / PerformanceMetrics.TRADING_DAYS
        return float(excess / _std * np.sqrt(PerformanceMetrics.TRADING_DAYS))

    @staticmethod
    def sortino_ratio(returns: pd.Series, risk_free: float | None = None) -> float:
        """소르티노 비율 — 하방 리스크만 고려."""
        if returns.empty or returns.isna().all():
            return 0.0
        returns = returns.dropna()
        if returns.empty:
            return 0.0
        rf = risk_free if risk_free is not None else PerformanceMetrics.RISK_FREE_RATE
        daily_rf = rf / PerformanceMetrics.TRADING_DAYS
        excess = returns.mean() - daily_rf
        # 하방 편차: sqrt(mean(min(r - target, 0)^2))
        downside_diff = returns - daily_rf
        downside_diff = downside_diff.clip(upper=0)
        downside_dev = float(np.sqrt((downside_diff ** 2).mean()))
        if abs(downside_dev) < 1e-10:
            return 0.0
        return float(excess / downside_dev * np.sqrt(PerformanceMetrics.TRADING_DAYS))

    @staticmethod
    def max_drawdown(returns: pd.Series) -> float:
        """최대 낙폭 (MDD) — 음수 값으로 반환."""
        if returns.empty or returns.isna().all():
            return 0.0
        returns = returns.dropna()
        if returns.empty:
            return 0.0
        cumulative = (1 + returns).cumprod()
        peak = cumulative.cummax()
        drawdown = (cumulative - peak) / peak.replace(0, np.nan)
        mdd = drawdown.min()
        # peak=0 (100% 손실) 시 drawdown이 NaN → -1.0 (완전 손실)
        if pd.isna(mdd):
            return -1.0 if (cumulative <= 0).any() else 0.0
        return float(mdd)

    @staticmethod
    def calmar_ratio(returns: pd.Series) -> float:
        """칼마 비율 = CAGR / |MDD|."""
        mdd = PerformanceMetrics.max_drawdown(returns)
        if abs(mdd) < 1e-4:
            return 0.0
        calmar = PerformanceMetrics.cagr(returns) / abs(mdd)
        # 극단적 MDD에서 비현실적 Calmar 방지 (합리적 범위: -100 ~ 100)
        return float(max(min(calmar, 100.0), -100.0))

    @classmethod
    def calculate_all(
        cls,
        returns: pd.Series,
        benchmark_returns: pd.Series | None = None,
    ) -> dict[str, float]:
        """모든 성과 지표를 한 번에 계산한다."""
        result = {
            "cagr": cls.cagr(returns),
            "sharpe_ratio": cls.sharpe_ratio(returns),
            "sortino_ratio": cls.sortino_ratio(returns),
            "max_drawdown": cls.max_drawdown(returns),
            "calmar_ratio": cls.calmar_ratio(returns),
            "volatility": float(returns.std() * np.sqrt(cls.TRADING_DAYS)) if len(returns.dropna()) >= 2 else 0.0,
            "total_return": float((1 + returns.dropna()).prod() - 1) if not returns.empty and not returns.isna().all() else 0.0,
        }

        if benchmark_returns is not None and not benchmark_returns.empty:
            result["benchmark_cagr"] = cls.cagr(benchmark_returns)
            result["alpha"] = result["cagr"] - result["benchmark_cagr"]

        return result
