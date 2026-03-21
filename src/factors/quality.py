"""퀄리티 팩터 — ROIC, ROE, 매출총이익률, 부채비율, 피오트로스키 F-Score 등."""

from __future__ import annotations

import pandas as pd


class QualityFactors:
    """재무 데이터로부터 퀄리티 팩터를 계산한다."""

    @staticmethod
    def roic(nopat: pd.Series, invested_capital: pd.Series) -> pd.Series:
        """ROIC = 세후영업이익(NOPAT) / 투하자본."""
        return nopat / invested_capital.where(invested_capital > 0, float("nan"))

    @staticmethod
    def roe(net_income: pd.Series, equity: pd.Series) -> pd.Series:
        """ROE = 순이익 / 자기자본. 음수 자기자본은 NaN 처리."""
        return net_income / equity.where(equity > 0, float("nan"))

    @staticmethod
    def gross_margin(gross_profit: pd.Series, revenue: pd.Series) -> pd.Series:
        """매출총이익률 = 매출총이익 / 매출."""
        return gross_profit / revenue.where(revenue > 0, float("nan"))

    @staticmethod
    def debt_to_equity(total_debt: pd.Series, equity: pd.Series) -> pd.Series:
        """부채비율 = 총부채 / 자기자본. 음수 자기자본은 NaN 처리."""
        return total_debt / equity.where(equity > 0, float("nan"))

    @staticmethod
    def piotroski_f_score(
        net_income: pd.Series,
        roa: pd.Series,
        roa_prev: pd.Series,
        operating_cf: pd.Series,
        long_term_debt: pd.Series,
        long_term_debt_prev: pd.Series,
        current_ratio: pd.Series,
        current_ratio_prev: pd.Series,
        shares_outstanding: pd.Series,
        shares_outstanding_prev: pd.Series,
        gross_margin: pd.Series,
        gross_margin_prev: pd.Series,
        asset_turnover: pd.Series,
        asset_turnover_prev: pd.Series,
    ) -> pd.Series:
        """피오트로스키 F-Score (0~9).

        9가지 이진 신호의 합산:
        - 수익성 (4): ROA > 0, 영업CF > 0, ROA 증가, CF > 순이익(발생주의 품질)
        - 레버리지 (3): 장기부채 감소, 유동비율 증가, 신주 미발행
        - 효율성 (2): 매출총이익률 증가, 자산회전율 증가
        """
        score = pd.Series(0, index=net_income.index)

        # 수익성 (F1: ROA > 0 — Piotroski 2000 원본)
        score += (roa > 0).astype(int)
        score += (roa > roa_prev).astype(int)
        score += (operating_cf > 0).astype(int)
        score += (operating_cf > net_income).astype(int)

        # 레버리지
        score += (long_term_debt <= long_term_debt_prev).astype(int)
        score += (current_ratio > current_ratio_prev).astype(int)
        score += (shares_outstanding <= shares_outstanding_prev).astype(int)

        # 효율성
        score += (gross_margin > gross_margin_prev).astype(int)
        score += (asset_turnover > asset_turnover_prev).astype(int)

        # 모든 입력이 NaN인 종목은 0이 아닌 NaN 반환 (데이터 부재 ≠ 최악 품질)
        all_inputs = pd.concat([
            roa, roa_prev, operating_cf, net_income,
            long_term_debt, long_term_debt_prev,
            current_ratio, current_ratio_prev,
            shares_outstanding, shares_outstanding_prev,
            gross_margin, gross_margin_prev,
            asset_turnover, asset_turnover_prev,
        ], axis=1)
        all_nan_mask = all_inputs.isna().all(axis=1)
        score = score.where(~all_nan_mask, other=float("nan"))

        return score
