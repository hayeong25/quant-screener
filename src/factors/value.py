"""가치 팩터 — P/E, P/B, EV/EBITDA, FCF Yield 등."""

from __future__ import annotations

import pandas as pd


class ValueFactors:
    """재무 데이터로부터 가치 팩터를 계산한다."""

    @staticmethod
    def pe_ratio(price: pd.Series, eps: pd.Series) -> pd.Series:
        """P/E 비율 = 주가 / 주당순이익(TTM). 음수 EPS는 NaN 처리."""
        return price / eps.where(eps > 0, float("nan"))

    @staticmethod
    def pb_ratio(price: pd.Series, book_value_per_share: pd.Series) -> pd.Series:
        """P/B 비율 = 주가 / 주당순자산. 음수 순자산은 NaN 처리."""
        return price / book_value_per_share.where(book_value_per_share > 0, float("nan"))

    @staticmethod
    def ev_to_ebitda(
        market_cap: pd.Series,
        total_debt: pd.Series,
        cash: pd.Series,
        ebitda: pd.Series,
    ) -> pd.Series:
        """EV/EBITDA = (시가총액 + 총부채 - 현금) / EBITDA. 음수 EV/EBITDA는 NaN 처리."""
        ev = market_cap + total_debt - cash
        result = ev / ebitda.where(ebitda > 0, float("nan"))
        return result.where(ev > 0, float("nan"))

    @staticmethod
    def fcf_yield(free_cash_flow: pd.Series, market_cap: pd.Series) -> pd.Series:
        """FCF Yield = 잉여현금흐름 / 시가총액."""
        return free_cash_flow / market_cap.where(market_cap > 0, float("nan"))
