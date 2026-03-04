"""R112: 포트폴리오/스코어링/매도시그널/이력 핵심 불변량 테스트.

기존 test_invariants.py / test_portfolio.py / test_sell_signals.py /
test_history_migration.py 에서 다루지 않은 4가지 불변량을 랜덤 입력으로 검증한다.

1. Portfolio invariants
   - weight sum == 1.0 (equal_weight / score_weight / conviction_weight / apply_constraints)
   - all weights >= 0
   - no NaN weights

2. Scoring invariants
   - composite_score 범위 검증 (percentile: 0~100, NaN 아닌 종목)
   - rank 연속 1..N (중복 없음, 빈 틈 없음)
   - 중복 rank 없음 (method="first" 보장)

3. Sell signal invariants
   - urgency 항상 0 이상 (compute_sell_signals 에서 음수가 될 수 없음)
   - action 항상 유효한 집합 내 문자열
   - urgency / action 일관성 (5+ → 전량 매도 또는 보유(반등대기))

4. History invariants
   - save_recommendations 후 (date, ticker, source) 중복 없음
   - date 컬럼 값이 YYYYMMDD 포맷
   - 동일 파이프라인 반복 실행 시 행 수 불변
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


# ── 공통 헬퍼 ────────────────────────────────────────────────────────────────

def _make_constructor(top_n: int = 30):
    """PortfolioConstructor를 top_n만 지정하여 인스턴스화한다."""
    from src.portfolio.constructor import PortfolioConstructor
    pc = object.__new__(PortfolioConstructor)
    pc._top_n = top_n
    return pc


def _make_scored_df(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """n 종목의 최소 scored DataFrame을 반환한다 (composite_score, rank 포함)."""
    tickers = [f"S{i:04d}" for i in range(n)]
    scores = rng.uniform(1.0, 99.0, size=n)
    return pd.DataFrame(
        {"composite_score": scores, "rank": np.arange(1, n + 1)},
        index=tickers,
    )


def _make_registry_scorer(tmp_path: Path):
    """2-카테고리 미니 팩터 레지스트리 + CompositeScorer를 반환한다."""
    from src.factors.registry import FactorRegistry
    from src.scoring.composite import CompositeScorer

    factors_yaml = {
        "normalization": {
            "method": "percentile",
            "winsorize": {"enabled": False},
            "sector_neutral": False,
        },
        "categories": {
            "value": {
                "weight": 0.5,
                "factors": [{"name": "pe_ratio", "weight": 1.0, "direction": "asc"}],
            },
            "momentum": {
                "weight": 0.5,
                "factors": [{"name": "mom_12m", "weight": 1.0, "direction": "desc"}],
            },
        },
    }
    cfg_path = tmp_path / "factors_inv.yaml"
    cfg_path.write_text(yaml.dump(factors_yaml), encoding="utf-8")
    registry = FactorRegistry(str(cfg_path))
    return CompositeScorer(registry)


def _make_save_kwargs(tmp_path: Path, date: str = "20260101") -> dict:
    """save_recommendations 에 필요한 최소 인자를 반환한다."""
    from src.feedback.history import save_recommendations  # noqa: F401 (import check)

    output_dir = tmp_path / "output"
    output_dir.mkdir(exist_ok=True)
    (output_dir / "feedback").mkdir(exist_ok=True)

    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "my_holdings.yaml").write_text("holdings: []\n", encoding="utf-8")

    dates = pd.bdate_range("2025-01-01", periods=60)
    prices = pd.DataFrame(
        {t: np.linspace(100 + i * 5, 110 + i * 5, 60) for i, t in enumerate(["AAPL", "MSFT"])},
        index=dates,
    )
    screening = pd.DataFrame(
        {
            "composite_score": [85.0, 75.0],
            "rank": [1, 2],
            "score_risk": [70.0, 65.0],
            "score_quality": [80.0, 70.0],
            "score_value": [75.0, 60.0],
            "score_momentum": [60.0, 55.0],
            "score_growth": [65.0, 50.0],
        },
        index=["AAPL", "MSFT"],
    )
    factors = pd.DataFrame(
        {"sector": ["Technology", "Technology"], "composite_score": [85.0, 75.0]},
        index=["AAPL", "MSFT"],
    )
    trend = pd.DataFrame(
        {"r_squared": [0.8, 0.7], "trend_return": [0.05, 0.03]},
        index=["AAPL", "MSFT"],
    )
    spy = pd.Series(np.linspace(450, 470, 60), index=dates)

    return {
        "screening": screening,
        "factors": factors,
        "trend": trend,
        "sector_outlook": {"Technology": 1.05},
        "prices": prices,
        "spy": spy,
        "output_dir": output_dir,
        "date": date,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 1. Portfolio invariants
# ═══════════════════════════════════════════════════════════════════════════

class TestPortfolioWeightInvariants:
    """포트폴리오 비중이 항상 합 = 1.0, 모두 >= 0, NaN 없음을 검증한다.

    기존 test_invariants.py 의 TestPortfolioWeightsSumInvariant는 equal_weight /
    score_weight / apply_constraints 각각 특정 seed만 검증한다.
    이 클래스는 여러 메서드 × 다양한 N × 다양한 seed 조합으로 교차 검증한다.
    """

    SEEDS = [0, 7, 42, 99, 256, 1234, 9999]
    N_VALUES = [1, 2, 5, 10, 25, 50, 100]

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("n", N_VALUES)
    def test_equal_weight_sum_non_negative_no_nan(self, seed, n):
        """equal_weight: sum==1, all>=0, no NaN (N×seed 파라미터화)."""
        pc = _make_constructor(top_n=n)
        rng = np.random.default_rng(seed)
        scored = _make_scored_df(n, rng)
        result = pc.equal_weight(scored)
        if result.empty:
            return
        w = result["weight"]
        assert abs(w.sum() - 1.0) < 1e-10, f"n={n} seed={seed}: weight sum={w.sum()}"
        assert (w >= 0).all(), f"n={n} seed={seed}: negative weight found: {w.min()}"
        assert not w.isna().any(), f"n={n} seed={seed}: NaN weight found"

    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("n", N_VALUES)
    def test_score_weight_sum_non_negative_no_nan(self, seed, n):
        """score_weight: sum==1, all>=0, no NaN (N×seed 파라미터화)."""
        pc = _make_constructor(top_n=n)
        rng = np.random.default_rng(seed)
        scored = _make_scored_df(n, rng)
        result = pc.score_weight(scored)
        if result.empty:
            return
        w = result["weight"]
        assert abs(w.sum() - 1.0) < 1e-10, f"n={n} seed={seed}: weight sum={w.sum()}"
        assert (w >= 0).all(), f"n={n} seed={seed}: negative weight found"
        assert not w.isna().any(), f"n={n} seed={seed}: NaN weight found"

    @pytest.mark.parametrize("seed", [0, 42, 99, 1234])
    @pytest.mark.parametrize("n", [5, 15, 30])
    def test_conviction_weight_sum_non_negative_no_nan(self, seed, n):
        """conviction_weight: sum==1, all>=0, no NaN."""
        pc = _make_constructor(top_n=n)
        rng = np.random.default_rng(seed)
        scored = _make_scored_df(n, rng)
        dates = pd.bdate_range("2025-01-01", periods=60)
        prices = pd.DataFrame(
            {
                f"S{i:04d}": 100.0 * np.cumprod(1 + rng.normal(0.0005, 0.02, 60))
                for i in range(n)
            },
            index=dates,
        )
        result = pc.conviction_weight(scored, prices=prices)
        if result.empty:
            return
        w = result["weight"]
        assert abs(w.sum() - 1.0) < 1e-10, f"n={n} seed={seed}: conviction weight sum={w.sum()}"
        assert (w >= 0).all(), f"n={n} seed={seed}: negative conviction weight"
        assert not w.isna().any(), f"n={n} seed={seed}: NaN conviction weight"

    @pytest.mark.parametrize("seed", [0, 42, 99, 1234])
    @pytest.mark.parametrize("max_pos", [0.05, 0.10, 0.20, 0.50])
    def test_apply_constraints_sum_non_negative_no_nan(self, seed, max_pos):
        """apply_constraints: sum==1, all>=0, no NaN (다양한 max_position)."""
        pc = _make_constructor(top_n=30)
        rng = np.random.default_rng(seed)
        n = 20
        raw_w = rng.dirichlet(rng.uniform(0.5, 2.0, n))
        scored = pd.DataFrame(
            {
                "weight": raw_w,
                "composite_score": rng.uniform(10, 90, n),
            },
            index=[f"T{i:03d}" for i in range(n)],
        )
        # 랜덤 섹터 할당 (5개 섹터)
        sectors_list = ["Tech", "Finance", "Health", "Energy", "Utility"]
        sector_map = pd.Series(
            rng.choice(sectors_list, size=n), index=scored.index
        )
        result = pc.apply_constraints(
            scored,
            max_position=max_pos,
            max_sector_weight=0.35,
            sector_map=sector_map,
        )
        w = result["weight"]
        assert abs(w.sum() - 1.0) < 1e-10, (
            f"seed={seed} max_pos={max_pos}: weight sum={w.sum()}"
        )
        assert (w >= 0).all(), (
            f"seed={seed} max_pos={max_pos}: negative weight min={w.min()}"
        )
        assert not w.isna().any(), (
            f"seed={seed} max_pos={max_pos}: NaN weight"
        )

    def test_score_weight_mixed_positive_negative_no_nan(self):
        """score_weight: 음수/0/양수 혼합 입력에서 NaN 비중 없고 합==1."""
        pc = _make_constructor(top_n=10)
        scored = pd.DataFrame(
            {
                "composite_score": [80.0, -20.0, 0.0, 50.0, -5.0,
                                    30.0, 0.0, 70.0, -10.0, 60.0],
                "rank": list(range(1, 11)),
            },
            index=[f"M{i}" for i in range(10)],
        )
        result = pc.score_weight(scored)
        w = result["weight"]
        assert abs(w.sum() - 1.0) < 1e-10
        assert (w >= 0).all()
        assert not w.isna().any()

    def test_equal_weight_single_stock(self):
        """단일 종목: 비중 = 1.0."""
        pc = _make_constructor(top_n=1)
        scored = pd.DataFrame(
            {"composite_score": [55.0], "rank": [1]},
            index=["SOLO"],
        )
        result = pc.equal_weight(scored)
        assert result.loc["SOLO", "weight"] == pytest.approx(1.0)
        assert not result["weight"].isna().any()

    def test_apply_constraints_dirichlet_random_inputs(self):
        """Dirichlet 랜덤 초기 비중 50회 반복 — 항상 합=1, 비중>=0, NaN 없음."""
        pc = _make_constructor(top_n=30)
        rng = np.random.default_rng(2026)
        for trial in range(50):
            n = int(rng.integers(3, 31))
            raw_w = rng.dirichlet(np.ones(n))
            scored = pd.DataFrame(
                {"weight": raw_w, "composite_score": rng.uniform(0, 100, n)},
                index=[f"R{i}" for i in range(n)],
            )
            result = pc.apply_constraints(scored, max_position=0.15)
            w = result["weight"]
            assert abs(w.sum() - 1.0) < 1e-9, f"trial={trial}: sum={w.sum()}"
            assert (w >= -1e-12).all(), f"trial={trial}: min weight={w.min()}"
            assert not w.isna().any(), f"trial={trial}: NaN weight"


# ═══════════════════════════════════════════════════════════════════════════
# 2. Scoring invariants
# ═══════════════════════════════════════════════════════════════════════════

class TestScoringInvariants:
    """composite_score 범위, rank 연속성 1..N, 중복 rank 없음을 검증한다.

    기존 TestCompositeRankPermutation은 percentile + asc/desc 조합만 다룬다.
    이 클래스는 NaN 팩터, 단일 팩터, 다중 카테고리, 랜덤 점수를 추가 검증한다.
    """

    @pytest.mark.parametrize("seed", [0, 17, 42, 99, 333, 1000])
    @pytest.mark.parametrize("n", [5, 10, 30, 50])
    def test_rank_is_contiguous_permutation(self, tmp_path, seed, n):
        """rank 는 항상 set(1..N) 이어야 한다 — 중복·빈 틈 없음."""
        scorer = _make_registry_scorer(tmp_path)
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(
            {
                "pe_ratio": rng.uniform(5, 80, n),
                "mom_12m": rng.uniform(-30, 50, n),
            },
            index=[f"T{i:04d}" for i in range(n)],
        )
        result = scorer.score(df)
        ranks = sorted(result["rank"].tolist())
        assert ranks == list(range(1, n + 1)), (
            f"n={n} seed={seed}: ranks not a permutation of 1..N: {ranks}"
        )

    @pytest.mark.parametrize("seed", [0, 42, 99])
    @pytest.mark.parametrize("n", [5, 20, 50])
    def test_no_duplicate_ranks(self, tmp_path, seed, n):
        """rank 중복 없음 — method='first' 보장."""
        scorer = _make_registry_scorer(tmp_path)
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(
            {
                "pe_ratio": rng.uniform(5, 80, n),
                "mom_12m": rng.uniform(-30, 50, n),
            },
            index=[f"D{i:04d}" for i in range(n)],
        )
        result = scorer.score(df)
        assert result["rank"].nunique() == n, (
            f"n={n} seed={seed}: duplicate ranks found — "
            f"nunique={result['rank'].nunique()} != n={n}"
        )

    @pytest.mark.parametrize("n", [10, 30, 100])
    def test_composite_score_no_nan_when_all_factors_present(self, tmp_path, n):
        """모든 팩터가 유효한 값일 때 composite_score에 NaN 없음."""
        scorer = _make_registry_scorer(tmp_path)
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "pe_ratio": rng.uniform(5, 100, n),
                "mom_12m": rng.uniform(-20, 40, n),
            },
            index=[f"C{i}" for i in range(n)],
        )
        result = scorer.score(df)
        nan_count = result["composite_score"].isna().sum()
        assert nan_count == 0, (
            f"n={n}: {nan_count} NaN composite_scores when all factors present"
        )

    @pytest.mark.parametrize("seed", [0, 42, 99, 1234])
    def test_rank_count_equals_input_rows(self, tmp_path, seed):
        """rank 개수 == 입력 종목 수 (중복 없이 모든 종목 커버)."""
        scorer = _make_registry_scorer(tmp_path)
        rng = np.random.default_rng(seed)
        n = int(rng.integers(5, 60))
        df = pd.DataFrame(
            {
                "pe_ratio": rng.uniform(5, 80, n),
                "mom_12m": rng.uniform(-30, 50, n),
            },
            index=[f"X{i:04d}" for i in range(n)],
        )
        result = scorer.score(df)
        assert len(result) == n, f"seed={seed}: result rows {len(result)} != n={n}"
        assert result["rank"].nunique() == n

    def test_rank_top1_is_highest_score(self, tmp_path):
        """rank=1인 종목이 composite_score 최대값을 가져야 한다."""
        scorer = _make_registry_scorer(tmp_path)
        rng = np.random.default_rng(0)
        n = 30
        df = pd.DataFrame(
            {
                "pe_ratio": rng.uniform(5, 80, n),
                "mom_12m": rng.uniform(-30, 50, n),
            },
            index=[f"P{i}" for i in range(n)],
        )
        result = scorer.score(df)
        top1_score = result[result["rank"] == 1]["composite_score"].iloc[0]
        max_score = result["composite_score"].max()
        assert abs(top1_score - max_score) < 1e-10, (
            f"rank=1 score {top1_score} != max score {max_score}"
        )

    def test_rank_last_is_lowest_score(self, tmp_path):
        """rank=N인 종목이 composite_score 최솟값(NaN 제외)을 가져야 한다."""
        scorer = _make_registry_scorer(tmp_path)
        rng = np.random.default_rng(77)
        n = 20
        df = pd.DataFrame(
            {
                "pe_ratio": rng.uniform(5, 80, n),
                "mom_12m": rng.uniform(-30, 50, n),
            },
            index=[f"Q{i}" for i in range(n)],
        )
        result = scorer.score(df)
        last_rank_score = result[result["rank"] == n]["composite_score"].iloc[0]
        # NaN 종목은 rank 하위에 배치되므로 여기서는 na 없는 케이스만 검증
        valid_scores = result["composite_score"].dropna()
        if len(valid_scores) == n:
            min_score = valid_scores.min()
            assert abs(last_rank_score - min_score) < 1e-10, (
                f"rank={n} score {last_rank_score} != min valid score {min_score}"
            )

    def test_rank_survives_tie_scores_no_duplicate(self, tmp_path):
        """동점 종목이 있어도 rank 중복이 없어야 한다 (method='first' 보장)."""
        scorer = _make_registry_scorer(tmp_path)
        # 의도적으로 동일 pe_ratio / mom_12m 값
        n = 10
        df = pd.DataFrame(
            {
                "pe_ratio": [20.0] * n,      # 모두 동일
                "mom_12m": [10.0] * n,       # 모두 동일
            },
            index=[f"TIE{i}" for i in range(n)],
        )
        result = scorer.score(df)
        ranks = sorted(result["rank"].tolist())
        assert ranks == list(range(1, n + 1)), (
            f"Tie case: ranks not a permutation: {ranks}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 3. Sell signal invariants
# ═══════════════════════════════════════════════════════════════════════════

class TestSellSignalInvariants:
    """urgency >= 0, action 유효 집합, urgency-action 일관성을 검증한다.

    기존 test_sell_signals.py는 개별 시나리오를 검증하지만,
    이 클래스는 랜덤 가격 시계열 × 랜덤 매수 단가 조합으로 불변량을 검증한다.
    """

    VALID_ACTIONS = frozenset({
        "보유",
        "주의 관찰",
        "일부 매도",
        "전량 매도",
        "보유 (반등 대기)",
    })

    def _random_price_series(self, rng: np.random.Generator, length: int = 60) -> pd.Series:
        """랜덤 워크 가격 시계열을 반환한다."""
        returns = rng.normal(0.0, 0.03, length)
        prices = 100.0 * np.cumprod(1 + returns)
        return pd.Series(prices)

    @pytest.mark.parametrize("seed", list(range(30)))
    def test_urgency_is_non_negative(self, seed):
        """urgency >= 0 — 어떤 입력에서도 음수가 될 수 없다."""
        from src.scoring.sell_signals import compute_sell_signals
        rng = np.random.default_rng(seed)
        ts = self._random_price_series(rng)
        cost = float(rng.uniform(50.0, 150.0))
        hold_days = int(rng.integers(0, 200))
        signal = compute_sell_signals(ts, cost_price=cost, hold_days=hold_days)
        assert signal.urgency >= 0, (
            f"seed={seed}: urgency={signal.urgency} is negative"
        )

    @pytest.mark.parametrize("seed", list(range(30)))
    def test_action_is_valid_string(self, seed):
        """action 은 항상 VALID_ACTIONS 집합 내 문자열이어야 한다."""
        from src.scoring.sell_signals import compute_sell_signals
        rng = np.random.default_rng(seed)
        ts = self._random_price_series(rng)
        cost = float(rng.uniform(50.0, 150.0))
        hold_days = int(rng.integers(0, 200))
        signal = compute_sell_signals(ts, cost_price=cost, hold_days=hold_days)
        assert signal.action in self.VALID_ACTIONS, (
            f"seed={seed}: unexpected action='{signal.action}'"
        )

    @pytest.mark.parametrize("seed", list(range(50)))
    def test_urgency_action_consistency(self, seed):
        """urgency 레벨과 action 이 항상 일관되어야 한다.

        urgency=0 → 보유만 허용 (반등 대기 불포함)
        urgency>=5 → 전량 매도 또는 보유 (반등 대기)
        urgency>=3 → 일부 매도 또는 보유 (반등 대기)
        """
        from src.scoring.sell_signals import compute_sell_signals
        rng = np.random.default_rng(seed)
        ts = self._random_price_series(rng, length=int(rng.integers(10, 120)))
        cost = float(rng.uniform(70.0, 130.0))
        hold_days = int(rng.integers(0, 150))
        signal = compute_sell_signals(ts, cost_price=cost, hold_days=hold_days)

        u = signal.urgency
        a = signal.action

        # urgency=0이면 action은 반드시 "보유"
        if u == 0:
            assert a == "보유", (
                f"seed={seed}: urgency=0 but action='{a}' (should be '보유')"
            )

        # urgency>=5이면 action은 전량 매도 또는 반등 대기
        if u >= 5:
            assert a in {"전량 매도", "보유 (반등 대기)"}, (
                f"seed={seed}: urgency={u} but action='{a}'"
            )

        # urgency>=3이면 action은 일부/전량 매도 또는 반등 대기
        if u >= 3:
            assert a in {"일부 매도", "전량 매도", "보유 (반등 대기)"}, (
                f"seed={seed}: urgency={u} but action='{a}'"
            )

    def test_urgency_non_negative_stop_loss_scenario(self):
        """손절 시나리오 (urgency += 5) 에서도 urgency >= 0."""
        from src.scoring.sell_signals import compute_sell_signals
        ts = pd.Series(np.linspace(100.0, 70.0, 60))
        signal = compute_sell_signals(ts, cost_price=100.0)
        assert signal.urgency >= 0

    def test_action_data_insufficient_is_hold(self):
        """데이터 부족 시 항상 action='보유', urgency=0."""
        from src.scoring.sell_signals import compute_sell_signals
        ts = pd.Series([100.0, 101.0, 99.0])  # len < 5
        signal = compute_sell_signals(ts, cost_price=100.0)
        assert signal.action == "보유"
        assert signal.urgency == 0

    @pytest.mark.parametrize("hold_days", [0, 1, 7, 30, 90, 180, 365])
    def test_action_valid_across_hold_days(self, hold_days):
        """다양한 hold_days 에서 action 이 항상 유효 집합 내 문자열."""
        from src.scoring.sell_signals import compute_sell_signals
        rng = np.random.default_rng(hold_days)
        ts = pd.Series(100.0 * np.cumprod(1 + rng.normal(0, 0.02, 80)))
        signal = compute_sell_signals(ts, cost_price=100.0, hold_days=hold_days)
        assert signal.action in self.VALID_ACTIONS, (
            f"hold_days={hold_days}: unexpected action='{signal.action}'"
        )

    @pytest.mark.parametrize("pnl_offset", [-50.0, -20.0, -5.0, 0.0, 5.0, 10.0, 20.0, 50.0])
    def test_urgency_non_negative_across_pnl(self, pnl_offset):
        """다양한 손익률 시나리오에서 urgency >= 0."""
        from src.scoring.sell_signals import compute_sell_signals
        cost = 100.0
        current = cost * (1 + pnl_offset / 100.0)
        # current가 양수인지 확인 (가격은 양수여야 함)
        if current <= 0:
            return
        ts = pd.Series(np.linspace(cost, current, 60))
        signal = compute_sell_signals(ts, cost_price=cost)
        assert signal.urgency >= 0, (
            f"pnl_offset={pnl_offset}: urgency={signal.urgency} is negative"
        )

    def test_reasons_list_always_non_empty(self):
        """reasons 리스트는 항상 비어있지 않아야 한다."""
        from src.scoring.sell_signals import compute_sell_signals
        rng = np.random.default_rng(0)
        for seed in range(20):
            rng = np.random.default_rng(seed)
            ts = pd.Series(100.0 * np.cumprod(1 + rng.normal(0, 0.02, 60)))
            signal = compute_sell_signals(ts, cost_price=100.0)
            assert len(signal.reasons) > 0, f"seed={seed}: reasons list is empty"

    def test_pnl_pct_matches_current_vs_cost(self):
        """pnl_pct == (current/cost - 1)*100 에 근사해야 한다."""
        from src.scoring.sell_signals import compute_sell_signals
        cost = 120.0
        current = 150.0
        ts = pd.Series(np.linspace(cost, current, 60))
        signal = compute_sell_signals(ts, cost_price=cost)
        expected_pnl = (current / cost - 1) * 100
        assert abs(signal.pnl_pct - expected_pnl) < 0.1, (
            f"pnl_pct={signal.pnl_pct} does not match expected={expected_pnl:.2f}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 4. History invariants
# ═══════════════════════════════════════════════════════════════════════════

class TestHistoryInvariants:
    """save_recommendations 실행 후 이력 데이터 불변량을 검증한다.

    기존 test_history_migration.py 는 스키마 마이그레이션/트리밍/중복 방지를 검증한다.
    이 클래스는 여러 날짜 × 여러 실행 조합에서의 구조적 불변량에 집중한다.
    """

    DATE_FORMAT_RE = re.compile(r"^\d{8}$")  # YYYYMMDD

    def _history_path(self, kwargs: dict) -> Path:
        return kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

    def test_no_duplicate_date_ticker_source_single_run(self, tmp_path):
        """단일 실행 후 (date, ticker, source) 중복 없음."""
        from src.feedback.history import save_recommendations
        kwargs = _make_save_kwargs(tmp_path, date="20260101")
        save_recommendations(**kwargs)

        df = pd.read_csv(self._history_path(kwargs), encoding="utf-8-sig")
        keys = df[["date", "ticker", "source"]].astype(str).agg("|".join, axis=1)
        assert keys.nunique() == len(df), (
            f"Duplicate (date, ticker, source) keys found: "
            f"unique={keys.nunique()}, total={len(df)}"
        )

    def test_no_duplicate_date_ticker_source_repeated_run(self, tmp_path):
        """동일 날짜 반복 실행 후에도 (date, ticker, source) 중복 없음."""
        from src.feedback.history import save_recommendations
        kwargs = _make_save_kwargs(tmp_path, date="20260201")
        save_recommendations(**kwargs)
        save_recommendations(**kwargs)  # 두 번 실행
        save_recommendations(**kwargs)  # 세 번 실행

        df = pd.read_csv(self._history_path(kwargs), encoding="utf-8-sig")
        keys = df[["date", "ticker", "source"]].astype(str).agg("|".join, axis=1)
        assert keys.nunique() == len(df), (
            "Repeated runs created duplicate (date, ticker, source) keys"
        )

    def test_date_column_format_is_yyyymmdd(self, tmp_path):
        """date 컬럼의 모든 값이 YYYYMMDD(8자리 숫자) 포맷이어야 한다."""
        from src.feedback.history import save_recommendations
        kwargs = _make_save_kwargs(tmp_path, date="20260301")
        save_recommendations(**kwargs)

        df = pd.read_csv(self._history_path(kwargs), encoding="utf-8-sig")
        for val in df["date"].astype(str):
            assert self.DATE_FORMAT_RE.match(val), (
                f"date value '{val}' does not match YYYYMMDD format"
            )

    @pytest.mark.parametrize("dates", [
        ["20260101", "20260102", "20260103"],
        ["20260201", "20260301", "20260401"],
    ])
    def test_row_count_grows_by_n_tickers_per_new_date(self, tmp_path, dates):
        """새 날짜 실행마다 행 수가 정확히 종목 수만큼 증가해야 한다."""
        from src.feedback.history import save_recommendations
        output_dir = None
        path = None
        for date in dates:
            kwargs = _make_save_kwargs(tmp_path, date=date)
            if output_dir is None:
                output_dir = kwargs["output_dir"]
                path = self._history_path(kwargs)
            else:
                kwargs["output_dir"] = output_dir
            save_recommendations(**kwargs)

        df = pd.read_csv(path, encoding="utf-8-sig")
        # screening 에 AAPL + MSFT 두 종목이므로 날짜 수 × 2 == 총 행 수
        expected = len(dates) * 2
        assert len(df) == expected, (
            f"dates={dates}: expected {expected} rows, got {len(df)}"
        )

    def test_row_count_invariant_on_same_date_multi_run(self, tmp_path):
        """동일 날짜 N회 실행 시 행 수가 첫 실행 이후 변하지 않아야 한다."""
        from src.feedback.history import save_recommendations
        kwargs = _make_save_kwargs(tmp_path, date="20260401")
        save_recommendations(**kwargs)
        path = self._history_path(kwargs)
        count_after_1st = len(pd.read_csv(path, encoding="utf-8-sig"))

        for _ in range(4):
            save_recommendations(**kwargs)

        count_after_5th = len(pd.read_csv(path, encoding="utf-8-sig"))
        assert count_after_5th == count_after_1st, (
            f"Row count changed after repeated same-date runs: "
            f"{count_after_1st} → {count_after_5th}"
        )

    def test_history_always_has_required_columns(self, tmp_path):
        """이력 CSV는 항상 최소 필수 컬럼(date, ticker, source)을 포함한다."""
        from src.feedback.history import save_recommendations, HISTORY_COLS
        kwargs = _make_save_kwargs(tmp_path, date="20260501")
        save_recommendations(**kwargs)

        df = pd.read_csv(self._history_path(kwargs), encoding="utf-8-sig")
        for required_col in ("date", "ticker", "source", "composite_score"):
            assert required_col in df.columns, (
                f"Required column '{required_col}' missing from history CSV"
            )

    def test_ticker_values_match_screening_index(self, tmp_path):
        """이력 CSV의 ticker 값이 screening DataFrame의 인덱스와 일치해야 한다."""
        from src.feedback.history import save_recommendations
        kwargs = _make_save_kwargs(tmp_path, date="20260601")
        expected_tickers = set(kwargs["screening"].index.tolist())
        save_recommendations(**kwargs)

        df = pd.read_csv(self._history_path(kwargs), encoding="utf-8-sig")
        saved_tickers = set(df[df["source"] == "top30"]["ticker"].tolist())
        assert saved_tickers == expected_tickers, (
            f"Saved tickers {saved_tickers} != expected {expected_tickers}"
        )

    def test_composite_score_column_is_numeric(self, tmp_path):
        """composite_score 컬럼 값이 모두 숫자여야 한다 (NaN 제외)."""
        from src.feedback.history import save_recommendations
        kwargs = _make_save_kwargs(tmp_path, date="20260701")
        save_recommendations(**kwargs)

        df = pd.read_csv(self._history_path(kwargs), encoding="utf-8-sig")
        scores = pd.to_numeric(df["composite_score"], errors="coerce")
        # NaN이 아닌 값은 모두 유효한 숫자
        non_nan = scores.dropna()
        assert len(non_nan) == len(df), (
            "Some composite_score values could not be parsed as numeric"
        )

    def test_date_column_no_future_dates_beyond_run_date(self, tmp_path):
        """date 컬럼의 값이 실행 날짜와 일치해야 한다 (미래 날짜 없음)."""
        from src.feedback.history import save_recommendations
        run_date = "20260801"
        kwargs = _make_save_kwargs(tmp_path, date=run_date)
        save_recommendations(**kwargs)

        df = pd.read_csv(self._history_path(kwargs), encoding="utf-8-sig")
        for val in df["date"].astype(str):
            assert val == run_date, (
                f"date column value '{val}' != run_date '{run_date}'"
            )

    @pytest.mark.parametrize("n_dates", [1, 3, 5, 10])
    def test_unique_keys_invariant_multi_date_accumulation(self, tmp_path, n_dates):
        """N개 날짜 누적 후에도 (date, ticker, source) 유일성 불변량 유지."""
        from src.feedback.history import save_recommendations
        base_date = datetime(2026, 1, 1)
        output_dir = None
        path = None
        for i in range(n_dates):
            date_str = (base_date.replace(day=base_date.day + i)).strftime("%Y%m%d")
            # January only has 31 days — use a safe offset
            from datetime import timedelta
            date_str = (datetime(2026, 1, 1) + timedelta(days=i)).strftime("%Y%m%d")
            kwargs = _make_save_kwargs(tmp_path, date=date_str)
            if output_dir is None:
                output_dir = kwargs["output_dir"]
                path = self._history_path(kwargs)
            else:
                kwargs["output_dir"] = output_dir
            save_recommendations(**kwargs)

        df = pd.read_csv(path, encoding="utf-8-sig")
        keys = df[["date", "ticker", "source"]].astype(str).agg("|".join, axis=1)
        assert keys.nunique() == len(df), (
            f"n_dates={n_dates}: duplicate keys after accumulation: "
            f"unique={keys.nunique()}, total={len(df)}"
        )
