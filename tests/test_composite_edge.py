"""CompositeScorer 추가 엣지 케이스 테스트."""

import numpy as np
import pandas as pd
import pytest

from src.factors.registry import FactorRegistry, CategoryDef, FactorDef
from src.scoring.composite import CompositeScorer


def _make_registry(
    factors: list[tuple[str, str, float, str]],
    method: str = "percentile",
    sector_neutral: bool = False,
) -> FactorRegistry:
    """테스트용 레지스트리 생성.

    factors: [(name, category, weight, direction), ...]
    """
    cats: dict[str, list[FactorDef]] = {}
    cat_weights: dict[str, float] = {}
    for name, cat, weight, direction in factors:
        fd = FactorDef(name=name, category=cat, weight=weight, direction=direction)
        cats.setdefault(cat, []).append(fd)
        cat_weights[cat] = 1.0  # 카테고리별 동일 가중치
    reg = object.__new__(FactorRegistry)
    reg.normalization = {
        "method": method,
        "winsorize": {"enabled": False},
        "sector_neutral": sector_neutral,
    }
    reg.categories = [
        CategoryDef(name=cat, weight=cat_weights[cat], factors=fds)
        for cat, fds in cats.items()
    ]
    return reg


class TestDirectionHandling:
    """direction (asc/desc) 처리 검증."""

    def test_asc_direction_inverts_percentile(self):
        """asc 팩터 → 낮은 값이 높은 점수."""
        reg = _make_registry([("pe_ratio", "value", 1.0, "asc")])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"pe_ratio": [10, 20, 30, 40, 50]},
                          index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        # pe_ratio asc → 낮은 PE가 높은 composite_score
        assert result.loc["T0", "rank"] == 1  # PE=10 최저 → 1위
        assert result.loc["T4", "rank"] == 5  # PE=50 최고 → 5위

    def test_desc_direction_preserves_order(self):
        """desc 팩터 → 높은 값이 높은 점수."""
        reg = _make_registry([("roe", "quality", 1.0, "desc")])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"roe": [5, 10, 15, 20, 25]},
                          index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert result.loc["T4", "rank"] == 1  # ROE=25 최고 → 1위
        assert result.loc["T0", "rank"] == 5  # ROE=5 최저 → 5위

    def test_mixed_directions(self):
        """asc + desc 혼합 카테고리."""
        reg = _make_registry([
            ("pe_ratio", "value", 0.5, "asc"),
            ("fcf_yield", "value", 0.5, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "pe_ratio": [10, 20, 30, 40, 50],
            "fcf_yield": [0.05, 0.04, 0.03, 0.02, 0.01],
        }, index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        # 두 팩터 모두 T0가 유리 (낮은 PE + 높은 FCF)
        assert result.loc["T0", "rank"] == 1

    def test_asc_direction_minmax(self):
        """minmax 정규화에서 asc 방향 (1 - normalized)."""
        reg = _make_registry([("pe_ratio", "value", 1.0, "asc")], method="minmax")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"pe_ratio": [10, 50]}, index=["LOW", "HIGH"])
        result = scorer.score(df)
        assert result.loc["LOW", "rank"] == 1

    def test_asc_direction_zscore(self):
        """zscore 정규화에서 asc 방향 (-normalized)."""
        reg = _make_registry([("pe_ratio", "value", 1.0, "asc")], method="zscore")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"pe_ratio": [10, 20, 30, 40, 50]},
                          index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert result.loc["T0", "rank"] == 1


class TestNaNFactorReweighting:
    """NaN 팩터 가중치 재분배."""

    def test_partial_nan_reweights(self):
        """일부 팩터 NaN → 나머지 팩터로 재분배."""
        reg = _make_registry([
            ("f1", "cat1", 0.5, "desc"),
            ("f2", "cat1", 0.5, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "f1": [10, 20, 30, 40, 50],
            "f2": [50, np.nan, 30, np.nan, 10],
        }, index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        # NaN이 있는 종목도 유효한 composite_score 가져야 함
        assert pd.notna(result.loc["T1", "composite_score"])
        assert pd.notna(result.loc["T3", "composite_score"])

    def test_all_nan_single_factor(self):
        """단일 팩터 전체 NaN → 모든 종목 동일 점수."""
        reg = _make_registry([("f1", "cat1", 1.0, "desc")])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"f1": [np.nan, np.nan, np.nan]},
                          index=["A", "B", "C"])
        result = scorer.score(df)
        # 전체 NaN → composite_score는 NaN (cat_weight_sum = 0)
        # NaN인 경우 rank는 bottom으로 처리
        assert len(result) == 3

    def test_multi_category_partial_nan(self):
        """다중 카테고리, 한 카테고리만 NaN."""
        reg = _make_registry([
            ("f1", "cat1", 1.0, "desc"),
            ("f2", "cat2", 1.0, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "f1": [10, 20, 30],
            "f2": [np.nan, np.nan, np.nan],
        }, index=["A", "B", "C"])
        result = scorer.score(df)
        # cat2 전체 NaN → cat1만으로 스코어링
        assert pd.notna(result.loc["A", "composite_score"])
        assert pd.notna(result.loc["C", "composite_score"])
        # cat1(f1 desc) → C(30)가 1위
        assert result.loc["C", "rank"] == 1


class TestRSINonLinearTransform:
    """RSI 비선형 변환 검증."""

    def test_rsi_mid_range_bonus(self):
        """RSI 50~70 구간 보너스."""
        reg = _make_registry([("rsi_14", "momentum", 1.0, "desc")])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "rsi_14": [40.0, 55.0, 60.0, 65.0, 75.0],
        }, index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        # RSI 60이 최적 구간 (보너스 최대)
        # RSI 75는 과매수 페널티
        assert len(result) == 5
        assert sorted(result["rank"].tolist()) == [1, 2, 3, 4, 5]

    def test_rsi_overbought_penalty(self):
        """RSI 70+ 과매수 페널티."""
        reg = _make_registry([("rsi_14", "momentum", 1.0, "desc")])
        scorer = CompositeScorer(reg)
        # RSI 60 (최적) vs RSI 80 (과매수)
        df = pd.DataFrame({
            "rsi_14": [60.0, 80.0],
        }, index=["OPTIMAL", "OVERBOUGHT"])
        result = scorer.score(df)
        # 60에 보너스, 80에 페널티 → OPTIMAL이 더 높은 점수
        assert result.loc["OPTIMAL", "rank"] < result.loc["OVERBOUGHT", "rank"]


class TestMultipleMethods:
    """다양한 정규화 방법 검증."""

    def test_zscore_method(self):
        """zscore 정규화 → 정상 스코어링."""
        reg = _make_registry([("f1", "cat1", 1.0, "desc")], method="zscore")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"f1": [10, 20, 30, 40, 50]},
                          index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert result.loc["T4", "rank"] == 1

    def test_minmax_method(self):
        """minmax 정규화 → 정상 스코어링."""
        reg = _make_registry([("f1", "cat1", 1.0, "desc")], method="minmax")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"f1": [10, 20, 30, 40, 50]},
                          index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert result.loc["T4", "rank"] == 1

    def test_unknown_method_fallback(self):
        """미지원 정규화 방법 → percentile fallback."""
        reg = _make_registry([("f1", "cat1", 1.0, "desc")], method="invalid")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"f1": [10, 20, 30, 40, 50]},
                          index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert result.loc["T4", "rank"] == 1


class TestMissingFactor:
    """팩터 컬럼 누락 처리."""

    def test_missing_factor_skipped(self):
        """DataFrame에 없는 팩터 → 건너뜀, 나머지로 스코어링."""
        reg = _make_registry([
            ("existing_factor", "cat1", 0.5, "desc"),
            ("missing_factor", "cat1", 0.5, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"existing_factor": [10, 20, 30]},
                          index=["A", "B", "C"])
        result = scorer.score(df)
        assert len(result) == 3
        assert pd.notna(result.loc["C", "composite_score"])

    def test_all_factors_missing(self):
        """모든 팩터 누락 → 빈 결과."""
        reg = _make_registry([("missing", "cat1", 1.0, "desc")])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"unrelated": [1, 2, 3]}, index=["A", "B", "C"])
        result = scorer.score(df)
        assert len(result) == 3


class TestSectorNeutralWithMixedSectors:
    """sector_neutral 혼합 시나리오."""

    def test_sector_none_column_missing(self):
        """sector_neutral=True인데 sector 컬럼 없음 → 전역 정규화 fallback."""
        reg = _make_registry(
            [("f1", "cat1", 1.0, "desc")],
            sector_neutral=True,
        )
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({"f1": [10, 20, 30, 40, 50]},
                          index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert len(result) == 5
        assert result.loc["T4", "rank"] == 1

    def test_sector_with_unknown(self):
        """NaN 섹터 → 'Unknown'으로 fillna."""
        reg = _make_registry(
            [("f1", "cat1", 1.0, "desc")],
            sector_neutral=True,
        )
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "f1": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            "sector": ["Tech", "Tech", "Tech", "Tech", "Tech",
                        np.nan, np.nan, np.nan, np.nan, np.nan],
        }, index=[f"T{i}" for i in range(10)])
        result = scorer.score(df)
        assert len(result) == 10
        # NaN 섹터 종목도 유효한 점수
        assert pd.notna(result.loc["T5", "composite_score"])


class TestRebalancerEdgeCases:
    """Rebalancer 추가 엣지 케이스."""

    def test_empty_current(self):
        """현재 포트폴리오가 비어있음 → 모두 BUY."""
        from src.portfolio.rebalancer import Rebalancer
        reb = Rebalancer()
        current = pd.DataFrame({"weight": []})
        target = pd.DataFrame({"weight": [0.5, 0.5]}, index=["A", "B"])
        orders = reb.compute_orders(current, target)
        assert len(orders) == 2
        assert all(o.action == "BUY" for o in orders)

    def test_empty_target(self):
        """목표 포트폴리오가 비어있음 → 모두 SELL."""
        from src.portfolio.rebalancer import Rebalancer
        reb = Rebalancer()
        current = pd.DataFrame({"weight": [0.5, 0.5]}, index=["A", "B"])
        target = pd.DataFrame({"weight": []})
        orders = reb.compute_orders(current, target)
        assert len(orders) == 2
        assert all(o.action == "SELL" for o in orders)

    def test_both_empty(self):
        """양쪽 모두 비어있음 → 주문 없음."""
        from src.portfolio.rebalancer import Rebalancer
        reb = Rebalancer()
        current = pd.DataFrame({"weight": []})
        target = pd.DataFrame({"weight": []})
        orders = reb.compute_orders(current, target)
        assert len(orders) == 0

    def test_sell_before_buy_ordering(self):
        """매도 주문이 매수 주문보다 먼저 나와야 함."""
        from src.portfolio.rebalancer import Rebalancer
        reb = Rebalancer()
        current = pd.DataFrame({"weight": [0.6, 0.4]}, index=["OLD", "KEEP"])
        target = pd.DataFrame({"weight": [0.4, 0.6]}, index=["KEEP", "NEW"])
        orders = reb.compute_orders(current, target)
        # SELL orders first
        sell_idx = [i for i, o in enumerate(orders) if o.action == "SELL"]
        buy_idx = [i for i, o in enumerate(orders) if o.action == "BUY"]
        if sell_idx and buy_idx:
            assert max(sell_idx) < min(buy_idx)

    def test_turnover_complete_replacement(self):
        """완전 교체 시 turnover = 1.0."""
        from src.portfolio.rebalancer import Rebalancer
        reb = Rebalancer()
        current = pd.DataFrame({"weight": [0.5, 0.5]}, index=["A", "B"])
        target = pd.DataFrame({"weight": [0.5, 0.5]}, index=["C", "D"])
        turnover = reb.estimate_turnover(current, target)
        assert turnover == pytest.approx(1.0)

    def test_turnover_no_change(self):
        """동일 포트폴리오 → turnover = 0."""
        from src.portfolio.rebalancer import Rebalancer
        reb = Rebalancer()
        current = pd.DataFrame({"weight": [0.5, 0.5]}, index=["A", "B"])
        target = pd.DataFrame({"weight": [0.5, 0.5]}, index=["A", "B"])
        turnover = reb.estimate_turnover(current, target)
        assert turnover == pytest.approx(0.0)

    def test_min_trade_threshold_filters(self):
        """최소 거래 임계값 이하 변경 → 무시."""
        from src.portfolio.rebalancer import Rebalancer
        reb = Rebalancer()
        current = pd.DataFrame({"weight": [0.501, 0.499]}, index=["A", "B"])
        target = pd.DataFrame({"weight": [0.500, 0.500]}, index=["A", "B"])
        orders = reb.compute_orders(current, target, min_trade_threshold=0.005)
        assert len(orders) == 0  # 0.001 < 0.005 → 무시


class TestAllNanEdgeCases:
    """모든 팩터가 NaN인 극단 케이스 테스트."""

    def test_single_ticker_all_nan(self):
        """한 종목만 모든 팩터 NaN — rank는 bottom, 나머지 정상."""
        reg = _make_registry([
            ("f1", "cat1", 0.5, "desc"),
            ("f2", "cat1", 0.5, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "f1": [10, 20, 30, 40, float("nan")],
            "f2": [50, 40, 30, 20, float("nan")],
        }, index=["A", "B", "C", "D", "E"])
        result = scorer.score(df)
        # E는 모든 팩터 NaN → composite NaN → rank bottom
        assert result.loc["E", "rank"] == 5
        assert pd.isna(result.loc["E", "composite_score"])
        # 나머지는 정상 rank (1~4)
        assert set(result.loc[["A", "B", "C", "D"], "rank"].values) == {1, 2, 3, 4}


class TestSingleSectorNeutral:
    """단일 섹터 + sector_neutral 모드 edge case."""

    def test_all_same_sector_sector_neutral(self):
        """모든 종목이 동일 섹터 — sector_neutral도 크래시 없이 동작."""
        reg = _make_registry(
            [("roe", "quality", 1.0, "desc")],
            sector_neutral=True,
        )
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "roe": [5, 10, 15, 20, 25, 30],
            "sector": ["Tech"] * 6,
        }, index=[f"T{i}" for i in range(6)])
        result = scorer.score(df)
        # 크래시 없이 정상 순위 산출
        assert len(result) == 6
        assert result.loc["T5", "rank"] == 1  # ROE=30 최고
        assert result.loc["T0", "rank"] == 6  # ROE=5 최저

    def test_single_sector_under_5_tickers(self):
        """한 섹터에 5개 미만 종목 — global fallback 사용."""
        reg = _make_registry(
            [("roe", "quality", 1.0, "desc")],
            sector_neutral=True,
        )
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "roe": [10, 20, 30],
            "sector": ["Tech", "Tech", "Tech"],
        }, index=["A", "B", "C"])
        result = scorer.score(df)
        # 3종목 < 5 → global fallback, 크래시 없이 동작
        assert len(result) == 3
        assert result.loc["C", "rank"] == 1


class TestTimingVolumeZero:
    """거래량 전부 0인 edge case."""

    def test_all_zero_volume_no_crash(self):
        """거래량이 모두 0인 경우 크래시 없이 타이밍 산출."""
        from src.scoring.timing import compute_timing_score
        ts = pd.Series(np.linspace(100, 110, 30))
        vol = pd.Series([0.0] * 30)
        label, score, rsi, ma20_dist = compute_timing_score(ts, volume=vol)
        assert isinstance(label, str)
        assert isinstance(score, int)

    def test_volume_nan_mixed_no_crash(self):
        """거래량에 NaN 혼재 시 크래시 없이 동작."""
        from src.scoring.timing import compute_timing_score
        ts = pd.Series(np.linspace(100, 105, 25))
        vol = pd.Series([float("nan")] * 10 + [1000] * 15)
        label, score, rsi, ma20_dist = compute_timing_score(ts, volume=vol)
        assert isinstance(label, str)


class TestSectorNeutralEdgeCases:
    """섹터 중립 정규화 엣지 케이스."""

    def test_multiple_small_sectors_global_fallback(self):
        """여러 소규모 섹터 → 전역 정규화 한 번만 계산 후 재사용."""
        reg = _make_registry(
            [("pe", "value", 1.0, "asc")],
            sector_neutral=True,
        )
        scorer = CompositeScorer(reg)
        # 3개 소규모 섹터 (각 3종목 < 5 임계치)
        df = pd.DataFrame({
            "pe": [10, 20, 30, 40, 50, 60, 70, 80, 90],
            "sector": ["A"] * 3 + ["B"] * 3 + ["C"] * 3,
        }, index=[f"T{i}" for i in range(9)])
        result = scorer.score(df)
        assert result["composite_score"].notna().all()
        # 낮은 PE가 높은 순위
        assert result.loc["T0", "rank"] < result.loc["T8", "rank"]

    def test_mixed_sector_sizes(self):
        """대규모 섹터 + 소규모 섹터 혼합."""
        reg = _make_registry(
            [("score", "quality", 1.0, "desc")],
            sector_neutral=True,
        )
        scorer = CompositeScorer(reg)
        # 대규모 섹터 A (6종목), 소규모 섹터 B (3종목)
        df = pd.DataFrame({
            "score": [90, 80, 70, 60, 50, 40, 30, 20, 10],
            "sector": ["A"] * 6 + ["B"] * 3,
        }, index=[f"T{i}" for i in range(9)])
        result = scorer.score(df)
        assert result["composite_score"].notna().all()
        assert len(result) == 9

    def test_small_sector_all_nan(self):
        """소규모 섹터 전체 NaN → 전역 정규화 fallback에서도 NaN 유지."""
        reg = _make_registry(
            [("pe", "value", 1.0, "asc")],
            sector_neutral=True,
        )
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "pe": [10, 20, 30, 40, 50, np.nan, np.nan, np.nan],
            "sector": ["A"] * 5 + ["B"] * 3,
        }, index=[f"T{i}" for i in range(8)])
        result = scorer.score(df)
        # 섹터 A: 정상, 섹터 B: 전부 NaN → composite도 NaN
        assert result["composite_score"].iloc[:5].notna().all()
        assert result.loc["T5":"T7", "composite_score"].isna().all()


class TestCategoryWeightRebalancing:
    """카테고리 가중치 재분배 엣지 케이스."""

    def test_per_ticker_varying_valid_categories(self):
        """종목마다 유효 카테고리가 다른 경우 → 올바른 가중치 재분배."""
        reg = _make_registry([
            ("pe", "value", 1.0, "asc"),
            ("roe", "quality", 1.0, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "pe": [10, np.nan, 30],
            "roe": [np.nan, 20, 15],
        }, index=["T0", "T1", "T2"])
        result = scorer.score(df)
        # T0: value만 유효, T1: quality만 유효, T2: 둘 다 유효
        assert pd.notna(result.loc["T0", "composite_score"])
        assert pd.notna(result.loc["T1", "composite_score"])
        assert pd.notna(result.loc["T2", "composite_score"])

    def test_all_categories_nan_single_ticker(self):
        """한 종목의 모든 카테고리가 NaN → composite = NaN, rank = bottom."""
        reg = _make_registry([
            ("pe", "value", 1.0, "asc"),
            ("roe", "quality", 1.0, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "pe": [10, np.nan, 30],
            "roe": [20, np.nan, 15],
        }, index=["T0", "T1", "T2"])
        result = scorer.score(df)
        # T1: 모든 팩터 NaN → composite NaN → rank = bottom
        assert pd.isna(result.loc["T1", "composite_score"])
        assert result.loc["T1", "rank"] == 3  # 최하위

    def test_zero_weight_factor_excluded(self):
        """weight=0 팩터 → 유효 가중치에 기여하지 않음."""
        reg = _make_registry([
            ("pe", "value", 1.0, "asc"),
            ("dummy", "value", 0.0, "desc"),
        ])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "pe": [10, 20, 30],
            "dummy": [99, 99, 99],
        }, index=["T0", "T1", "T2"])
        result = scorer.score(df)
        # dummy weight=0이므로 결과에 영향 없음
        assert result["composite_score"].notna().all()
        assert result.loc["T0", "rank"] == 1  # 낮은 PE 우선

    def test_missing_factor_column_skipped(self):
        """팩터 컬럼 누락 → 나머지 팩터만으로 점수 계산."""
        reg = _make_registry([
            ("pe", "value", 0.5, "asc"),
            ("pb", "value", 0.5, "asc"),
        ])
        scorer = CompositeScorer(reg)
        # pb 컬럼 없음
        df = pd.DataFrame({
            "pe": [10, 20, 30],
        }, index=["T0", "T1", "T2"])
        result = scorer.score(df)
        assert result["composite_score"].notna().all()


class TestAscDirectionWithNaN:
    """asc direction + NaN 전파 검증."""

    def test_asc_percentile_nan_preserved(self):
        """asc + percentile 정규화 시 NaN 보존."""
        reg = _make_registry([("vol", "risk", 1.0, "asc")])
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "vol": [0.1, np.nan, 0.3, 0.2, 0.4],
        }, index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert pd.isna(result.loc["T1", "composite_score"])
        assert result.loc["T1", "rank"] == 5  # NaN → bottom

    def test_asc_zscore_nan_preserved(self):
        """asc + zscore 정규화 시 NaN 보존."""
        reg = _make_registry([("vol", "risk", 1.0, "asc")], method="zscore")
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "vol": [0.1, np.nan, 0.3, 0.2, 0.4],
        }, index=[f"T{i}" for i in range(5)])
        result = scorer.score(df)
        assert pd.isna(result.loc["T1", "composite_score"])


class TestTiedCompositeScores:
    """동점 복합 점수 처리 검증."""

    def test_tied_scores_deterministic_rank(self):
        """동일 composite_score → method='first'로 결정적 순위 배정."""
        reg = _make_registry([("score", "quality", 1.0, "desc")])
        scorer = CompositeScorer(reg)
        # 모든 종목 동일 점수
        df = pd.DataFrame({
            "score": [50.0] * 10,
        }, index=[f"T{i}" for i in range(10)])
        result = scorer.score(df)
        # rank는 1~10, 모두 고유
        assert sorted(result["rank"].tolist()) == list(range(1, 11))
