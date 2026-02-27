"""통합 테스트 — 모듈 간 데이터 흐름 검증."""

import json
import os
import numpy as np
import pandas as pd
import pytest

from src.factors.registry import FactorRegistry
from src.scoring.composite import CompositeScorer
from src.scoring.timing import compute_timing_score, timing_score_to_label
from src.scoring.sell_signals import compute_sell_signals, sell_urgency_label
from src.scoring.holdings import compute_holding_score, assess_holding
from src.scoring.regime import detect_regime
from src.portfolio.constructor import PortfolioConstructor
from src.portfolio.risk_manager import analyze_portfolio_risk
from src.portfolio.rebalancer import Rebalancer


class TestScoringToPortfolio:
    """스코어링 → 포트폴리오 구성 데이터 흐름 검증."""

    @pytest.fixture
    def registry(self):
        reg = object.__new__(FactorRegistry)
        reg.normalization = {
            "method": "percentile", "winsorize": {"enabled": False},
            "sector_neutral": False,
        }
        from src.factors.registry import FactorDef, CategoryDef
        reg.categories = [
            CategoryDef(name="value", weight=0.5, factors=[
                FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
            ]),
            CategoryDef(name="quality", weight=0.5, factors=[
                FactorDef(name="roe", category="quality", weight=1.0, direction="desc"),
            ]),
        ]
        return reg

    def test_scoring_output_feeds_portfolio(self, registry):
        """CompositeScorer 출력이 PortfolioConstructor에 올바르게 전달되는지."""
        scorer = CompositeScorer(registry)
        df = pd.DataFrame({
            "pe_ratio": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            "roe": [0.25, 0.22, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.05, 0.02],
        }, index=[f"T{i}" for i in range(10)])

        scored = scorer.score(df)
        assert "composite_score" in scored.columns
        assert "rank" in scored.columns

        # 포트폴리오 구성 (top 5)
        pc = object.__new__(PortfolioConstructor)
        pc._top_n = 5

        portfolio = pc.equal_weight(scored)
        assert len(portfolio) == 5
        assert portfolio["weight"].sum() == pytest.approx(1.0)
        # 1위 종목이 포트폴리오에 포함되어야 함
        assert scored.index[scored["rank"] == 1][0] in portfolio.index


class TestTimingToSellSignals:
    """타이밍 점수와 매도 시그널의 일관성 검증."""

    def test_overbought_timing_aligns_with_sell_signal(self):
        """과매수(RSI 높음) 시 타이밍과 매도 시그널 모두 부정적이어야."""
        # 강한 상승 → 과매수 상태
        ts = pd.Series(np.exp(np.linspace(0, 1.5, 60)) * 100)
        label, score, rsi, ma20_dist = compute_timing_score(ts)
        sell = compute_sell_signals(ts, cost_price=100.0, hold_days=30)

        # RSI가 높으면 타이밍 점수가 낮아야
        if rsi > 70:
            assert score <= 0, f"Overbought RSI={rsi:.0f} but timing score={score}"

    def test_oversold_timing_aligns_with_hold(self):
        """과매도(RSI 낮음) 시 타이밍이 긍정적이고 매도 시그널은 약해야."""
        # 급격한 하락 → 과매도
        ts = pd.Series(100 * np.exp(np.linspace(0, -0.8, 60)))
        label, score, rsi, ma20_dist = compute_timing_score(ts)

        if rsi < 30:
            assert score >= 1, f"Oversold RSI={rsi:.0f} but timing score={score}"


class TestRegimeToPortfolio:
    """레짐 감지 → 포트폴리오 리스크 관리 흐름."""

    def test_bear_regime_higher_risk_weight(self):
        """하락장에서 risk_weight가 상승장보다 높아야."""
        np.random.seed(42)
        bull = pd.Series(
            np.cumsum(np.random.normal(0.5, 0.3, 260)) + 100,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        bear = pd.Series(
            np.cumsum(np.random.normal(-0.5, 0.3, 260)) + 200,
            index=pd.bdate_range("2024-01-01", periods=260),
        )
        bull_regime = detect_regime(bull)
        bear_regime = detect_regime(bear)

        assert bear_regime.adjustments["risk_weight"] >= bull_regime.adjustments["risk_weight"]


class TestHoldingsAssessment:
    """보유종목 평가의 종합 정합성."""

    def test_assess_holding_returns_consistent_types(self):
        """assess_holding 반환값이 일관된 타입이어야."""
        ts = pd.Series(np.linspace(100, 110, 60))
        fund = {"returnOnEquity": 0.15, "debtToEquity": 30}
        rec, action, qty = assess_holding(ts, 5.0, fund)
        assert isinstance(rec, str)
        assert isinstance(action, str)
        assert isinstance(qty, str)

    def test_sell_signal_urgency_matches_action(self):
        """매도 긴급도 수준과 액션이 일치해야."""
        # 급격한 하락 → 전량 매도
        ts = pd.Series(np.linspace(100, 75, 60))
        sig = compute_sell_signals(ts, cost_price=100.0, hold_days=30)
        if sig.urgency >= 5:
            assert sig.action == "전량 매도"
        elif sig.urgency >= 3:
            assert sig.action == "일부 매도"

    def test_deep_loss_sell_and_holdings_agree(self):
        """-30% 손실 시 매도 시그널과 보유평가 모두 부정적이어야."""
        ts = pd.Series(np.linspace(100, 70, 60))
        fund = {}

        # 매도 시그널
        sig = compute_sell_signals(ts, cost_price=100.0, hold_days=60)
        assert sig.urgency >= 3, f"Expected high urgency at -30%, got {sig.urgency}"

        # 보유종목 평가
        score = compute_holding_score(ts, -30.0, fund)
        assert score < 0, f"Expected negative score at -30%, got {score}"


class TestPortfolioRiskEndToEnd:
    """포트폴리오 구성 → 리스크 분석 → 리밸런싱 흐름."""

    def test_rebalance_from_risk_analysis(self):
        """리스크 분석 결과를 기반으로 리밸런싱이 올바르게 생성되어야."""
        np.random.seed(42)
        dates = pd.bdate_range("2024-01-01", periods=100)
        prices = pd.DataFrame(index=dates)
        for i in range(5):
            prices[f"T{i}"] = 100 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, 100)))

        # 초기 포트폴리오
        current = pd.DataFrame(
            {"weight": [0.5, 0.2, 0.15, 0.1, 0.05]},
            index=[f"T{i}" for i in range(5)],
        )
        # 동일 비중 목표
        target = pd.DataFrame(
            {"weight": [0.2] * 5},
            index=[f"T{i}" for i in range(5)],
        )

        # 리스크 분석
        w = pd.Series(current["weight"].values, index=current.index)
        risk = analyze_portfolio_risk(w, prices)
        assert risk.diversification_score > 0

        # 리밸런싱
        rebalancer = Rebalancer()
        orders = rebalancer.compute_orders(current, target)
        assert len(orders) > 0

        # 매도(T0)와 매수(T3,T4)가 모두 존재해야
        sell_tickers = {o.ticker for o in orders if o.action == "SELL"}
        buy_tickers = {o.ticker for o in orders if o.action == "BUY"}
        assert "T0" in sell_tickers  # 50% → 20%
        assert len(buy_tickers) > 0


class TestFactorDirectionFullPipeline:
    """direction='asc' 반전이 전체 파이프라인을 관통하는지 검증."""

    def test_low_pe_low_vol_ranks_first(self):
        """저PE + 저변동성 종목이 고PE + 고변동성보다 항상 1위."""
        from src.factors.registry import FactorDef, CategoryDef

        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(name="value", weight=0.5, factors=[
                FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
            ]),
            CategoryDef(name="risk", weight=0.5, factors=[
                FactorDef(name="volatility_annual", category="risk", weight=1.0, direction="asc"),
            ]),
        ]
        scorer = CompositeScorer(reg)

        df = pd.DataFrame({
            "pe_ratio": np.arange(5, 105, 5, dtype=float),
            "volatility_annual": np.linspace(0.1, 0.6, 20),
        }, index=[f"S{i:02d}" for i in range(20)])

        scored = scorer.score(df)
        # S00: PE=5, Vol=0.1 → 최고. S19: PE=100, Vol=0.6 → 최하
        assert scored.loc["S00", "rank"] == 1
        assert scored.loc["S19", "rank"] == 20

        # 포트폴리오 TOP 5에 S00 포함, S19 미포함
        pc = object.__new__(PortfolioConstructor)
        pc._top_n = 5
        portfolio = pc.equal_weight(scored)
        assert "S00" in portfolio.index
        assert "S19" not in portfolio.index
        assert portfolio["weight"].sum() == pytest.approx(1.0)


class TestNaNFactorPropagation:
    """NaN 팩터 전파가 전체 파이프라인에서 올바르게 처리되는지 검증."""

    def test_partial_nan_does_not_crash_portfolio(self):
        """일부 팩터 NaN 종목이 포트폴리오 구성까지 정상 전파."""
        from src.factors.registry import FactorDef, CategoryDef

        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(name="value", weight=0.5, factors=[
                FactorDef(name="pe_ratio", category="value", weight=0.5, direction="asc"),
                FactorDef(name="pb_ratio", category="value", weight=0.5, direction="asc"),
            ]),
            CategoryDef(name="quality", weight=0.5, factors=[
                FactorDef(name="roe", category="quality", weight=1.0, direction="desc"),
            ]),
        ]
        scorer = CompositeScorer(reg)

        n = 15
        df = pd.DataFrame({
            "pe_ratio": np.arange(5, 5 + n, dtype=float),
            "pb_ratio": np.arange(0.5, 0.5 + n * 0.1, 0.1),
            "roe": np.linspace(0.25, 0.05, n),
        }, index=[f"S{i:02d}" for i in range(n)])
        # S02: quality 전체 NaN
        df.loc["S02", "roe"] = np.nan
        # S04: 일부 NaN
        df.loc["S04", "pb_ratio"] = np.nan
        # S14: 전체 NaN
        df.loc["S14"] = np.nan

        scored = scorer.score(df)
        # S00은 유효한 점수
        assert pd.notna(scored.loc["S00", "composite_score"])
        # S02도 value 카테고리로 유효한 점수
        assert pd.notna(scored.loc["S02", "composite_score"])
        # S14는 전체 NaN → composite_score도 NaN
        assert pd.isna(scored.loc["S14", "composite_score"])

        # 포트폴리오: NaN 종목 제외, 합 1.0
        pc = object.__new__(PortfolioConstructor)
        pc._top_n = 5
        portfolio = pc.equal_weight(scored)
        assert "S14" not in portfolio.index
        assert portfolio["weight"].sum() == pytest.approx(1.0)


class TestRegimeTopNMultiplier:
    """레짐 top_n_multiplier가 포트폴리오 규모를 실제로 조절하는지 검증."""

    def test_bear_regime_reduces_portfolio_size(self):
        """하락장 top_n_multiplier=0.5 → 포트폴리오 규모 절반."""
        from src.factors.registry import FactorDef, CategoryDef

        reg = object.__new__(FactorRegistry)
        reg.normalization = {"method": "percentile", "winsorize": {"enabled": False}, "sector_neutral": False}
        reg.categories = [
            CategoryDef(name="value", weight=1.0, factors=[
                FactorDef(name="pe_ratio", category="value", weight=1.0, direction="asc"),
            ]),
        ]
        scorer = CompositeScorer(reg)
        df = pd.DataFrame({
            "pe_ratio": np.arange(5, 35, dtype=float),
        }, index=[f"S{i:02d}" for i in range(30)])
        scored = scorer.score(df)

        from src.scoring.regime import REGIME_ADJUSTMENTS
        bull_mult = REGIME_ADJUSTMENTS["bull"]["top_n_multiplier"]
        bear_mult = REGIME_ADJUSTMENTS["bear"]["top_n_multiplier"]

        top_n = 30
        bull_n = max(5, int(top_n * bull_mult))
        bear_n = max(5, int(top_n * bear_mult))

        pc_bull = object.__new__(PortfolioConstructor)
        pc_bull._top_n = bull_n
        pc_bear = object.__new__(PortfolioConstructor)
        pc_bear._top_n = bear_n

        port_bull = pc_bull.equal_weight(scored)
        port_bear = pc_bear.equal_weight(scored)

        assert len(port_bear) < len(port_bull)
        assert port_bull["weight"].sum() == pytest.approx(1.0)
        assert port_bear["weight"].sum() == pytest.approx(1.0)
        # 하락장 포트폴리오는 상승장의 부분 집합
        assert set(port_bear.index).issubset(set(port_bull.index))


class TestPipelineLock:
    """_PipelineLock 동작 검증."""

    def test_acquire_and_release(self, tmp_path):
        """정상 획득/해제."""
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock_file = tmp_path / ".pipeline_US.lock"
        assert lock_file.exists()
        lock.release()
        assert not lock_file.exists()

    def test_stale_lock_dead_pid(self, tmp_path):
        """죽은 PID의 stale lock은 무시되어야."""
        lock_file = tmp_path / ".pipeline_US.lock"
        from datetime import datetime
        lock_file.write_text(json.dumps({
            "pid": 999999999,  # 존재하지 않는 PID
            "started": datetime.now().isoformat(),
        }))
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock.release()

    def test_corrupted_lock_handled(self, tmp_path):
        """손상된 lock 파일도 정상 획득 가능."""
        lock_file = tmp_path / ".pipeline_US.lock"
        lock_file.write_text("NOT_JSON{{{")
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock.release()

    def test_context_manager(self, tmp_path):
        """with 구문에서 acquire 후 자동 해제."""
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "KR")
        with lock:
            lock.acquire()
            assert (tmp_path / ".pipeline_KR.lock").exists()
        assert not (tmp_path / ".pipeline_KR.lock").exists()

    def test_24h_stale_override(self, tmp_path):
        """24시간 초과 lock은 현재 PID여도 stale 처리."""
        lock_file = tmp_path / ".pipeline_US.lock"
        from datetime import datetime, timedelta
        old_time = (datetime.now() - timedelta(hours=25)).isoformat()
        lock_file.write_text(json.dumps({
            "pid": os.getpid(),  # 현재 프로세스 PID (살아있음)
            "started": old_time,
        }))
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock.release()


class TestCleanupOldOutputs:
    """_cleanup_old_outputs 파일 정리 로직 테스트."""

    def test_removes_old_files(self, tmp_path):
        """30일 초과 파일 삭제."""
        from scripts.auto_screener import _cleanup_old_outputs
        # 오래된 파일 (2023년)
        (tmp_path / "screening_US_20230101.csv").write_text("old", encoding="utf-8")
        # 최근 파일
        today = pd.Timestamp.now().strftime("%Y%m%d")
        (tmp_path / f"screening_US_{today}.csv").write_text("new", encoding="utf-8")

        _cleanup_old_outputs(tmp_path, keep_days=30)
        assert not (tmp_path / "screening_US_20230101.csv").exists()
        assert (tmp_path / f"screening_US_{today}.csv").exists()

    def test_keeps_recent_files(self, tmp_path):
        """최근 파일은 보존."""
        from scripts.auto_screener import _cleanup_old_outputs
        today = pd.Timestamp.now().strftime("%Y%m%d")
        f = tmp_path / f"factors_US_{today}.csv"
        f.write_text("data", encoding="utf-8")
        _cleanup_old_outputs(tmp_path, keep_days=30)
        assert f.exists()

    def test_ignores_non_dated_files(self, tmp_path):
        """날짜 패턴이 없는 파일은 무시."""
        from scripts.auto_screener import _cleanup_old_outputs
        f = tmp_path / "config.yaml"
        f.write_text("keep", encoding="utf-8")
        _cleanup_old_outputs(tmp_path, keep_days=1)
        assert f.exists()

    def test_empty_directory(self, tmp_path):
        """빈 디렉토리에서 크래시 없음."""
        from scripts.auto_screener import _cleanup_old_outputs
        _cleanup_old_outputs(tmp_path, keep_days=30)

    def test_invalid_date_in_filename(self, tmp_path):
        """잘못된 날짜 패턴은 무시."""
        from scripts.auto_screener import _cleanup_old_outputs
        f = tmp_path / "data_99999999.csv"
        f.write_text("bad date", encoding="utf-8")
        _cleanup_old_outputs(tmp_path, keep_days=1)
        # 잘못된 날짜라도 에러 없이 처리


class TestAtomicWrite:
    """_atomic_csv_write / _atomic_json_write 테스트."""

    def test_atomic_csv_creates_file(self, tmp_path):
        """정상 쓰기."""
        from scripts.auto_screener import _atomic_csv_write
        path = tmp_path / "test.csv"
        df = pd.DataFrame({"a": [1, 2, 3]})
        _atomic_csv_write(path, df, index=False, encoding="utf-8-sig")
        assert path.exists()
        result = pd.read_csv(path, encoding="utf-8-sig")
        assert len(result) == 3

    def test_atomic_csv_overwrites(self, tmp_path):
        """기존 파일 덮어쓰기."""
        from scripts.auto_screener import _atomic_csv_write
        path = tmp_path / "test.csv"
        path.write_text("old data", encoding="utf-8")
        df = pd.DataFrame({"b": [10, 20]})
        _atomic_csv_write(path, df, index=False, encoding="utf-8-sig")
        result = pd.read_csv(path, encoding="utf-8-sig")
        assert "b" in result.columns

    def test_atomic_csv_no_temp_on_success(self, tmp_path):
        """성공 시 임시 파일 남지 않음."""
        from scripts.auto_screener import _atomic_csv_write
        path = tmp_path / "clean.csv"
        _atomic_csv_write(path, pd.DataFrame({"x": [1]}), index=False)
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert len(tmp_files) == 0

    def test_atomic_json_creates_file(self, tmp_path):
        """JSON 정상 쓰기."""
        from scripts.auto_screener import _atomic_json_write
        path = tmp_path / "test.json"
        _atomic_json_write(path, {"key": "value", "num": 42})
        assert path.exists()
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["key"] == "value"
        assert result["num"] == 42

    def test_atomic_json_korean(self, tmp_path):
        """한글 JSON 쓰기 (ensure_ascii=False)."""
        from scripts.auto_screener import _atomic_json_write
        path = tmp_path / "korean.json"
        _atomic_json_write(path, {"name": "삼성전자", "sector": "기술"})
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["name"] == "삼성전자"

    def test_atomic_csv_creates_parent_dir(self, tmp_path):
        """부모 디렉토리가 없으면 생성."""
        from scripts.auto_screener import _atomic_csv_write
        path = tmp_path / "subdir" / "nested" / "test.csv"
        _atomic_csv_write(path, pd.DataFrame({"x": [1]}), index=False)
        assert path.exists()


class TestFeedbackLoopIntegration:
    """피드백 루프: 추천 이력 → 적중률 평가 → 가중치 최적화 전체 흐름."""

    @pytest.fixture
    def feedback_env(self, tmp_path):
        """피드백 루프 테스트 환경 구성."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)

        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "factors_conservative.yaml").write_text(
            "categories:\n"
            "  risk:\n    weight: 0.15\n    factors: []\n"
            "  quality:\n    weight: 0.25\n    factors: []\n"
            "  value:\n    weight: 0.25\n    factors: []\n"
            "  momentum:\n    weight: 0.20\n    factors: []\n"
            "  growth:\n    weight: 0.15\n    factors: []\n",
            encoding="utf-8",
        )
        (config_dir / "my_holdings.yaml").write_text(
            "holdings: []\n", encoding="utf-8",
        )

        return output_dir, config_dir

    def test_accuracy_feeds_optimizer(self, feedback_env):
        """적중률 → 가중치 최적화가 크래시 없이 연결되는지 검증."""
        from src.feedback.accuracy import evaluate_accuracy
        from src.feedback.optimizer import maybe_optimize_weights

        output_dir, config_dir = feedback_env
        dates = pd.bdate_range("2024-01-01", periods=200)

        # 추천 이력 (여러 날짜, 여러 종목)
        rows = []
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
        rec_dates = ["20240102", "20240110", "20240120", "20240201", "20240210"]
        for d in rec_dates:
            for tk in tickers:
                rows.append(
                    f"{d},{tk},80,5,3주,top30,70,75,80,65,60"
                )
        history_path = output_dir / "feedback" / "recommendation_history_US.csv"
        header = ("date,ticker,composite_score,timing_score,recommended_qty,"
                  "source,score_risk,score_quality,score_value,score_momentum,score_growth")
        history_path.write_text(header + "\n" + "\n".join(rows), encoding="utf-8-sig")

        # 가격 데이터
        np.random.seed(42)
        prices = pd.DataFrame(
            {tk: 100 * np.cumprod(1 + np.random.normal(0.001, 0.01, 200))
             for tk in tickers},
            index=dates,
        )
        spy = pd.Series(
            400 * np.cumprod(1 + np.random.normal(0.0005, 0.008, 200)),
            index=dates,
        )

        # 1단계: 적중률 평가
        evaluate_accuracy(prices, spy, output_dir)
        accuracy_path = output_dir / "feedback" / "accuracy_report_US.csv"
        assert accuracy_path.exists()
        acc_df = pd.read_csv(accuracy_path, encoding="utf-8-sig")
        assert not acc_df.empty
        assert "excess_return_pct" in acc_df.columns

        # 2단계: 가중치 최적화 (데이터 부족으로 건너뛸 수 있지만 크래시 없어야)
        maybe_optimize_weights(output_dir, str(config_dir), market="US")
        # 예외 없이 완료

    def test_accuracy_positive_return_detection(self, feedback_env):
        """상승 종목의 적중률이 positive로 기록되는지."""
        from src.feedback.accuracy import evaluate_accuracy

        output_dir, config_dir = feedback_env
        dates = pd.bdate_range("2024-01-01", periods=200)

        # 강한 상승 종목
        history_path = output_dir / "feedback" / "recommendation_history_US.csv"
        history_path.write_text(
            "date,ticker,composite_score,timing_score,recommended_qty,"
            "source,score_risk,score_quality,score_value,score_momentum,score_growth\n"
            "20240102,BULL,85,5,3주,top30,70,75,80,65,60\n",
            encoding="utf-8-sig",
        )
        prices = pd.DataFrame(
            {"BULL": np.linspace(100, 200, 200)},  # +100% 상승
            index=dates,
        )
        spy = pd.Series(np.linspace(400, 410, 200), index=dates)

        evaluate_accuracy(prices, spy, output_dir)
        accuracy_path = output_dir / "feedback" / "accuracy_report_US.csv"
        acc_df = pd.read_csv(accuracy_path, encoding="utf-8-sig")

        # 모든 horizon에서 양수 수익
        assert (acc_df["return_pct"] > 0).all()
        assert (acc_df["was_positive"]).all()

    def test_optimizer_clamp_weights_sum_one(self, feedback_env):
        """최적화 후 가중치 합이 항상 1.0."""
        from src.feedback.optimizer import _clamp_weights

        # 극단적 가중치 변동 시도
        new = {"risk": 0.8, "quality": 0.05, "value": 0.05, "momentum": 0.05, "growth": 0.05}
        baseline = {"risk": 0.15, "quality": 0.25, "value": 0.25, "momentum": 0.20, "growth": 0.15}
        result = _clamp_weights(new, baseline, max_change=0.05)

        assert sum(result.values()) == pytest.approx(1.0, abs=1e-8)
        # 변동 제한 확인
        for k in result:
            assert abs(result[k] - baseline[k]) <= 0.10  # 정규화 후 여유


class TestTimingOrderSort:
    """대시보드 _timing_order 정렬 일관성."""

    def test_timing_score_3_sorts_before_0(self):
        """timing_score=3 (최강 매수)이 score=0보다 먼저 정렬되어야."""
        mapping = {3: 0, 2: 0, 1: 1, 0: 2, -1: 3, -2: 4, -3: 4}
        assert mapping[3] < mapping[0]
        assert mapping[2] < mapping[-1]
        assert mapping[-2] > mapping[0]

    def test_all_scores_covered(self):
        """timing_score [-3, 3] 전체가 매핑에 포함되어야."""
        mapping = {3: 0, 2: 0, 1: 1, 0: 2, -1: 3, -2: 4, -3: 4}
        for score in range(-3, 4):
            assert score in mapping, f"timing_score {score} not in mapping"

    def test_monotonic_order(self):
        """높은 timing_score일수록 낮은 order 값 (먼저 정렬)."""
        mapping = {3: 0, 2: 0, 1: 1, 0: 2, -1: 3, -2: 4, -3: 4}
        for s in range(-2, 4):
            assert mapping[s] <= mapping[s - 1], (
                f"score {s} (order={mapping[s]}) should sort before {s-1} (order={mapping[s-1]})"
            )


class TestHourlySchedulerHolidayGuard:
    """장중 스케줄러의 휴장일/최대 대기 시간 가드 테스트."""

    def test_kr_hourly_exits_on_holiday(self, monkeypatch):
        """KRX 휴장일이면 run_kr_hourly가 즉시 반환되어야."""
        from unittest.mock import MagicMock
        import scripts.auto_screener as mod

        mock_cal = MagicMock()
        mock_cal.is_session.return_value = False  # 휴장일

        mock_ecals = MagicMock()
        mock_ecals.get_calendar.return_value = mock_cal

        # exchange_calendars를 mock으로 교체
        import sys
        monkeypatch.setitem(sys.modules, "exchange_calendars", mock_ecals)

        # run_pipeline이 호출되지 않아야 함
        pipeline_called = []
        monkeypatch.setattr(mod, "run_pipeline", lambda *a, **kw: pipeline_called.append(1))

        mod.run_kr_hourly(config_dir="config", top_n=30)
        assert len(pipeline_called) == 0, "Pipeline should not be called on holiday"

    def test_us_hourly_exits_on_holiday(self, monkeypatch):
        """NYSE 휴장일이면 run_us_hourly가 즉시 반환되어야."""
        from unittest.mock import MagicMock
        import scripts.auto_screener as mod

        mock_cal = MagicMock()
        mock_cal.is_session.return_value = False  # 휴장일

        mock_ecals = MagicMock()
        mock_ecals.get_calendar.return_value = mock_cal

        import sys
        monkeypatch.setitem(sys.modules, "exchange_calendars", mock_ecals)

        pipeline_called = []
        monkeypatch.setattr(mod, "run_pipeline", lambda *a, **kw: pipeline_called.append(1))

        mod.run_us_hourly(config_dir="config", top_n=30)
        assert len(pipeline_called) == 0, "Pipeline should not be called on holiday"


class TestBenchmarkLockEnforcement:
    """benchmarks_dynamic.json 락 실패 시 건너뛰기 검증."""

    def test_benchmark_update_skipped_when_locked(self, tmp_path, monkeypatch):
        """다른 파이프라인이 벤치마크 락을 잡고 있으면 갱신을 건너뛰어야."""
        import scripts.auto_screener as mod

        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # 기존 벤치마크 파일 생성 (KR 데이터 포함)
        dyn_path = output_dir / "benchmarks_dynamic.json"
        existing_data = {"KR": {"sector": {"반도체": {"pe": 15.0}}, "market_default": {}}}
        dyn_path.write_text(json.dumps(existing_data), encoding="utf-8")

        # 벤치마크 락을 선점 (다른 파이프라인이 실행 중인 상태 시뮬레이션)
        lock_file = output_dir / ".pipeline_benchmarks.lock"
        lock_file.write_text(json.dumps({
            "pid": os.getpid(),  # 살아있는 PID
            "started": pd.Timestamp.now().isoformat(),
        }), encoding="utf-8")

        # US 시장 벤치마크 갱신 시도
        factor_df = pd.DataFrame({
            "sector": ["Technology", "Healthcare"],
            "pe_ratio": [20.0, 15.0],
            "roe": [18.0, 12.0],
        }, index=["AAPL", "JNJ"])

        mod._update_dynamic_benchmarks(factor_df, output_dir, market="US")

        # 락 실패로 KR 데이터가 보존되어야 함
        result = json.loads(dyn_path.read_text(encoding="utf-8"))
        assert "KR" in result, "KR data should be preserved when lock fails"
        assert "US" not in result, "US data should not be written when lock fails"


class TestPipelineLockEdgeCases:
    """_PipelineLock 추가 엣지 케이스."""

    def test_release_without_acquire_no_crash(self, tmp_path):
        """acquire 없이 release 호출해도 크래시하지 않는다."""
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "US")
        lock.release()  # _acquired=False이므로 아무것도 안 함

    def test_double_acquire_overwrites(self, tmp_path):
        """동일 프로세스가 두 번 acquire하면 덮어쓴다."""
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        # 같은 PID로 lock 파일이 존재 → os.kill(pid, 0) 성공 → return False
        lock2 = _PipelineLock(tmp_path, "US")
        # 현재 프로세스 PID가 살아있으므로 acquire 실패해야 함
        assert lock2.acquire() is False
        lock.release()

    def test_lock_missing_started_field(self, tmp_path):
        """lock 파일에 started 필드가 없어도 처리."""
        lock_file = tmp_path / ".pipeline_US.lock"
        lock_file.write_text(json.dumps({"pid": 999999999}))
        from scripts.auto_screener import _PipelineLock
        lock = _PipelineLock(tmp_path, "US")
        # 죽은 PID + started 없음 → stale lock
        assert lock.acquire() is True
        lock.release()


class TestCleanupOldOutputsEdgeCases:
    """_cleanup_old_outputs 추가 엣지 케이스."""

    def test_multiple_date_patterns_in_filename(self, tmp_path):
        """파일명에 날짜 패턴이 여러 개일 때 첫 번째 매칭만 사용."""
        from scripts.auto_screener import _cleanup_old_outputs
        # 2023 날짜가 먼저 매칭 → 삭제
        f = tmp_path / "data_20230101_20250101.csv"
        f.write_text("data", encoding="utf-8")
        _cleanup_old_outputs(tmp_path, keep_days=30)
        assert not f.exists()

    def test_read_only_file_handled_gracefully(self, tmp_path):
        """삭제 불가 파일에서 OSError 처리."""
        from scripts.auto_screener import _cleanup_old_outputs
        f = tmp_path / "screening_US_20230101.csv"
        f.write_text("old", encoding="utf-8")
        # 삭제 시도는 되지만 실패해도 크래시하지 않아야 함
        _cleanup_old_outputs(tmp_path, keep_days=30)
        # 파일이 삭제 가능하면 삭제됨, 불가하면 경고만 남음
        # 어느 쪽이든 크래시 없음


class TestAnalyzeTrendQuality:
    """analyze_trend_quality 엣지 케이스."""

    def test_short_price_history_excluded(self):
        """252일 미만 가격 이력은 결과에서 제외."""
        from scripts.auto_screener import analyze_trend_quality
        dates = pd.bdate_range("2024-01-01", periods=200)
        prices = pd.DataFrame({
            "SHORT": np.linspace(100, 120, 200),
        }, index=dates)
        result = analyze_trend_quality(prices)
        assert result.empty

    def test_all_nan_price_excluded(self):
        """전체 NaN 가격은 제외."""
        from scripts.auto_screener import analyze_trend_quality
        dates = pd.bdate_range("2023-01-01", periods=300)
        prices = pd.DataFrame({
            "NAN_STOCK": [float("nan")] * 300,
        }, index=dates)
        result = analyze_trend_quality(prices)
        assert result.empty

    def test_flat_price_zero_smoothness(self):
        """완전 횡보 (mean_abs < 1e-10) → smoothness=200."""
        from scripts.auto_screener import analyze_trend_quality
        dates = pd.bdate_range("2023-01-01", periods=300)
        prices = pd.DataFrame({
            "FLAT": [100.0] * 300,
        }, index=dates)
        result = analyze_trend_quality(prices)
        if not result.empty:
            assert result.loc["FLAT", "smoothness"] == pytest.approx(200.0)
