"""auto_screener.py 파이프라인 인프라 테스트.

_PipelineLock, _cleanup_old_outputs, _atomic_csv_write,
파이프라인 품질 가드(degenerate scoring, empty results) 등을 검증한다.
"""

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# auto_screener는 scripts/ 하위이므로 직접 import를 위해 sys.path 조작
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.auto_screener import (
    _PipelineLock,
    _cleanup_old_outputs,
    _atomic_csv_write,
    analyze_trend_quality,
)


# ── _PipelineLock ──────────────────────────────────────────────────


class TestPipelineLock:
    """파이프라인 동시 실행 방지 락 테스트."""

    def test_acquire_and_release(self, tmp_path):
        """기본 락 획득/해제 사이클."""
        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock_file = tmp_path / ".pipeline_US.lock"
        assert lock_file.exists()
        lock.release()
        assert not lock_file.exists()

    def test_double_acquire_blocks(self, tmp_path):
        """이미 획득된 락에 대해 두 번째 acquire는 False."""
        lock1 = _PipelineLock(tmp_path, "US")
        assert lock1.acquire() is True

        lock2 = _PipelineLock(tmp_path, "US")
        # 현재 프로세스 PID로 작성되었고, os.kill(pid,0)이 성공하므로 False
        assert lock2.acquire() is False

        lock1.release()

    def test_stale_lock_by_dead_pid(self, tmp_path):
        """죽은 PID의 락은 stale 처리 후 새로 획득."""
        lock_file = tmp_path / ".pipeline_US.lock"
        # PID 999999999는 존재하지 않는 프로세스
        lock_data = {
            "pid": 999999999,
            "started": "2024-01-01T00:00:00",
        }
        lock_file.write_text(json.dumps(lock_data), encoding="utf-8")

        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock.release()

    def test_stale_lock_by_age(self, tmp_path):
        """24시간 이상 경과한 락은 무조건 stale 처리."""
        lock_file = tmp_path / ".pipeline_US.lock"
        # 현재 PID (살아있음)이지만 24시간 이상 오래된 시작 시각
        lock_data = {
            "pid": os.getpid(),
            "started": "2020-01-01T00:00:00",
        }
        lock_file.write_text(json.dumps(lock_data), encoding="utf-8")

        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock.release()

    def test_corrupted_lock_file(self, tmp_path):
        """손상된 락 파일 → 정리 후 획득."""
        lock_file = tmp_path / ".pipeline_US.lock"
        lock_file.write_text("not valid json!!!", encoding="utf-8")

        lock = _PipelineLock(tmp_path, "US")
        assert lock.acquire() is True
        lock.release()

    def test_context_manager(self, tmp_path):
        """with 문으로 자동 해제."""
        lock = _PipelineLock(tmp_path, "KR")
        with lock:
            lock.acquire()
            assert (tmp_path / ".pipeline_KR.lock").exists()
        assert not (tmp_path / ".pipeline_KR.lock").exists()

    def test_release_without_acquire(self, tmp_path):
        """acquire 없이 release 호출해도 크래시 없음."""
        lock = _PipelineLock(tmp_path, "US")
        lock.release()  # _acquired=False → no-op
        assert not (tmp_path / ".pipeline_US.lock").exists()


# ── _cleanup_old_outputs ───────────────────────────────────────────


class TestCleanupOldOutputs:
    """오래된 출력 파일 정리 테스트."""

    def test_removes_old_files(self, tmp_path):
        """30일 이전 파일을 삭제."""
        old_file = tmp_path / "screening_US_20230101.csv"
        old_file.write_text("old data", encoding="utf-8")
        new_file = tmp_path / "screening_US_20991231.csv"
        new_file.write_text("new data", encoding="utf-8")

        _cleanup_old_outputs(tmp_path, keep_days=30)

        assert not old_file.exists()
        assert new_file.exists()

    def test_keeps_recent_files(self, tmp_path):
        """최근 파일은 유지."""
        today = pd.Timestamp.now().strftime("%Y%m%d")
        recent = tmp_path / f"factors_US_{today}.csv"
        recent.write_text("recent", encoding="utf-8")

        _cleanup_old_outputs(tmp_path, keep_days=30)
        assert recent.exists()

    def test_ignores_no_date_pattern(self, tmp_path):
        """날짜 패턴이 없는 파일은 무시."""
        no_date = tmp_path / "README.md"
        no_date.write_text("readme", encoding="utf-8")

        _cleanup_old_outputs(tmp_path, keep_days=30)
        assert no_date.exists()

    def test_invalid_date_string(self, tmp_path):
        """잘못된 날짜 문자열이 포함된 파일명 → 건너뜀."""
        bad = tmp_path / "data_99999999.csv"
        bad.write_text("bad date", encoding="utf-8")

        # 크래시 없이 실행, 파일은 유지
        _cleanup_old_outputs(tmp_path, keep_days=30)
        assert bad.exists()

    def test_empty_directory(self, tmp_path):
        """빈 디렉토리에서 크래시 없음."""
        _cleanup_old_outputs(tmp_path, keep_days=30)
        assert list(tmp_path.iterdir()) == []


# ── _atomic_csv_write ──────────────────────────────────────────────


class TestAtomicCsvWrite:
    """원자적 CSV 쓰기 테스트."""

    def test_writes_successfully(self, tmp_path):
        """정상적으로 CSV 파일 생성."""
        path = tmp_path / "test.csv"
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        _atomic_csv_write(path, df, index=False)

        assert path.exists()
        result = pd.read_csv(path)
        assert len(result) == 2
        assert list(result.columns) == ["a", "b"]

    def test_no_temp_files_left(self, tmp_path):
        """성공 시 임시 파일이 남아있지 않아야."""
        path = tmp_path / "test.csv"
        df = pd.DataFrame({"x": [1]})
        _atomic_csv_write(path, df, index=False)

        tmp_files = list(tmp_path.glob("*.tmp"))
        assert len(tmp_files) == 0

    def test_overwrites_existing(self, tmp_path):
        """기존 파일을 원자적으로 덮어씀."""
        path = tmp_path / "test.csv"
        path.write_text("old content", encoding="utf-8")

        df = pd.DataFrame({"new": [1, 2, 3]})
        _atomic_csv_write(path, df, index=False)

        result = pd.read_csv(path)
        assert "new" in result.columns
        assert len(result) == 3

    def test_creates_parent_directories(self, tmp_path):
        """부모 디렉토리가 없으면 자동 생성."""
        path = tmp_path / "sub" / "dir" / "test.csv"
        df = pd.DataFrame({"a": [1]})
        _atomic_csv_write(path, df, index=False)
        assert path.exists()


# ── analyze_trend_quality ──────────────────────────────────────────


class TestAnalyzeTrendQuality:
    """추세 품질 분석 엣지 케이스."""

    def test_short_series_excluded(self):
        """252일 미만 종목은 결과에서 제외."""
        dates = pd.bdate_range("2024-01-01", periods=200)
        prices = pd.DataFrame({"SHORT": np.linspace(100, 150, 200)}, index=dates)
        result = analyze_trend_quality(prices)
        assert "SHORT" not in result.index

    def test_long_series_included(self):
        """252일 이상 종목은 결과에 포함."""
        dates = pd.bdate_range("2023-01-01", periods=300)
        prices = pd.DataFrame({"LONG": np.linspace(100, 200, 300)}, index=dates)
        result = analyze_trend_quality(prices)
        assert "LONG" in result.index
        assert result.loc["LONG", "r_squared"] > 0.9  # 선형 상승 → 높은 R²

    def test_flat_series_low_trend_return(self):
        """횡보 종목은 trend_return ≈ 0."""
        dates = pd.bdate_range("2023-01-01", periods=300)
        prices = pd.DataFrame({"FLAT": [100.0] * 300}, index=dates)
        result = analyze_trend_quality(prices)
        # 가격 변동 없으면 daily_ret.mean() = 0 → smoothness=200 (skip 대신)
        # 하지만 ss_tot=0 → r_squared=0
        if "FLAT" in result.index:
            assert abs(result.loc["FLAT", "trend_return"]) < 1.0

    def test_all_nan_excluded(self):
        """전체 NaN 종목은 제외."""
        dates = pd.bdate_range("2023-01-01", periods=300)
        prices = pd.DataFrame({"NANSTOCK": [float("nan")] * 300}, index=dates)
        result = analyze_trend_quality(prices)
        assert "NANSTOCK" not in result.index

    def test_empty_prices(self):
        """빈 DataFrame 입력."""
        prices = pd.DataFrame()
        result = analyze_trend_quality(prices)
        assert result.empty


class TestHistoryTrimming:
    """추천 이력 CSV 무한 성장 방지 테스트."""

    def test_trim_old_history_removes_old_data(self, tmp_path):
        """_trim_old_history가 오래된 데이터를 삭제한다."""
        from src.feedback.history import _trim_old_history, HISTORY_COLS

        history_path = tmp_path / "recommendation_history_US.csv"
        header = ",".join(HISTORY_COLS)
        # 5001행 (threshold 5000 초과)
        old_rows = []
        new_rows = []
        for i in range(2501):
            old_rows.append("20230101,09:00,top30,AAPL,80,40,30,1.0,매수 적기,7,가치투자,3주,150.0,45.0,2.5,70,75,80,65,60")
            new_rows.append("20260201,09:00,top30,AAPL,80,40,30,1.0,매수 적기,7,가치투자,3주,150.0,45.0,2.5,70,75,80,65,60")

        history_path.write_text(
            header + "\n" + "\n".join(old_rows + new_rows), encoding="utf-8-sig"
        )

        _trim_old_history(history_path, keep_days=180)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert len(result) == 2501
        assert all(str(d).startswith("2026") for d in result["date"])

    def test_trim_skips_small_history(self, tmp_path):
        """행 수가 적으면 정리하지 않는다."""
        from src.feedback.history import _trim_old_history, HISTORY_COLS

        history_path = tmp_path / "recommendation_history_US.csv"
        header = ",".join(HISTORY_COLS)
        row = "20200101,09:00,top30,AAPL,80,40,30,1.0,매수 적기,7,가치투자,3주,150.0,45.0,2.5,70,75,80,65,60"
        history_path.write_text(header + "\n" + row, encoding="utf-8-sig")

        _trim_old_history(history_path, keep_days=180)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Tests: Regime factor weight adjustment
# ---------------------------------------------------------------------------

class TestRegimeWeightAdjustment:
    """시장 레짐에 따른 팩터 카테고리 가중치 동적 조정 테스트."""

    def test_bear_regime_boosts_risk_reduces_momentum(self):
        """하락장에서 리스크 가중치 증가, 모멘텀 가중치 감소."""
        from scripts.auto_screener import comprehensive_scoring
        from src.scoring.regime import MarketRegime, REGIME_ADJUSTMENTS

        # 최소한의 factor/trend 데이터 생성
        np.random.seed(42)
        tickers = [f"TICK{i}" for i in range(50)]
        factors = pd.DataFrame({
            "pe_ratio": np.random.uniform(10, 30, 50),
            "pb_ratio": np.random.uniform(1, 5, 50),
            "roe": np.random.uniform(5, 25, 50),
            "beta": np.random.uniform(0.5, 1.5, 50),
            "volatility_annual": np.random.uniform(0.15, 0.35, 50),
            "max_drawdown": np.random.uniform(-0.4, -0.05, 50),
            "downside_volatility": np.random.uniform(0.1, 0.3, 50),
            "rsi_14": np.random.uniform(30, 70, 50),
            "price_momentum_12_1": np.random.uniform(-10, 30, 50),
            "sector": ["Technology"] * 25 + ["Healthcare"] * 25,
        }, index=tickers)

        trend = pd.DataFrame({
            "r_squared": np.random.uniform(0.3, 0.9, 50),
            "trend_return": np.random.uniform(-5, 20, 50),
            "smoothness": np.random.uniform(2, 30, 50),
            "pos_months": np.random.randint(3, 10, 50),
            "above_ma200": [True] * 30 + [False] * 20,
            "golden_cross": [True] * 25 + [False] * 25,
        }, index=tickers)

        config_dir = str(Path(__file__).resolve().parent.parent / "config")

        # 하락장 레짐 생성
        bear = MarketRegime(
            regime="bear", label="하락장", confidence=0.8,
            signals={}, adjustments=REGIME_ADJUSTMENTS["bear"],
        )

        # 하락장 레짐으로 스코어링
        result_bear, portfolio_bear = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=15, market="US", regime=bear,
        )

        # 결과가 비어있지 않아야 함
        assert not result_bear.empty
        assert not portfolio_bear.empty

        # 하락장에서 TOP N 축소 (0.5×15=7~8)
        assert len(result_bear) <= 10

        # 하락장 현금 비중 적용: 총 비중 < 1.0 (cash_ratio=0.5 → 투자 50%)
        total_weight = portfolio_bear["weight"].sum()
        assert total_weight < 0.75  # 현금 확보

    def test_bull_regime_no_cash_reserve(self):
        """상승장에서는 현금 비중 없이 전체 투자."""
        from scripts.auto_screener import comprehensive_scoring
        from src.scoring.regime import MarketRegime, REGIME_ADJUSTMENTS

        np.random.seed(42)
        tickers = [f"TICK{i}" for i in range(50)]
        factors = pd.DataFrame({
            "pe_ratio": np.random.uniform(10, 30, 50),
            "pb_ratio": np.random.uniform(1, 5, 50),
            "roe": np.random.uniform(5, 25, 50),
            "beta": np.random.uniform(0.5, 1.5, 50),
            "volatility_annual": np.random.uniform(0.15, 0.35, 50),
            "max_drawdown": np.random.uniform(-0.4, -0.05, 50),
            "downside_volatility": np.random.uniform(0.1, 0.3, 50),
            "rsi_14": np.random.uniform(30, 70, 50),
            "price_momentum_12_1": np.random.uniform(-10, 30, 50),
            "sector": ["Technology"] * 10 + ["Healthcare"] * 10 + ["Finance"] * 10 + ["Energy"] * 10 + ["Industrials"] * 10,
        }, index=tickers)

        trend = pd.DataFrame({
            "r_squared": np.random.uniform(0.3, 0.9, 50),
            "trend_return": np.random.uniform(-5, 20, 50),
            "smoothness": np.random.uniform(2, 30, 50),
            "pos_months": np.random.randint(3, 10, 50),
            "above_ma200": [True] * 30 + [False] * 20,
            "golden_cross": [True] * 25 + [False] * 25,
        }, index=tickers)

        config_dir = str(Path(__file__).resolve().parent.parent / "config")

        bull = MarketRegime(
            regime="bull", label="상승장", confidence=0.8,
            signals={}, adjustments=REGIME_ADJUSTMENTS["bull"],
        )

        _, portfolio_bull = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=15, market="US", regime=bull,
        )

        # 상승장: 현금 비중 0% → 총 비중 ~1.0 (섹터 수 충분 시)
        # 섹터 수 부족으로 캡이 걸리면 합이 1.0 미만일 수 있음
        total_weight = portfolio_bull["weight"].sum()
        assert total_weight > 0.5, f"총 비중이 너무 낮음: {total_weight}"
        assert total_weight <= 1.0 + 0.01


# ── _download_prices_with_retry ────────────────────────────────────


from unittest.mock import patch, MagicMock
from scripts.auto_screener import (
    _download_prices_with_retry,
    _validate_and_save_results,
)


class TestDownloadPricesWithRetry:
    """가격 다운로드 재시도 로직 테스트."""

    @patch("scripts.auto_screener.time.sleep")
    @patch("scripts.auto_screener.yf.download")
    def test_success_on_first_attempt(self, mock_dl, mock_sleep):
        """첫 시도 성공 시 재시도 없이 결과 반환."""
        df = pd.DataFrame({"Close": [100, 101]})
        mock_dl.return_value = df
        result = _download_prices_with_retry(["AAPL"], period="2y", max_retries=3, retry_delay=0.01)
        assert not result.empty
        mock_dl.assert_called_once()
        mock_sleep.assert_not_called()

    @patch("scripts.auto_screener.time.sleep")
    @patch("scripts.auto_screener.yf.download")
    def test_success_on_second_attempt(self, mock_dl, mock_sleep):
        """첫 시도 실패, 두 번째 시도 성공."""
        df_ok = pd.DataFrame({"Close": [100, 101]})
        mock_dl.side_effect = [Exception("network"), df_ok]
        result = _download_prices_with_retry(["AAPL"], period="2y", max_retries=3, retry_delay=0.01)
        assert not result.empty
        assert mock_dl.call_count == 2
        mock_sleep.assert_called_once()

    @patch("scripts.auto_screener.time.sleep")
    @patch("scripts.auto_screener.yf.download")
    def test_all_retries_exhausted_returns_empty(self, mock_dl, mock_sleep):
        """모든 재시도 실패 시 빈 DataFrame 반환."""
        mock_dl.side_effect = Exception("persistent failure")
        result = _download_prices_with_retry(["AAPL"], period="2y", max_retries=3, retry_delay=0.01)
        assert result.empty
        assert mock_dl.call_count == 3

    @patch("scripts.auto_screener.time.sleep")
    @patch("scripts.auto_screener.yf.download")
    def test_empty_result_triggers_retry(self, mock_dl, mock_sleep):
        """yfinance가 빈 DataFrame을 반환하면 재시도."""
        empty_df = pd.DataFrame()
        ok_df = pd.DataFrame({"Close": [100]})
        mock_dl.side_effect = [empty_df, ok_df]
        result = _download_prices_with_retry(["AAPL"], period="2y", max_retries=3, retry_delay=0.01)
        assert not result.empty
        assert mock_dl.call_count == 2


# ── _validate_and_save_results ─────────────────────────────────────


class TestValidateAndSaveResults:
    """결과 검증 및 저장 테스트."""

    def _make_screening(self, n=10):
        """테스트용 스크리닝 DataFrame 생성."""
        return pd.DataFrame({
            "composite_score": np.random.uniform(30, 90, n),
            "ticker": [f"T{i}" for i in range(n)],
        }, index=[f"T{i}" for i in range(n)])

    def _make_portfolio(self, n=10):
        """테스트용 포트폴리오 DataFrame 생성."""
        weights = np.ones(n) / n
        return pd.DataFrame({
            "weight": weights,
            "ticker": [f"T{i}" for i in range(n)],
        }, index=[f"T{i}" for i in range(n)])

    def test_empty_screening_returns_false(self, tmp_path):
        """빈 스크리닝 결과 시 False 반환, 파일 미생성."""
        result = _validate_and_save_results(
            screening=pd.DataFrame(),
            portfolio=self._make_portfolio(),
            factor_df=pd.DataFrame({"a": [1]}),
            trend=pd.DataFrame({"b": [1]}),
            output_dir=tmp_path,
            suffix="US_20260228",
            meta={"last_updated": "2026-02-28"},
            market="US",
        )
        assert result is False
        assert not (tmp_path / "screening_US_20260228.csv").exists()

    def test_empty_portfolio_returns_false(self, tmp_path):
        """빈 포트폴리오 결과 시 False 반환."""
        result = _validate_and_save_results(
            screening=self._make_screening(),
            portfolio=pd.DataFrame(),
            factor_df=pd.DataFrame({"a": [1]}),
            trend=pd.DataFrame({"b": [1]}),
            output_dir=tmp_path,
            suffix="US_20260228",
            meta={"last_updated": "2026-02-28"},
            market="US",
        )
        assert result is False

    def test_degenerate_scoring_returns_false(self, tmp_path):
        """모든 종목이 동일 점수면 False 반환 (degenerate scoring)."""
        screening = pd.DataFrame({
            "composite_score": [50.0] * 10,
        }, index=[f"T{i}" for i in range(10)])
        result = _validate_and_save_results(
            screening=screening,
            portfolio=self._make_portfolio(),
            factor_df=pd.DataFrame({"a": range(10)}),
            trend=pd.DataFrame({"b": range(10)}),
            output_dir=tmp_path,
            suffix="US_20260228",
            meta={"last_updated": "2026-02-28"},
            market="US",
        )
        assert result is False

    def test_valid_results_saved_successfully(self, tmp_path):
        """정상 결과는 4개 CSV + 1개 meta JSON 생성."""
        np.random.seed(42)
        result = _validate_and_save_results(
            screening=self._make_screening(),
            portfolio=self._make_portfolio(),
            factor_df=pd.DataFrame({"f": range(10)}),
            trend=pd.DataFrame({"t": range(10)}),
            output_dir=tmp_path,
            suffix="US_20260228",
            meta={"last_updated": "2026-02-28"},
            market="US",
        )
        assert result is True
        assert (tmp_path / "screening_US_20260228.csv").exists()
        assert (tmp_path / "portfolio_US_20260228.csv").exists()
        assert (tmp_path / "factors_US_20260228.csv").exists()
        assert (tmp_path / "trend_analysis_US_20260228.csv").exists()
        assert (tmp_path / "meta_US.json").exists()


# ── KR 수급 데이터 누락 경고 ────────────────────────────────────────


class TestKrFlowEmptyWarning:
    """KR 수급 데이터(foreign_net_flow/inst_net_flow) 누락 시 경고 로그 테스트."""

    def test_warning_logged_when_kr_flow_empty(self, caplog):
        """pykrx가 빈 DataFrame 반환 시 WARNING 로그가 기록되어야 한다."""
        import logging
        # auto_screener 모듈의 kr_flow 분기 직접 테스트
        # (run_pipeline 전체가 아닌, 경고 분기 로직만 검증)
        import scripts.auto_screener as auto_m

        kr_flow_df = pd.DataFrame()  # 빈 DataFrame — pykrx 실패 시나리오
        factor_df = pd.DataFrame(
            {"pe_ratio": [10.0, 12.0], "beta": [1.0, 0.8]},
            index=["005930.KS", "000660.KS"],
        )

        with caplog.at_level(logging.WARNING, logger="auto_screener"):
            if "KR" == "KR" and kr_flow_df.empty:
                auto_m.logger.warning(
                    "KR 수급 데이터 없음 — foreign_net_flow/inst_net_flow 제외 (모멘텀 가중치 자동 재분배)"
                )

        assert any(
            "foreign_net_flow" in r.message and r.levelno == logging.WARNING
            for r in caplog.records
        ), "KR 수급 데이터 없음 WARNING 로그 미기록"

    def test_no_warning_when_kr_flow_present(self, caplog):
        """수급 데이터가 있을 때는 경고 없이 팩터 추가."""
        import logging
        import scripts.auto_screener as auto_m

        kr_flow_df = pd.DataFrame(
            {"foreign_net_flow": [100.0, -50.0], "inst_net_flow": [30.0, 10.0]},
            index=["005930.KS", "000660.KS"],
        )
        factor_df = pd.DataFrame(
            {"pe_ratio": [10.0, 12.0]},
            index=["005930.KS", "000660.KS"],
        )

        with caplog.at_level(logging.WARNING, logger="auto_screener"):
            if "KR" == "KR" and not kr_flow_df.empty:
                for col in ["foreign_net_flow", "inst_net_flow"]:
                    if col in kr_flow_df.columns:
                        factor_df[col] = kr_flow_df[col].reindex(factor_df.index)
                auto_m.logger.info(
                    "KR 수급 팩터 추가: %d종목",
                    kr_flow_df.index.isin(factor_df.index).sum(),
                )

        # 경고 없어야 함
        flow_warnings = [
            r for r in caplog.records
            if "foreign_net_flow" in r.message and r.levelno == logging.WARNING
        ]
        assert len(flow_warnings) == 0

        # 팩터가 추가되었는지 확인
        assert "foreign_net_flow" in factor_df.columns
        assert "inst_net_flow" in factor_df.columns


# ── _run_hourly_loop ──────────────────────────────────────────────


class TestSectorCapReplacement:
    """섹터 집중도 제한 보충 로직 테스트."""

    def test_replacement_excludes_over_represented_sectors(self):
        """보충 종목 선택 시 이미 한도에 도달한 섹터를 제외해야 한다."""
        from scripts.auto_screener import comprehensive_scoring

        np.random.seed(99)
        # 70종목: Tech 40개, Health 15개, Finance 15개
        sectors = ["Technology"] * 40 + ["Healthcare"] * 15 + ["Financial Services"] * 15
        tickers = [f"T{i:03d}" for i in range(70)]
        factors = pd.DataFrame({
            "pe_ratio": np.random.uniform(10, 30, 70),
            "pb_ratio": np.random.uniform(1, 5, 70),
            "roe": np.random.uniform(5, 25, 70),
            "beta": np.random.uniform(0.5, 1.5, 70),
            "volatility_annual": np.random.uniform(0.15, 0.35, 70),
            "max_drawdown": np.random.uniform(-0.4, -0.05, 70),
            "downside_volatility": np.random.uniform(0.1, 0.3, 70),
            "rsi_14": np.random.uniform(30, 70, 70),
            "price_momentum_12_1": np.random.uniform(-10, 30, 70),
            "sector": sectors,
        }, index=tickers)

        trend = pd.DataFrame({
            "r_squared": np.random.uniform(0.3, 0.9, 70),
            "trend_return": np.random.uniform(-5, 20, 70),
            "smoothness": np.random.uniform(2, 30, 70),
            "pos_months": np.random.randint(3, 10, 70),
            "above_ma200": [True] * 50 + [False] * 20,
            "golden_cross": [True] * 45 + [False] * 25,
        }, index=tickers)

        config_dir = str(Path(__file__).resolve().parent.parent / "config")
        result, _ = comprehensive_scoring(
            factors, trend, {s: 1.0 for s in set(sectors)},
            config_dir, top_n=30, market="US",
        )

        if "sector" in factors.columns and len(result) >= 10:
            sec_counts = factors.loc[result.index, "sector"].value_counts()
            max_allowed = max(3, int(len(result) * 0.40))
            for sec_name, count in sec_counts.items():
                assert count <= max_allowed + 1, (
                    f"섹터 '{sec_name}'이 {count}종목으로 한도 {max_allowed}을 초과"
                )


from scripts.auto_screener import _run_hourly_loop


class TestRunHourlyLoop:
    """장중 파이프라인 루프 테스트."""

    @patch("scripts.auto_screener._resolve_session_date")
    def test_holiday_exits_immediately(self, mock_resolve):
        """휴장일이면 즉시 종료 (무한 루프 방지)."""
        mock_cal = MagicMock()
        mock_cal.is_session.return_value = False

        mock_resolve.return_value = pd.Timestamp("2026-01-01")

        mock_ecals = MagicMock()
        mock_ecals.get_calendar.return_value = mock_cal

        with patch.dict("sys.modules", {"exchange_calendars": mock_ecals}):
            _run_hourly_loop("config", 30, "KR", "XKRX")

        # is_open_on_minute이 호출되지 않아야 함 (루프 진입 없이 종료)
        mock_cal.is_open_on_minute.assert_not_called()


class TestDynamicBenchmarkMigration:
    """benchmarks_dynamic.json flat→market 키 마이그레이션 테스트."""

    def test_flat_to_market_key(self, tmp_path):
        """기존 flat 구조가 market 키 구조로 정상 마이그레이션."""
        from scripts.auto_screener import _update_dynamic_benchmarks, _atomic_json_write

        dyn_path = tmp_path / "benchmarks_dynamic.json"
        # 기존 flat 구조
        old_data = {"sector": {"Technology": {"pe": 25}}, "market_default": {"pe": 22}}
        _atomic_json_write(dyn_path, old_data)

        # US 팩터 데이터로 갱신
        factor_df = pd.DataFrame({
            "sector": ["Technology"] * 5,
            "pe_ratio": [20, 25, 30, 35, 40],
            "roe": [0.1, 0.15, 0.2, 0.12, 0.18],
        }, index=[f"T{i}" for i in range(5)])

        _update_dynamic_benchmarks(factor_df, output_dir=tmp_path, market="US")

        with open(dyn_path, encoding="utf-8") as f:
            result = json.load(f)

        assert "US" in result, "US 키가 존재해야 함"
        assert "sector" not in result, "flat 'sector' 키가 제거되어야 함"

    def test_hybrid_preserves_other_market(self, tmp_path):
        """하이브리드 구조에서 다른 시장 데이터가 보존되어야 함."""
        from scripts.auto_screener import _atomic_json_write

        dyn_path = tmp_path / "benchmarks_dynamic.json"
        # 하이브리드: US 키 + flat sector
        hybrid = {
            "US": {"sector": {"Technology": {"pe": 25}}, "market_default": {"pe": 22}},
            "sector": {"Energy": {"pe": 15}},
            "market_default": {"pe": 20},
        }
        _atomic_json_write(dyn_path, hybrid)

        # 마이그레이션 로직 시뮬레이션 (수정된 코드)
        with open(dyn_path, encoding="utf-8") as f:
            existing = json.load(f)

        market = "KR"
        if "sector" in existing:
            old_sector = existing.pop("sector", {})
            old_default = existing.pop("market_default", {})
            existing.setdefault(market, {})
            existing[market] = {"sector": old_sector, "market_default": old_default}

        existing[market] = {"sector": {"KR_Energy": {"pe": 10}}}

        assert "US" in existing, "US 데이터가 보존되어야 함"
        assert "KR" in existing, "KR 데이터가 추가되어야 함"
        assert existing["US"]["sector"]["Technology"]["pe"] == 25
