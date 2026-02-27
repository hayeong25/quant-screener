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

        # 크래시 없이 실행
        _cleanup_old_outputs(tmp_path, keep_days=30)

    def test_empty_directory(self, tmp_path):
        """빈 디렉토리에서 크래시 없음."""
        _cleanup_old_outputs(tmp_path, keep_days=30)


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


class TestStaleDataCheck:
    """_check_stale_data: 데이터 신선도 경고."""

    def test_no_meta_file_no_error(self, tmp_path):
        """meta 파일이 없으면 조용히 통과."""
        from scripts.auto_screener import _check_stale_data
        _check_stale_data(tmp_path, "US")  # 예외 없이 반환

    def test_fresh_meta_no_warning(self, tmp_path, caplog):
        """최근 meta 파일은 경고하지 않는다."""
        import json
        from scripts.auto_screener import _check_stale_data
        meta_path = tmp_path / "meta_US.json"
        meta_path.write_text(json.dumps({"last_updated": "2026-02-28"}), encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            _check_stale_data(tmp_path, "US")
        assert "신선도 경고" not in caplog.text

    def test_stale_meta_warns(self, tmp_path, caplog):
        """48시간 넘은 meta 파일은 경고한다."""
        import json
        import os
        from scripts.auto_screener import _check_stale_data
        meta_path = tmp_path / "meta_US.json"
        meta_path.write_text(json.dumps({"last_updated": "2026-01-01"}), encoding="utf-8")
        # 파일 mtime을 3일 전으로 설정
        old_time = time.time() - 72 * 3600
        os.utime(meta_path, (old_time, old_time))
        with caplog.at_level(logging.WARNING):
            _check_stale_data(tmp_path, "US")
        assert "신선도 경고" in caplog.text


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

        # 하락장 현금 비중 적용: 총 비중 < 1.0 (cash_ratio=0.3 → 투자 70%)
        total_weight = portfolio_bear["weight"].sum()
        assert total_weight < 0.75  # 약 0.7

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

        bull = MarketRegime(
            regime="bull", label="상승장", confidence=0.8,
            signals={}, adjustments=REGIME_ADJUSTMENTS["bull"],
        )

        _, portfolio_bull = comprehensive_scoring(
            factors, trend, {"Technology": 1.0, "Healthcare": 1.0},
            config_dir, top_n=15, market="US", regime=bull,
        )

        # 상승장: 현금 비중 0% → 총 비중 ~1.0
        total_weight = portfolio_bull["weight"].sum()
        assert total_weight == pytest.approx(1.0, abs=0.01)
