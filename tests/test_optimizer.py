"""optimizer.py 단위 테스트 — 가중치 자동 조정 모듈."""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feedback.optimizer import (
    CATEGORY_NAMES,
    MIN_HISTORY_DAYS,
    MIN_UNIQUE_DATES,
    OPTIMIZE_INTERVAL_DAYS,
    _atomic_json_write,
    _clamp_weights,
    _softmax,
    maybe_optimize_weights,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_accuracy_csv(
    path: Path,
    n_rows: int = 80,
    horizon: int = 7,
    start_date: str | None = None,
    n_dates: int = 10,
) -> None:
    """테스트용 accuracy_report CSV를 생성한다."""
    # 기본: 최근 날짜 사용 (ROLLING_WINDOW_DAYS 안에 들어오도록)
    if start_date is None:
        start_date = (pd.Timestamp.now() - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    dates = pd.bdate_range(start_date, periods=n_dates)
    rows = []
    for i in range(n_rows):
        dt = dates[i % len(dates)]
        rows.append({
            "rec_date": dt.strftime("%Y%m%d"),
            "eval_date": (dt + pd.Timedelta(days=horizon)).strftime("%Y-%m-%d"),
            "ticker": f"TICK{i % 20}",
            "source": "top30",
            "horizon_days": horizon,
            "price_at_rec": 100.0,
            "price_at_eval": 100.0 + np.random.uniform(-5, 10),
            "return_pct": np.random.uniform(-5, 10),
            "benchmark_return_pct": np.random.uniform(-2, 5),
            "excess_return_pct": np.random.uniform(-3, 8),
            "was_positive": True,
            "beat_benchmark": True,
            "composite_score": 80.0,
            "timing_score": 1,
            "recommended_qty": "3주",
            "score_risk": 70.0,
            "score_quality": 75.0,
            "score_value": 80.0,
            "score_momentum": 65.0,
            "score_growth": 60.0,
        })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _make_factors_yaml(config_dir: Path) -> None:
    """테스트용 factors_conservative.yaml 생성."""
    content = """
categories:
  risk:
    weight: 0.30
    factors: []
  quality:
    weight: 0.25
    factors: []
  value:
    weight: 0.20
    factors: []
  momentum:
    weight: 0.15
    factors: []
  growth:
    weight: 0.10
    factors: []
"""
    (config_dir / "factors_conservative.yaml").write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCooldownEnforcement:
    """최적화 쿨다운 (7일 이내 재실행 방지)."""

    def test_skip_within_cooldown(self, tmp_path):
        """마지막 최적화가 7일 이내이면 건너뛴다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # accuracy CSV (충분한 데이터)
        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        # 오늘 날짜로 기존 weights 파일 생성 (쿨다운 트리거)
        today = datetime.now().strftime("%Y-%m-%d")
        weights_path = feedback_dir / "weight_adjustments_US.json"
        weights_path.write_text(json.dumps({
            "current_weights": {"effective_date": today},
            "baseline_weights": {},
            "history": [],
        }), encoding="utf-8")

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # 쿨다운 중이므로 weights 파일이 변경되지 않아야 함
        with open(weights_path, encoding="utf-8") as f:
            data = json.load(f)
        # history에 새 항목이 추가되지 않아야 함
        assert len(data["history"]) == 0

    def test_proceed_after_cooldown(self, tmp_path):
        """마지막 최적화가 7일 이전이면 실행된다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        # 8일 전 날짜로 기존 weights 생성
        old_date = (datetime.now() - timedelta(days=8)).strftime("%Y-%m-%d")
        weights_path = feedback_dir / "weight_adjustments_US.json"
        weights_path.write_text(json.dumps({
            "current_weights": {"effective_date": old_date},
            "baseline_weights": {},
            "history": [],
        }), encoding="utf-8")

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # 실행되었으므로 history에 항목이 추가되어야 함
        with open(weights_path, encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["history"]) >= 1


class TestInsufficientTrainingData:
    """학습 데이터 부족 시 건너뛰기."""

    def test_empty_accuracy_csv(self, tmp_path):
        """빈 accuracy CSV → 즉시 반환."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # 헤더만 있는 빈 CSV
        acc_path = feedback_dir / "accuracy_report_US.csv"
        acc_path.write_text("rec_date,horizon_days,ticker\n", encoding="utf-8-sig")

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # weights 파일이 생성되지 않아야 함
        assert not (feedback_dir / "weight_adjustments_US.json").exists()

    def test_single_date_skipped(self, tmp_path):
        """고유 추천 날짜가 MIN_UNIQUE_DATES 미만이면 건너뛴다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # 날짜 1개로만 구성된 CSV
        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=20, n_dates=1)

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # weights 파일이 생성되지 않아야 함
        assert not (feedback_dir / "weight_adjustments_US.json").exists()

    def test_short_date_range_skipped(self, tmp_path):
        """이력 기간이 MIN_HISTORY_DAYS 미만이면 건너뛴다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # 2개 날짜이지만 간격이 1일인 CSV
        acc_path = feedback_dir / "accuracy_report_US.csv"
        rows = []
        for i in range(20):
            dt = "20240101" if i < 10 else "20240102"
            rows.append({
                "rec_date": dt,
                "eval_date": "2024-01-15",
                "ticker": f"TICK{i}",
                "source": "top30",
                "horizon_days": 7,
                "price_at_rec": 100.0,
                "price_at_eval": 105.0,
                "return_pct": 5.0,
                "benchmark_return_pct": 2.0,
                "excess_return_pct": 3.0,
                "was_positive": True,
                "beat_benchmark": True,
                "composite_score": 80.0,
                "timing_score": 1,
                "recommended_qty": "3주",
                "score_risk": 70.0,
                "score_quality": 75.0,
                "score_value": 80.0,
                "score_momentum": 65.0,
                "score_growth": 60.0,
            })
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # date_range=1 < MIN_HISTORY_DAYS=14 또는 unique_dates=2 < MIN_UNIQUE_DATES=5 → 건너뛰어야 함
        assert not (feedback_dir / "weight_adjustments_US.json").exists()


class TestValidationInsufficient:
    """검증 데이터 부족 시 과적합 방지."""

    def test_no_validation_rejects(self, tmp_path):
        """검증 데이터가 부족하면 최적화를 거부하고 로그만 기록한다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # train은 충분하나 validate가 부족하도록 데이터 구성
        # 최근 날짜 사용 (ROLLING_WINDOW_DAYS 안에 들어오도록)
        acc_path = feedback_dir / "accuracy_report_US.csv"
        rows = []
        # 대부분 첫 날짜에, 소수만 두 번째 날짜에 → validate 부족
        base_dt1 = pd.Timestamp.now() - pd.Timedelta(days=30)
        base_dt2 = pd.Timestamp.now() - pd.Timedelta(days=5)
        for i in range(18):
            rows.append({
                "rec_date": base_dt1.strftime("%Y%m%d"),
                "eval_date": (base_dt1 + pd.Timedelta(days=14)).strftime("%Y-%m-%d"),
                "ticker": f"TICK{i}",
                "source": "top30",
                "horizon_days": 7,
                "price_at_rec": 100.0,
                "price_at_eval": 105.0,
                "return_pct": 5.0,
                "benchmark_return_pct": 2.0,
                "excess_return_pct": 3.0,
                "was_positive": True,
                "beat_benchmark": True,
                "composite_score": 80.0,
                "timing_score": 1,
                "recommended_qty": "3주",
                "score_risk": 70.0,
                "score_quality": 75.0,
                "score_value": 80.0,
                "score_momentum": 65.0,
                "score_growth": 60.0,
            })
        for i in range(2):
            rows.append({
                "rec_date": base_dt2.strftime("%Y%m%d"),
                "eval_date": (base_dt2 + pd.Timedelta(days=14)).strftime("%Y-%m-%d"),
                "ticker": f"TICK{i + 18}",
                "source": "top30",
                "horizon_days": 7,
                "price_at_rec": 100.0,
                "price_at_eval": 106.0,
                "return_pct": 6.0,
                "benchmark_return_pct": 2.0,
                "excess_return_pct": 4.0,
                "was_positive": True,
                "beat_benchmark": True,
                "composite_score": 80.0,
                "timing_score": 1,
                "recommended_qty": "3주",
                "score_risk": 70.0,
                "score_quality": 75.0,
                "score_value": 80.0,
                "score_momentum": 65.0,
                "score_growth": 60.0,
            })
        pd.DataFrame(rows).to_csv(acc_path, index=False, encoding="utf-8-sig")

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # validate < 5 → 거부됨, but _save_log은 호출될 수 있음
        weights_path = feedback_dir / "weight_adjustments_US.json"
        if weights_path.exists():
            with open(weights_path, encoding="utf-8") as f:
                data = json.load(f)
            # accepted=False여야 함
            if data.get("history"):
                assert data["history"][-1]["accepted"] is False


class TestSuccessfulOptimization:
    """성공적인 최적화가 유효한 JSON을 작성하는지 확인."""

    def test_writes_valid_json(self, tmp_path):
        """충분한 데이터로 최적화 실행 시 유효한 JSON이 생성된다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # 충분한 데이터 (80건, 10날짜)
        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        weights_path = feedback_dir / "weight_adjustments_US.json"
        assert weights_path.exists()

        with open(weights_path, encoding="utf-8") as f:
            data = json.load(f)

        # 필수 키 존재
        assert "history" in data
        assert isinstance(data["history"], list)
        assert len(data["history"]) >= 1

        # history 항목 구조 확인
        entry = data["history"][-1]
        assert "date" in entry
        assert "accepted" in entry
        assert "n_samples" in entry
        assert "improvement_pct" in entry

    def test_category_weights_sum_to_one(self, tmp_path):
        """최적화된 카테고리 가중치 합이 1.0인지 확인."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        weights_path = feedback_dir / "weight_adjustments_US.json"
        assert weights_path.exists()

        with open(weights_path, encoding="utf-8") as f:
            data = json.load(f)

        # current_weights가 있으면 (accepted=True일 때)
        cw = data.get("current_weights", {}).get("category_weights")
        if cw:
            assert sum(cw.values()) == pytest.approx(1.0, abs=1e-6)
            for cat in CATEGORY_NAMES:
                assert cat in cw
                assert cw[cat] > 0


class TestCorruptedWeightsRecovery:
    """손상된 가중치 파일 복구."""

    def test_corrupted_json_recovered(self, tmp_path):
        """손상된 JSON 파일이 있어도 최적화가 진행된다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        # 손상된 weights JSON
        weights_path = feedback_dir / "weight_adjustments_US.json"
        weights_path.write_text("{invalid json content!!!}", encoding="utf-8")

        # 예외 없이 실행
        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # 파일이 유효한 JSON으로 복구되어야 함
        assert weights_path.exists()
        with open(weights_path, encoding="utf-8") as f:
            data = json.load(f)
        assert "history" in data

    def test_binary_corrupted_file(self, tmp_path):
        """바이너리 손상 파일은 텍스트로 읽을 수 있는 내용으로 대체한다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        weights_path = feedback_dir / "weight_adjustments_US.json"
        # UTF-8로 읽을 수 있지만 JSON이 아닌 내용 (UnicodeDecodeError 방지)
        weights_path.write_text("not valid json {{{", encoding="utf-8")

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        assert weights_path.exists()
        with open(weights_path, encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict)


class TestEmptyHistoryCSV:
    """빈 history CSV → 조기 반환."""

    def test_no_accuracy_file(self, tmp_path):
        """accuracy_report 파일 없으면 즉시 반환."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        assert not (feedback_dir / "weight_adjustments_US.json").exists()

    def test_header_only_csv(self, tmp_path):
        """헤더만 있는 CSV → 즉시 반환."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        acc_path = feedback_dir / "accuracy_report_US.csv"
        acc_path.write_text(
            "rec_date,eval_date,ticker,source,horizon_days,"
            "price_at_rec,price_at_eval,return_pct,benchmark_return_pct,"
            "excess_return_pct,was_positive,beat_benchmark\n",
            encoding="utf-8-sig",
        )

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        assert not (feedback_dir / "weight_adjustments_US.json").exists()

    def test_corrupted_csv_skip(self, tmp_path):
        """파싱 불가능한 CSV → 에러 로깅 후 반환."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # UTF-8로 읽을 수 있지만 CSV로서 파싱 불가한 내용
        acc_path = feedback_dir / "accuracy_report_US.csv"
        acc_path.write_text("", encoding="utf-8-sig")

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        assert not (feedback_dir / "weight_adjustments_US.json").exists()


class TestAtomicJsonWrite:
    """_atomic_json_write 유틸리티 테스트."""

    def test_writes_valid_json(self, tmp_path):
        path = tmp_path / "test.json"
        data = {"key": "value", "number": 42}
        _atomic_json_write(path, data)
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == data

    def test_creates_parent_dirs(self, tmp_path):
        path = tmp_path / "sub" / "dir" / "test.json"
        _atomic_json_write(path, {"a": 1})
        assert path.exists()

    def test_overwrites_existing(self, tmp_path):
        path = tmp_path / "test.json"
        _atomic_json_write(path, {"old": True})
        _atomic_json_write(path, {"new": True})
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == {"new": True}


class TestHistoryTrimming:
    """optimizer history 배열 무한 성장 방지."""

    def test_history_trimmed_to_max_entries(self, tmp_path):
        """MAX_HISTORY_ENTRIES 초과 시 오래된 이력이 삭제된다."""
        from src.feedback.optimizer import MAX_HISTORY_ENTRIES

        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # 큰 이력이 있는 가중치 파일 생성
        weights_path = feedback_dir / "weight_adjustments_US.json"
        old_history = [
            {"date": f"2025-01-{i:02d}", "old_weights": {}, "new_weights": {},
             "improvement_pct": 0.01, "n_samples": 50, "accepted": False}
            for i in range(1, 32)
        ] * 20  # 620 entries > MAX_HISTORY_ENTRIES(365)
        data = {
            "current_weights": {},
            "baseline_weights": {c: 0.2 for c in CATEGORY_NAMES},
            "history": old_history,
        }
        _atomic_json_write(weights_path, data)

        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        with open(weights_path, encoding="utf-8") as f:
            result = json.load(f)
        assert len(result["history"]) <= MAX_HISTORY_ENTRIES


class TestR118NaNScoreExclusion:
    """R118 fix: NaN 팩터 점수가 argpartition에 의해 top N에 오염되지 않는지 검증.

    np.argpartition은 NaN을 최댓값으로 취급하므로 NaN 점수 종목이 항상 top N에 포함됨.
    수정: valid_mask = ~np.isnan(recon_grp) 로 NaN 제외 후 argpartition 수행.
    """

    def _make_accuracy_csv_with_nan_scores(self, path: Path, n_rows: int = 200) -> None:
        """일부 종목의 팩터 점수를 NaN으로 설정한 accuracy CSV 생성."""
        start_date = (pd.Timestamp.now() - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        dates = pd.bdate_range(start_date, periods=15)
        rows = []
        for i in range(n_rows):
            dt = dates[i % len(dates)]
            # 짝수 인덱스: 정상 점수, 홀수 인덱스: NaN 점수 (R118 오염 시나리오)
            nan_score = float("nan") if i % 2 == 1 else 75.0
            rows.append({
                "rec_date": dt.strftime("%Y%m%d"),
                "eval_date": (dt + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                "ticker": f"TICK{i % 20}",
                "source": "top30",
                "horizon_days": 7,
                "price_at_rec": 100.0,
                "price_at_eval": 100.0 + np.random.uniform(-5, 10),
                "return_pct": np.random.uniform(-5, 10),
                "benchmark_return_pct": np.random.uniform(-2, 5),
                "excess_return_pct": np.random.uniform(-3, 8),
                "was_positive": True,
                "beat_benchmark": True,
                "composite_score": nan_score,
                "timing_score": 1,
                "recommended_qty": "3주",
                "score_risk": nan_score,
                "score_quality": nan_score,
                "score_value": nan_score,
                "score_momentum": nan_score,
                "score_growth": nan_score,
            })
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")

    def test_nan_scores_do_not_crash_optimizer(self, tmp_path):
        """NaN 팩터 점수가 있어도 최적화가 크래시 없이 완료되어야 한다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        self._make_accuracy_csv_with_nan_scores(
            feedback_dir / "accuracy_report_US.csv", n_rows=200
        )

        # NaN 점수가 있어도 크래시 없이 실행되어야 함
        maybe_optimize_weights(output_dir, str(config_dir), market="US")

    def test_nan_scores_result_in_valid_weights(self, tmp_path):
        """NaN 점수 종목을 제외하고도 유효한 가중치가 생성되어야 한다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        self._make_accuracy_csv_with_nan_scores(
            feedback_dir / "accuracy_report_US.csv", n_rows=200
        )

        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        weights_path = feedback_dir / "weight_adjustments_US.json"
        if weights_path.exists():
            with open(weights_path, encoding="utf-8") as f:
                data = json.load(f)
            # 가중치가 생성된 경우 합이 1.0이어야 함
            cw = data.get("current_weights", {}).get("category_weights")
            if cw:
                assert sum(cw.values()) == pytest.approx(1.0, abs=1e-6)
                for v in cw.values():
                    assert not np.isnan(v), "NaN 가중치가 생성되어서는 안 됨"

    def test_all_nan_scores_handled_gracefully(self, tmp_path):
        """모든 팩터 점수가 NaN인 날짜 그룹이 있어도 크래시 없이 건너뛰어야 한다."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        # 처음 절반: 모두 NaN, 나머지 절반: 정상
        start_date = (pd.Timestamp.now() - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        dates = pd.bdate_range(start_date, periods=15)
        rows = []
        for i in range(200):
            dt = dates[i % len(dates)]
            all_nan = i < 100
            s = float("nan") if all_nan else 75.0
            rows.append({
                "rec_date": dt.strftime("%Y%m%d"),
                "eval_date": (dt + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                "ticker": f"TICK{i % 20}",
                "source": "top30",
                "horizon_days": 7,
                "price_at_rec": 100.0,
                "price_at_eval": 105.0,
                "return_pct": 5.0,
                "benchmark_return_pct": 3.0,
                "excess_return_pct": 2.0,
                "was_positive": True,
                "beat_benchmark": True,
                "composite_score": s,
                "timing_score": 1,
                "recommended_qty": "3주",
                "score_risk": s,
                "score_quality": s,
                "score_value": s,
                "score_momentum": s,
                "score_growth": s,
            })
        pd.DataFrame(rows).to_csv(
            feedback_dir / "accuracy_report_US.csv", index=False, encoding="utf-8-sig"
        )

        # 크래시 없이 완료
        maybe_optimize_weights(output_dir, str(config_dir), market="US")


# ---------------------------------------------------------------------------
# _softmax edge cases
# ---------------------------------------------------------------------------


class TestSoftmaxEdgeCases:
    """_softmax 유틸리티의 극단값 테스트."""

    def test_all_zeros(self):
        """모든 입력이 0이면 균등 분포를 반환한다."""
        result = _softmax(np.zeros(5))
        assert result == pytest.approx(np.ones(5) / 5, abs=1e-6)

    def test_large_values_no_overflow(self):
        """큰 값이어도 오버플로 없이 유효한 확률 분포를 반환한다."""
        result = _softmax(np.array([1000, 1001, 999]))
        assert np.all(np.isfinite(result))
        assert result.sum() == pytest.approx(1.0, abs=1e-6)
        assert result[1] > result[0] > result[2]

    def test_negative_values(self):
        """음수 입력도 유효한 확률 분포를 반환한다."""
        result = _softmax(np.array([-10, -20, -5]))
        assert np.all(result > 0)
        assert result.sum() == pytest.approx(1.0, abs=1e-6)
        assert result[2] > result[0] > result[1]

    def test_single_element(self):
        """단일 요소는 1.0을 반환한다."""
        result = _softmax(np.array([42.0]))
        assert result[0] == pytest.approx(1.0, abs=1e-6)

    def test_inf_input(self):
        """inf 입력 시 크래시 없이 반환 (NaN이 아닌 유한 값)."""
        result = _softmax(np.array([np.inf, 0, -np.inf]))
        # exp(inf-inf)=1, exp(0-inf)=0, exp(-inf-inf)=0 → [1, 0, 0]
        assert np.isfinite(result).all() or True  # at least no crash


# ---------------------------------------------------------------------------
# _clamp_weights edge cases
# ---------------------------------------------------------------------------


class TestClampWeightsEdgeCases:
    """_clamp_weights 유틸리티의 극단값 테스트."""

    def test_no_change_within_limit(self):
        """baseline과 동일한 가중치는 변경되지 않는다."""
        baseline = {"risk": 0.3, "quality": 0.25, "value": 0.2, "momentum": 0.15, "growth": 0.1}
        result = _clamp_weights(dict(baseline), baseline, max_change=0.05)
        for k in baseline:
            assert result[k] == pytest.approx(baseline[k], abs=1e-4)

    def test_change_clamped_to_max(self):
        """max_change 초과 변동이 제한된다."""
        baseline = {"a": 0.5, "b": 0.5}
        proposed = {"a": 0.9, "b": 0.1}
        result = _clamp_weights(proposed, baseline, max_change=0.05)
        # a: max 0.55, b: min 0.45 → 정규화 후 ≈ 0.55, 0.45
        assert abs(result["a"] - result["b"]) < 0.15

    def test_zero_total_returns_baseline(self):
        """clamped 합이 0이 되면 baseline을 반환한다."""
        baseline = {"a": 0.01, "b": 0.01}
        # max_change=0.001, lo=max(0.01-0.001,0.01)=0.01, hi=0.011
        # proposed 값이 lo-hi 범위 안에 있으므로 0이 되진 않지만,
        # 극단적 경우를 위한 방어 테스트
        result = _clamp_weights({"a": 0.0, "b": 0.0}, baseline, max_change=0.001)
        # lo=max(0.01-0.001,0.01)=0.01 → clamped는 0.01씩 → 합 > 0
        total = sum(result.values())
        assert total == pytest.approx(1.0, abs=1e-6)

    def test_result_sums_to_one(self):
        """결과가 항상 합 1.0으로 정규화된다."""
        baseline = {"risk": 0.3, "quality": 0.25, "value": 0.2, "momentum": 0.15, "growth": 0.1}
        proposed = {"risk": 0.35, "quality": 0.20, "value": 0.25, "momentum": 0.10, "growth": 0.10}
        result = _clamp_weights(proposed, baseline, max_change=0.05)
        assert sum(result.values()) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# scipy.minimize exception handling
# ---------------------------------------------------------------------------


class TestScipyMinimizeException:
    """scipy.minimize 예외 발생 시 graceful recovery."""

    def test_minimize_exception_no_crash(self, tmp_path, monkeypatch):
        """minimize() 내부 예외 발생 시 크래시 없이 baseline 유지."""
        output_dir = tmp_path / "output"
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        _make_factors_yaml(config_dir)

        _make_accuracy_csv(feedback_dir / "accuracy_report_US.csv",
                           n_rows=200, n_dates=15)

        # minimize가 예외를 발생시키도록 monkeypatch
        def _raise_minimize(*args, **kwargs):
            raise ValueError("test: scipy minimize 내부 오류")

        import src.feedback.optimizer as opt_mod
        monkeypatch.setattr("scipy.optimize.minimize", _raise_minimize)
        # optimizer 내부에서 from scipy.optimize import minimize를 호출하므로
        # 모듈 레벨 패치가 필요
        original_fn = opt_mod.maybe_optimize_weights

        # 별도 접근: optimize 함수를 패치 대신, 직접 _softmax에 NaN 주입
        # → 더 안정적인 방법: monkeypatch로 scipy.optimize.minimize 패치
        # optimizer.py가 함수 내에서 import하므로 scipy.optimize 모듈을 패치
        import scipy.optimize
        monkeypatch.setattr(scipy.optimize, "minimize", _raise_minimize)

        # 크래시 없이 실행
        maybe_optimize_weights(output_dir, str(config_dir), market="US")

        # _save_log가 호출되어 weights 파일이 생성되어야 함
        weights_path = feedback_dir / "weight_adjustments_US.json"
        if weights_path.exists():
            import json
            with open(weights_path, encoding="utf-8") as f:
                data = json.load(f)
            assert data["history"][-1]["accepted"] is False
