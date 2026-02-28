"""추천 이력 스키마 마이그레이션 및 트리밍 로직 전용 테스트.

test_feedback.py의 TestHistoryDeduplication/TestSaveRecommendations 테스트와
중복되지 않도록, 아래 경로만 집중적으로 커버한다.

1. 스키마 마이그레이션: buy_style 컬럼 누락 → 자동 추가
2. 스키마 마이그레이션: 컬럼 순서 불일치 → 전체 재작성
3. _trim_old_history: 5000행 미만 → 건너뜀 / 5000행 이상 → 트리밍
4. _trim_old_history: 180일 이전 데이터 삭제 날짜 기준 검증
5. 중복 레코드 방지: 동일 (date, ticker, source) 키 조합
6. 손상된 CSV 복구: bad_lines / 필수 컬럼 누락
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feedback.history import HISTORY_COLS, _trim_old_history, save_recommendations


# ---------------------------------------------------------------------------
# 공통 헬퍼
# ---------------------------------------------------------------------------

def _make_minimal_row(**overrides) -> dict:
    """HISTORY_COLS 기준 최소 레코드 딕셔너리를 생성한다."""
    base = {
        "date": "20240301",
        "run_time": "09:00",
        "source": "top30",
        "ticker": "AAPL",
        "composite_score": 80.0,
        "factor_score": 10.0,
        "trend_score": 5.0,
        "sector_mult": 1.0,
        "buy_timing": "적극매수",
        "timing_score": 5,
        "buy_style": "성장형",
        "recommended_qty": 3,
        "price_local": 150.0,
        "rsi_14": 55.0,
        "ma20_distance_pct": 2.5,
        "score_risk": 70.0,
        "score_quality": 75.0,
        "score_value": 60.0,
        "score_momentum": 65.0,
        "score_growth": 80.0,
    }
    base.update(overrides)
    return base


def _write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    """지정한 컬럼 순서로 CSV를 utf-8-sig 인코딩으로 기록한다."""
    if columns is None:
        columns = HISTORY_COLS
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _make_save_kwargs(tmp_path: Path, date: str = "20240301") -> dict:
    """save_recommendations 호출에 필요한 최소 인자 집합을 반환한다."""
    output_dir = tmp_path / "output"
    output_dir.mkdir(exist_ok=True)
    (output_dir / "feedback").mkdir(exist_ok=True)

    # config/my_holdings.yaml — 보유 종목 없음 (테스트 단순화)
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "my_holdings.yaml").write_text(
        "holdings: []\n", encoding="utf-8"
    )

    dates = pd.bdate_range("2024-01-01", periods=60)
    prices = pd.DataFrame(
        {"AAPL": np.linspace(150, 170, 60)},
        index=dates,
    )
    screening = pd.DataFrame(
        {
            "composite_score": [85.0],
            "rank": [1],
            "score_risk": [70.0],
            "score_quality": [80.0],
            "score_value": [75.0],
            "score_momentum": [60.0],
            "score_growth": [65.0],
        },
        index=["AAPL"],
    )
    factors = pd.DataFrame(
        {"sector": ["Technology"], "composite_score": [85.0]},
        index=["AAPL"],
    )
    trend = pd.DataFrame(
        {
            "r_squared": [0.8],
            "trend_return": [0.05],
            "smoothness": [5.0],
            "pos_months": [8],
            "above_ma200": [True],
            "golden_cross": [False],
        },
        index=["AAPL"],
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


# ---------------------------------------------------------------------------
# 1. 스키마 마이그레이션: buy_style 컬럼 누락
# ---------------------------------------------------------------------------

class TestSchemaMigrationBuyStyle:
    """기존 CSV에 buy_style 컬럼이 없을 때 자동 추가되는지 검증한다."""

    def test_buy_style_column_added_after_migration(self, tmp_path):
        """buy_style 없는 구형 CSV → 저장 후 buy_style 컬럼이 존재해야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # buy_style 컬럼을 의도적으로 제외한 구형 포맷으로 기록
        old_cols = [c for c in HISTORY_COLS if c != "buy_style"]
        _write_csv(history_path, [_make_minimal_row()], columns=old_cols)

        assert "buy_style" not in pd.read_csv(history_path, encoding="utf-8-sig").columns

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert "buy_style" in result.columns, "buy_style 컬럼이 마이그레이션 후 추가되어야 한다"

    def test_buy_style_values_after_migration(self, tmp_path):
        """마이그레이션으로 추가된 buy_style 행의 기존 값은 빈 문자열이어야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        old_cols = [c for c in HISTORY_COLS if c != "buy_style"]
        old_row = _make_minimal_row()
        old_row.pop("buy_style")
        _write_csv(history_path, [old_row], columns=old_cols)

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        # 구형 레코드(date=20240301, ticker=AAPL, source=top30)는 중복이므로
        # 파일에 기존 행만 남아있고, 그 buy_style 값은 빈 문자열이어야 한다.
        old_records = result[result["date"].astype(str) == "20240301"]
        if not old_records.empty:
            # 마이그레이션에서 "" 로 채워진 행이 존재해야 한다
            assert old_records["buy_style"].iloc[0] == "" or pd.isna(
                old_records["buy_style"].iloc[0]
            ), "기존 행의 buy_style은 빈 문자열 또는 NaN이어야 한다"

    def test_new_rows_have_non_empty_buy_style(self, tmp_path):
        """buy_style 마이그레이션 후 새로 추가되는 행은 실제 값을 가져야 한다."""
        kwargs = _make_save_kwargs(tmp_path, date="20240302")
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 구형 포맷으로 다른 날짜 레코드 기록 (중복 방지 우회)
        old_cols = [c for c in HISTORY_COLS if c != "buy_style"]
        old_row = _make_minimal_row(date="20240301")
        old_row.pop("buy_style")
        _write_csv(history_path, [old_row], columns=old_cols)

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        new_rows = result[result["date"].astype(str) == "20240302"]
        assert len(new_rows) > 0, "새 날짜 레코드가 추가되어야 한다"
        # 새로 추가된 행은 buy_style 값이 있어야 한다 (빈 문자열이 아님)
        assert new_rows["buy_style"].iloc[0] != "", "새 행의 buy_style은 비어있지 않아야 한다"

    def test_migration_does_not_duplicate_existing_rows(self, tmp_path):
        """buy_style 마이그레이션 시 기존 행이 복제되지 않아야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        old_cols = [c for c in HISTORY_COLS if c != "buy_style"]
        # 기존 레코드 3건 (각기 다른 날짜)
        rows = [
            {k: v for k, v in _make_minimal_row(date=f"2024030{i}", ticker="AAPL").items()
             if k in old_cols}
            for i in range(1, 4)
        ]
        _write_csv(history_path, rows, columns=old_cols)
        original_count = 3

        # 새 날짜로 실행 → 마이그레이션 + 1건 추가
        kwargs["date"] = "20240310"
        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert len(result) == original_count + 1, (
            f"기존 {original_count}건 + 신규 1건 = {original_count + 1}건이어야 한다 (실제: {len(result)})"
        )


# ---------------------------------------------------------------------------
# 2. 스키마 마이그레이션: 컬럼 순서 불일치
# ---------------------------------------------------------------------------

class TestSchemaMigrationColumnOrder:
    """컬럼 순서가 HISTORY_COLS와 다를 때 재작성이 수행되는지 검증한다."""

    def test_wrong_column_order_triggers_rewrite(self, tmp_path):
        """컬럼 순서가 뒤바뀐 CSV → 저장 후 HISTORY_COLS 순서로 재정렬되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path, date="20240302")
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 의도적으로 컬럼 순서를 역순으로 기록
        reversed_cols = list(reversed(HISTORY_COLS))
        old_row = {k: v for k, v in _make_minimal_row(date="20240301").items()}
        _write_csv(history_path, [old_row], columns=reversed_cols)

        # 역순으로 기록되었음을 확인
        before = pd.read_csv(history_path, encoding="utf-8-sig")
        assert list(before.columns) == reversed_cols

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        # HISTORY_COLS 순서와 일치하는 앞부분 컬럼 확인
        expected_prefix = [c for c in HISTORY_COLS if c in result.columns]
        actual_prefix = list(result.columns[: len(expected_prefix)])
        assert actual_prefix == expected_prefix, (
            f"컬럼 순서 재정렬 후 앞부분이 HISTORY_COLS와 일치해야 한다\n"
            f"기대: {expected_prefix}\n실제: {actual_prefix}"
        )

    def test_rewrite_preserves_row_count(self, tmp_path):
        """컬럼 순서 재작성 후 기존 행 수가 유지되어야 한다."""
        # date=20240310 으로 실행 — 기존 3건(20240301~03)과 중복되지 않음
        kwargs = _make_save_kwargs(tmp_path, date="20240310")
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        reversed_cols = list(reversed(HISTORY_COLS))
        old_rows = [
            {k: v for k, v in _make_minimal_row(date=f"2024030{i}", ticker="AAPL").items()}
            for i in range(1, 4)
        ]
        _write_csv(history_path, old_rows, columns=reversed_cols)

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        # 기존 3건 + 신규 1건(날짜 20240310) = 4건
        assert len(result) == 4, f"기존 3건 + 신규 1건 = 4건이어야 한다 (실제: {len(result)})"

    def test_rewrite_preserves_data_values(self, tmp_path):
        """컬럼 순서 재작성 후 기존 데이터 값이 유지되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path, date="20240302")
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        reversed_cols = list(reversed(HISTORY_COLS))
        original_row = _make_minimal_row(
            date="20240301", ticker="TSLA", composite_score=99.0
        )
        _write_csv(history_path, [original_row], columns=reversed_cols)

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        tsla_rows = result[result["ticker"] == "TSLA"]
        assert len(tsla_rows) == 1
        assert float(tsla_rows["composite_score"].iloc[0]) == pytest.approx(99.0)

    def test_extra_columns_preserved_after_rewrite(self, tmp_path):
        """HISTORY_COLS에 없는 추가 컬럼이 재작성 후에도 보존되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path, date="20240302")
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 순서를 뒤바꾸고 HISTORY_COLS에 없는 컬럼(custom_col) 추가
        reversed_cols = list(reversed(HISTORY_COLS)) + ["custom_col"]
        old_row = _make_minimal_row(date="20240301")
        old_row["custom_col"] = "extra_value"
        _write_csv(history_path, [old_row], columns=reversed_cols)

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert "custom_col" in result.columns, "추가 컬럼이 재작성 후에도 존재해야 한다"


# ---------------------------------------------------------------------------
# 3. _trim_old_history: 5000행 임계값
# ---------------------------------------------------------------------------

class TestTrimOldHistoryThreshold:
    """_trim_old_history의 5000행 임계값 로직을 검증한다."""

    def _write_history_csv(
        self,
        path: Path,
        n_rows: int,
        date_str: str = "20240301",
    ) -> None:
        """n_rows 개의 행을 date_str 날짜로 기록한다."""
        rows = [_make_minimal_row(date=date_str, ticker=f"T{i:04d}") for i in range(n_rows)]
        _write_csv(path, rows)

    def test_below_5000_rows_no_trim(self, tmp_path):
        """4999행 → _trim_old_history가 파일을 수정하지 않아야 한다."""
        path = tmp_path / "recommendation_history_US.csv"
        self._write_history_csv(path, n_rows=4999, date_str="20240301")

        original_size = path.stat().st_size
        _trim_old_history(path, keep_days=180)
        assert path.stat().st_size == original_size, "4999행일 때 파일이 변경되면 안 된다"

    def test_exactly_4999_rows_no_trim(self, tmp_path):
        """경계값 4999행 — 트리밍 미발동."""
        path = tmp_path / "recommendation_history_US.csv"
        self._write_history_csv(path, n_rows=4999)
        mtime_before = path.stat().st_mtime

        _trim_old_history(path, keep_days=180)

        mtime_after = path.stat().st_mtime
        assert mtime_before == mtime_after, "4999행에서 파일 수정 시각이 바뀌면 안 된다"

    def test_exactly_5000_rows_triggers_trim(self, tmp_path):
        """5000행 정확히 — cutoff보다 오래된 행이 있으면 트리밍 발동."""
        path = tmp_path / "recommendation_history_US.csv"
        # 절반은 200일 전 (cutoff 초과), 절반은 오늘 날짜
        old_date = (datetime.now() - timedelta(days=200)).strftime("%Y%m%d")
        today_date = datetime.now().strftime("%Y%m%d")

        old_rows = [
            _make_minimal_row(date=old_date, ticker=f"O{i:04d}") for i in range(2500)
        ]
        new_rows = [
            _make_minimal_row(date=today_date, ticker=f"N{i:04d}") for i in range(2500)
        ]
        _write_csv(path, old_rows + new_rows)

        _trim_old_history(path, keep_days=180)

        result = pd.read_csv(path, encoding="utf-8-sig")
        assert len(result) == 2500, (
            f"200일 전 행 2500건이 삭제되어 2500건만 남아야 한다 (실제: {len(result)})"
        )

    def test_5001_rows_all_recent_no_trim(self, tmp_path):
        """5001행이지만 모두 최근 날짜 → cutoff 조건 불만족으로 행 수 유지."""
        path = tmp_path / "recommendation_history_US.csv"
        today_date = datetime.now().strftime("%Y%m%d")
        rows = [
            _make_minimal_row(date=today_date, ticker=f"T{i:04d}") for i in range(5001)
        ]
        _write_csv(path, rows)
        before_count = 5001

        _trim_old_history(path, keep_days=180)

        result = pd.read_csv(path, encoding="utf-8-sig")
        assert len(result) == before_count, "최근 날짜만 있으면 행 수가 바뀌면 안 된다"

    def test_large_file_over_5000_trimmed(self, tmp_path):
        """6000행 중 오래된 1000행이 삭제되어 5000행이 되어야 한다."""
        path = tmp_path / "recommendation_history_US.csv"
        old_date = (datetime.now() - timedelta(days=200)).strftime("%Y%m%d")
        today_date = datetime.now().strftime("%Y%m%d")

        old_rows = [
            _make_minimal_row(date=old_date, ticker=f"O{i:04d}") for i in range(1000)
        ]
        new_rows = [
            _make_minimal_row(date=today_date, ticker=f"N{i:04d}") for i in range(5000)
        ]
        _write_csv(path, old_rows + new_rows)

        _trim_old_history(path, keep_days=180)

        result = pd.read_csv(path, encoding="utf-8-sig")
        assert len(result) == 5000, (
            f"오래된 1000건 삭제 후 5000건이어야 한다 (실제: {len(result)})"
        )


# ---------------------------------------------------------------------------
# 4. _trim_old_history: 날짜 기준 컷오프 로직
# ---------------------------------------------------------------------------

class TestTrimOldHistoryDateCutoff:
    """_trim_old_history의 날짜 기준 컷오프 로직을 상세 검증한다."""

    def _make_large_csv(
        self,
        path: Path,
        date_tickers: list[tuple[str, str]],
    ) -> None:
        """(date, ticker) 목록으로 CSV를 작성한다 (행 수는 5000 이상으로 패딩)."""
        rows = [_make_minimal_row(date=d, ticker=t) for d, t in date_tickers]
        # 5000행 임계값을 넘기기 위해 오늘 날짜 더미 행 추가
        today = datetime.now().strftime("%Y%m%d")
        padding = 5000 - len(rows) + 1
        rows += [_make_minimal_row(date=today, ticker=f"PAD{i:04d}") for i in range(padding)]
        _write_csv(path, rows)

    def test_rows_older_than_180_days_are_removed(self, tmp_path):
        """181일 전 레코드는 삭제되어야 한다."""
        path = tmp_path / "recommendation_history_US.csv"
        old_date = (datetime.now() - timedelta(days=181)).strftime("%Y%m%d")
        target_ticker = "OLDTICKER"
        self._make_large_csv(path, [(old_date, target_ticker)])

        _trim_old_history(path, keep_days=180)

        result = pd.read_csv(path, encoding="utf-8-sig")
        assert target_ticker not in result["ticker"].values, (
            "181일 전 레코드는 트리밍 후 사라져야 한다"
        )

    def test_rows_exactly_180_days_old_are_kept(self, tmp_path):
        """cutoff 날짜와 동일한(180일 전) 레코드는 보존되어야 한다.

        cutoff = (now - 180일).strftime("%Y%m%d")
        df["date"] >= cutoff 조건이므로 경계값은 포함된다.
        """
        path = tmp_path / "recommendation_history_US.csv"
        cutoff_date = (datetime.now() - timedelta(days=180)).strftime("%Y%m%d")
        target_ticker = "BOUNDARYTICKER"
        self._make_large_csv(path, [(cutoff_date, target_ticker)])

        _trim_old_history(path, keep_days=180)

        result = pd.read_csv(path, encoding="utf-8-sig")
        assert target_ticker in result["ticker"].values, (
            "180일 전(경계값) 레코드는 >= 비교이므로 보존되어야 한다"
        )

    def test_rows_within_180_days_are_kept(self, tmp_path):
        """90일 전 레코드는 삭제되지 않아야 한다."""
        path = tmp_path / "recommendation_history_US.csv"
        recent_date = (datetime.now() - timedelta(days=90)).strftime("%Y%m%d")
        target_ticker = "RECENTTICKER"
        self._make_large_csv(path, [(recent_date, target_ticker)])

        _trim_old_history(path, keep_days=180)

        result = pd.read_csv(path, encoding="utf-8-sig")
        assert target_ticker in result["ticker"].values, (
            "90일 전 레코드는 트리밍 후에도 남아있어야 한다"
        )

    def test_keep_days_parameter_respected(self, tmp_path):
        """keep_days=30 으로 호출 시 31일 전 레코드가 삭제되어야 한다."""
        path = tmp_path / "recommendation_history_US.csv"
        old_date = (datetime.now() - timedelta(days=31)).strftime("%Y%m%d")
        target_ticker = "SHORT_KEEP"
        self._make_large_csv(path, [(old_date, target_ticker)])

        _trim_old_history(path, keep_days=30)

        result = pd.read_csv(path, encoding="utf-8-sig")
        assert target_ticker not in result["ticker"].values, (
            "keep_days=30 시 31일 전 레코드는 삭제되어야 한다"
        )

    def test_empty_file_no_crash(self, tmp_path):
        """빈 CSV에 대해 예외 없이 종료되어야 한다."""
        path = tmp_path / "recommendation_history_US.csv"
        path.write_text("", encoding="utf-8-sig")
        _trim_old_history(path, keep_days=180)  # 예외 없으면 통과

    def test_no_date_column_no_crash(self, tmp_path):
        """date 컬럼 없는 CSV에 대해 예외 없이 종료되어야 한다."""
        path = tmp_path / "recommendation_history_US.csv"
        rows = [{"ticker": f"T{i}", "composite_score": i} for i in range(5001)]
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        _trim_old_history(path, keep_days=180)  # 예외 없으면 통과


# ---------------------------------------------------------------------------
# 5. 중복 레코드 방지: (date, ticker, source) 키 조합
# ---------------------------------------------------------------------------

class TestDuplicatePrevention:
    """(date, ticker, source) 동일 조합의 중복 저장이 방지되는지 검증한다."""

    def test_same_key_not_appended(self, tmp_path):
        """동일 (date, ticker, source) 키 → 두 번 저장해도 1건만 있어야 한다."""
        kwargs = _make_save_kwargs(tmp_path, date="20240301")
        save_recommendations(**kwargs)
        save_recommendations(**kwargs)

        path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        aapl_top30 = df[(df["ticker"] == "AAPL") & (df["source"] == "top30")]
        assert len(aapl_top30) == 1, "동일 키는 한 번만 저장되어야 한다"

    def test_different_date_same_ticker_both_stored(self, tmp_path):
        """날짜가 다르면 동일 ticker여도 모두 저장되어야 한다."""
        kwargs1 = _make_save_kwargs(tmp_path, date="20240301")
        kwargs2 = _make_save_kwargs(tmp_path, date="20240302")
        # 두 번째 kwargs도 같은 output_dir를 사용해야 한다
        kwargs2["output_dir"] = kwargs1["output_dir"]

        save_recommendations(**kwargs1)
        save_recommendations(**kwargs2)

        path = kwargs1["output_dir"] / "feedback" / "recommendation_history_US.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        aapl_rows = df[df["ticker"] == "AAPL"]
        assert len(aapl_rows) == 2, "날짜가 다른 두 레코드 모두 저장되어야 한다"

    def test_different_source_same_date_ticker_both_stored(self, tmp_path):
        """동일 (date, ticker)이지만 source가 다르면 모두 저장되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 먼저 source=holding 으로 AAPL 레코드를 직접 기록
        row = _make_minimal_row(date="20240301", ticker="AAPL", source="holding")
        _write_csv(history_path, [row])

        # save_recommendations 은 source=top30 으로 저장
        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        aapl_rows = result[result["ticker"] == "AAPL"]
        sources = set(aapl_rows["source"].values)
        assert "holding" in sources and "top30" in sources, (
            "source가 다른 두 레코드가 모두 존재해야 한다"
        )

    def test_triple_run_no_growth(self, tmp_path):
        """3회 연속 동일 날짜 실행 — 행 수가 늘어나면 안 된다."""
        kwargs = _make_save_kwargs(tmp_path, date="20240301")
        save_recommendations(**kwargs)
        path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"
        count_after_first = len(pd.read_csv(path, encoding="utf-8-sig"))

        save_recommendations(**kwargs)
        save_recommendations(**kwargs)
        count_after_triple = len(pd.read_csv(path, encoding="utf-8-sig"))

        assert count_after_triple == count_after_first, "3회 실행 후에도 행 수가 변하면 안 된다"


# ---------------------------------------------------------------------------
# 6. 손상된 CSV 복구 경로
# ---------------------------------------------------------------------------

class TestCorruptCsvRecovery:
    """파싱 오류 또는 필수 컬럼 누락 시 복구 경로를 검증한다."""

    def test_binary_garbage_triggers_recovery(self, tmp_path):
        """바이너리 쓰레기 데이터(UTF-8 디코드 가능) → 새 파일로 복구되어야 한다.

        history.py의 except 절은 ParserError/EmptyDataError를 잡는다.
        UnicodeDecodeError는 잡지 않으므로, UTF-8 호환 손상 데이터를 사용한다.
        """
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"
        # UTF-8 로 디코드 가능하지만 CSV로는 파싱 불가한 쓰레기 텍스트
        history_path.write_text("!!!\x01\x02\x03garbage\nno\x00tabs\x00here\n", encoding="utf-8")

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert len(result) > 0, "복구 후 새 레코드가 기록되어야 한다"
        for col in ("date", "ticker", "source"):
            assert col in result.columns, f"복구 후 {col} 컬럼이 있어야 한다"

    def test_partial_corruption_bad_lines_skipped(self, tmp_path):
        """일부 손상된 라인은 on_bad_lines='skip' 으로 처리되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path, date="20240302")
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 정상 헤더 + 정상 행 + 손상 행(필드 수 초과) + 정상 행 혼합
        header = ",".join(HISTORY_COLS) + "\n"
        good_row = ",".join(
            str(_make_minimal_row(date="20240301").get(c, "")) for c in HISTORY_COLS
        ) + "\n"
        # 필드 수가 훨씬 많은 잘못된 행 (on_bad_lines='skip' 대상)
        bad_row = ",".join(["bad"] * (len(HISTORY_COLS) + 10)) + "\n"
        good_row2 = ",".join(
            str(_make_minimal_row(date="20240301", ticker="MSFT").get(c, "")) for c in HISTORY_COLS
        ) + "\n"

        history_path.write_text(
            header + good_row + bad_row + good_row2, encoding="utf-8-sig"
        )

        # 예외 없이 실행되어야 한다
        save_recommendations(**kwargs)

        # on_bad_lines='skip' 으로 읽어야 손상 행이 있어도 파싱 가능
        result = pd.read_csv(history_path, on_bad_lines="skip", encoding="utf-8-sig")
        assert len(result) > 0

    def test_missing_required_columns_triggers_recovery(self, tmp_path):
        """date/ticker/source 중 하나라도 없으면 새 파일로 복구되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 필수 컬럼(date, ticker, source) 중 source 누락
        pd.DataFrame(
            {"date": ["20240101"], "ticker": ["AAPL"], "composite_score": [80.0]}
        ).to_csv(history_path, index=False, encoding="utf-8-sig")

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert "source" in result.columns, "복구 후 source 컬럼이 있어야 한다"
        assert "date" in result.columns
        assert "ticker" in result.columns

    def test_completely_empty_file_recovery(self, tmp_path):
        """0바이트 빈 파일 → 새 파일로 복구되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"
        history_path.write_bytes(b"")  # 완전히 빈 파일

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert len(result) > 0

    def test_header_only_file_treated_as_valid(self, tmp_path):
        """헤더만 있고 데이터 없는 파일 → 새 레코드 추가되어야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        # 올바른 헤더만 있는 파일
        header_line = ",".join(HISTORY_COLS) + "\n"
        history_path.write_text(header_line, encoding="utf-8-sig")

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert len(result) > 0, "헤더만 있는 파일에 새 레코드가 추가되어야 한다"
        assert "AAPL" in result["ticker"].values

    def test_recovery_file_has_all_history_cols(self, tmp_path):
        """복구된 파일은 HISTORY_COLS를 모두 포함해야 한다."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"
        history_path.write_text("corrupted data without proper columns\n", encoding="utf-8-sig")

        save_recommendations(**kwargs)

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        for col in HISTORY_COLS:
            assert col in result.columns, f"복구 후 HISTORY_COLS의 {col}이 없다"

    def test_nonexistent_file_creates_new(self, tmp_path):
        """파일이 아예 없을 때 정상 생성되어야 한다 (기본 경로 검증)."""
        kwargs = _make_save_kwargs(tmp_path)
        history_path = kwargs["output_dir"] / "feedback" / "recommendation_history_US.csv"

        assert not history_path.exists()
        save_recommendations(**kwargs)
        assert history_path.exists()

        result = pd.read_csv(history_path, encoding="utf-8-sig")
        assert len(result) > 0
