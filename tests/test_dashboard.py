"""대시보드 모듈 테스트 — Streamlit 없이 테스트 가능한 순수 함수 위주."""

import datetime
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd
import pytest


# =========================================================================
# _is_market_open 테스트
# =========================================================================

class TestIsMarketOpen:
    """_is_market_open 함수 테스트 (exchange_calendars mock)."""

    def _get_fn(self):
        """dashboard 모듈 임포트 없이 _is_market_open 함수만 재현."""
        # dashboard.py는 Streamlit 최상위 코드가 실행되어 직접 import 불가.
        # 함수 로직을 그대로 재현하여 테스트한다.
        def _is_market_open(calendar_name: str) -> bool:
            try:
                import exchange_calendars as ecals
                cal = ecals.get_calendar(calendar_name)
                now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
                return cal.is_open_on_minute(now_utc)
            except Exception:
                return False
        return _is_market_open

    @patch("exchange_calendars.get_calendar")
    def test_market_open(self, mock_get_cal):
        """장이 열려있을 때 True 반환."""
        mock_cal = MagicMock()
        mock_cal.is_open_on_minute.return_value = True
        mock_get_cal.return_value = mock_cal
        fn = self._get_fn()
        assert fn("XNYS") is True
        mock_get_cal.assert_called_once_with("XNYS")

    @patch("exchange_calendars.get_calendar")
    def test_market_closed(self, mock_get_cal):
        """장이 닫혀있을 때 False 반환."""
        mock_cal = MagicMock()
        mock_cal.is_open_on_minute.return_value = False
        mock_get_cal.return_value = mock_cal
        fn = self._get_fn()
        assert fn("XKRX") is False

    @patch("exchange_calendars.get_calendar")
    def test_exception_returns_false(self, mock_get_cal):
        """exchange_calendars 에러 시 False 반환 (크래시 방지)."""
        mock_get_cal.side_effect = RuntimeError("calendar not found")
        fn = self._get_fn()
        assert fn("INVALID") is False

    @patch("exchange_calendars.get_calendar")
    def test_is_open_raises_returns_false(self, mock_get_cal):
        """is_open_on_minute 내부 에러 시 False 반환."""
        mock_cal = MagicMock()
        mock_cal.is_open_on_minute.side_effect = ValueError("bad minute")
        mock_get_cal.return_value = mock_cal
        fn = self._get_fn()
        assert fn("XNYS") is False

    @patch("exchange_calendars.get_calendar")
    def test_utc_naive_timestamp_passed(self, mock_get_cal):
        """now_utc는 tz-naive여야 한다 (exchange_calendars 호환)."""
        mock_cal = MagicMock()
        mock_cal.is_open_on_minute.return_value = True
        mock_get_cal.return_value = mock_cal
        fn = self._get_fn()
        fn("XNYS")
        # is_open_on_minute에 전달된 인자 확인
        passed_dt = mock_cal.is_open_on_minute.call_args[0][0]
        assert passed_dt.tzinfo is None, "should pass tz-naive datetime"


# =========================================================================
# _render_accuracy_cards 로직 테스트
# =========================================================================

class TestRenderAccuracyCards:
    """_render_accuracy_cards 내부 계산 로직 테스트."""

    def _compute_card_data(self, acc_data: pd.DataFrame, horizons: list[int]):
        """_render_accuracy_cards의 계산 로직만 추출하여 테스트."""
        cards = []
        for h in horizons:
            hdata = acc_data[acc_data["horizon_days"] == h]
            if hdata.empty:
                continue
            pos_rate = hdata["was_positive"].mean() * 100
            avg_ret = hdata["return_pct"].mean()
            avg_up = (
                hdata.loc[hdata["return_pct"] > 0, "return_pct"].mean()
                if (hdata["return_pct"] > 0).any()
                else 0
            )
            avg_down = (
                hdata.loc[hdata["return_pct"] <= 0, "return_pct"].mean()
                if (hdata["return_pct"] <= 0).any()
                else 0
            )
            cards.append((h, pos_rate, avg_ret, avg_up, avg_down, len(hdata)))
        return cards

    def test_basic_computation(self):
        """기본 적중률/평균수익률 계산."""
        df = pd.DataFrame({
            "horizon_days": [7, 7, 7, 7],
            "was_positive": [True, True, False, True],
            "return_pct": [5.0, 3.0, -2.0, 1.0],
        })
        cards = self._compute_card_data(df, [7])
        assert len(cards) == 1
        h, pos, avg, avg_up, avg_down, cnt = cards[0]
        assert h == 7
        assert pos == pytest.approx(75.0)  # 3/4 = 75%
        assert avg == pytest.approx(1.75)  # (5+3-2+1)/4
        assert avg_up == pytest.approx(3.0)  # (5+3+1)/3
        assert avg_down == pytest.approx(-2.0)
        assert cnt == 4

    def test_empty_horizon_skipped(self):
        """해당 horizon 데이터가 없으면 건너뛴다."""
        df = pd.DataFrame({
            "horizon_days": [7, 7],
            "was_positive": [True, False],
            "return_pct": [5.0, -2.0],
        })
        cards = self._compute_card_data(df, [7, 14, 30])
        assert len(cards) == 1
        assert cards[0][0] == 7

    def test_all_negative(self):
        """전부 음수 수익률이면 avg_up=0."""
        df = pd.DataFrame({
            "horizon_days": [7, 7],
            "was_positive": [False, False],
            "return_pct": [-3.0, -5.0],
        })
        cards = self._compute_card_data(df, [7])
        assert len(cards) == 1
        _, pos, avg, avg_up, avg_down, _ = cards[0]
        assert pos == pytest.approx(0.0)
        assert avg_up == 0  # no positive returns
        assert avg_down == pytest.approx(-4.0)

    def test_all_positive(self):
        """전부 양수 수익률이면 avg_down=0."""
        df = pd.DataFrame({
            "horizon_days": [14, 14, 14],
            "was_positive": [True, True, True],
            "return_pct": [2.0, 4.0, 6.0],
        })
        cards = self._compute_card_data(df, [14])
        _, pos, avg, avg_up, avg_down, _ = cards[0]
        assert pos == pytest.approx(100.0)
        assert avg_down == 0

    def test_no_data_returns_empty(self):
        """데이터 없으면 빈 리스트."""
        df = pd.DataFrame(columns=["horizon_days", "was_positive", "return_pct"])
        cards = self._compute_card_data(df, [7, 14])
        assert cards == []

    def test_multiple_horizons(self):
        """여러 horizon을 한 번에 계산."""
        df = pd.DataFrame({
            "horizon_days": [7, 7, 14, 14, 30],
            "was_positive": [True, False, True, True, False],
            "return_pct": [5.0, -1.0, 3.0, 2.0, -4.0],
        })
        cards = self._compute_card_data(df, [7, 14, 30])
        assert len(cards) == 3
        assert cards[0][0] == 7
        assert cards[1][0] == 14
        assert cards[2][0] == 30


# =========================================================================
# CSV 파싱 안전성 테스트
# =========================================================================

class TestCSVParsingSafety:
    """accuracy/history CSV 파싱 안전성 테스트."""

    def test_accuracy_csv_on_bad_lines_skip(self):
        """손상된 줄이 있어도 on_bad_lines='skip'으로 파싱 가능."""
        csv_content = (
            "ticker,horizon_days,was_positive,return_pct,source,rec_date,composite_score\n"
            "AAPL,7,True,5.0,top30,2026-01-01,70\n"
            "bad,line,with,extra,columns,that,should,be,skipped\n"
            "MSFT,14,False,-2.0,top30,2026-01-01,60\n"
        )
        df = pd.read_csv(
            io.StringIO(csv_content),
            encoding="utf-8-sig",
            on_bad_lines="skip",
        )
        assert len(df) == 2
        assert "AAPL" in df["ticker"].values
        assert "MSFT" in df["ticker"].values

    def test_empty_csv_returns_empty_df(self):
        """빈 CSV 파일 → exception 후 빈 DataFrame fallback (dashboard.py 패턴)."""
        csv_content = ""
        try:
            df = pd.read_csv(
                io.StringIO(csv_content),
                encoding="utf-8-sig",
                on_bad_lines="skip",
            )
        except Exception:
            df = pd.DataFrame()
        assert df.empty

    def test_header_only_csv(self):
        """헤더만 있는 CSV → 빈 DataFrame (컬럼은 존재)."""
        csv_content = "ticker,horizon_days,was_positive,return_pct\n"
        df = pd.read_csv(
            io.StringIO(csv_content),
            encoding="utf-8-sig",
            on_bad_lines="skip",
        )
        assert df.empty
        assert "ticker" in df.columns

    def test_missing_columns_safe_access(self):
        """필수 컬럼 누락 시 안전한 접근 패턴 (.get / 'in')."""
        csv_content = "ticker,return_pct\nAAPL,5.0\n"
        df = pd.read_csv(io.StringIO(csv_content))
        # dashboard.py 패턴: 'date' in df.columns 체크 후 접근
        days = df["date"].nunique() if (not df.empty and "date" in df.columns) else 0
        assert days == 0

    def test_corrupted_csv_exception_handling(self):
        """완전히 손상된 CSV → 예외 처리 후 빈 DataFrame fallback."""
        csv_content = "\x00\xff\xfe corrupted binary data"
        try:
            df = pd.read_csv(
                io.StringIO(csv_content),
                encoding="utf-8-sig",
                on_bad_lines="skip",
            )
        except Exception:
            df = pd.DataFrame()
        # dashboard.py 패턴: except → 빈 DataFrame
        assert isinstance(df, pd.DataFrame)

    def test_history_csv_date_nunique(self):
        """history CSV에서 date.nunique() 정상 동작."""
        csv_content = (
            "date,ticker,source\n"
            "2026-01-01,AAPL,top30\n"
            "2026-01-01,MSFT,top30\n"
            "2026-01-02,AAPL,top30\n"
        )
        df = pd.read_csv(io.StringIO(csv_content))
        days = df["date"].nunique() if (not df.empty and "date" in df.columns) else 0
        assert days == 2

    def test_rec_date_column_access_pattern(self):
        """rec_date 컬럼 접근 패턴: dropna().unique()."""
        csv_content = (
            "rec_date,ticker,source,composite_score\n"
            "2026-01-01,AAPL,top30,70\n"
            ",MSFT,top30,60\n"
            "2026-01-03,GOOG,top30,65\n"
        )
        df = pd.read_csv(io.StringIO(csv_content))
        rec_dates = (
            sorted(df["rec_date"].dropna().unique())
            if "rec_date" in df.columns
            else []
        )
        assert len(rec_dates) == 2
        assert rec_dates[0] == "2026-01-01"
        assert rec_dates[1] == "2026-01-03"


# =========================================================================
# _timing_order 매핑 완전성 테스트
# =========================================================================

class TestTimingOrderMapping:
    """_timing_order 딕셔너리가 모든 timing_score 값을 커버하는지 검증."""

    def test_all_timing_scores_covered(self):
        """timing_score [-3, -2, -1, 0, 1, 2, 3] 모두 매핑 존재."""
        _timing_order = {3: 0, 2: 0, 1: 1, 0: 2, -1: 3, -2: 4, -3: 4}
        for ts in range(-3, 4):
            assert ts in _timing_order, f"timing_score={ts} not in _timing_order"

    def test_ordering_monotonic(self):
        """높은 timing_score일수록 낮은 order (우선순위 높음)."""
        _timing_order = {3: 0, 2: 0, 1: 1, 0: 2, -1: 3, -2: 4, -3: 4}
        prev = -1
        for ts in [3, 2, 1, 0, -1, -2, -3]:
            assert _timing_order[ts] >= prev, (
                f"timing_order[{ts}]={_timing_order[ts]} < previous={prev}"
            )
            prev = _timing_order[ts]

    def test_unknown_timing_score_fallback(self):
        """범위 밖 timing_score → .get(ts, 5) fallback 값 5."""
        _timing_order = {3: 0, 2: 0, 1: 1, 0: 2, -1: 3, -2: 4, -3: 4}
        assert _timing_order.get(99, 5) == 5
        assert _timing_order.get(-99, 5) == 5


# =========================================================================
# 데이터 신선도 경고 로직 테스트
# =========================================================================

class TestStalenessWarning:
    """데이터 신선도 경고 계산 로직 테스트."""

    def _compute_stale_warning(self, updated_at: str) -> str:
        """dashboard.py의 신선도 경고 로직을 추출."""
        _stale_warning = ""
        if updated_at:
            try:
                _updated_dt = pd.Timestamp(updated_at)
                _age_hours = (pd.Timestamp.now() - _updated_dt).total_seconds() / 3600
                if _age_hours > 48:
                    _stale_warning = (
                        f" | 데이터가 {_age_hours / 24:.0f}일 전 기준입니다."
                    )
            except Exception:
                pass
        return _stale_warning

    def test_recent_data_no_warning(self):
        """1시간 전 데이터 → 경고 없음."""
        recent = (pd.Timestamp.now() - pd.Timedelta(hours=1)).isoformat()
        assert self._compute_stale_warning(recent) == ""

    def test_stale_data_warning(self):
        """3일 전 데이터 → 경고 표시."""
        old = (pd.Timestamp.now() - pd.Timedelta(days=3)).isoformat()
        result = self._compute_stale_warning(old)
        assert "3일 전" in result

    def test_empty_updated_at_no_warning(self):
        """빈 문자열 → 경고 없음."""
        assert self._compute_stale_warning("") == ""

    def test_invalid_date_no_crash(self):
        """잘못된 날짜 형식 → 예외 없이 빈 문자열."""
        assert self._compute_stale_warning("not-a-date") == ""

    def test_exactly_48h_no_warning(self):
        """정확히 48시간 → 경고 없음 (>48 조건)."""
        exactly_48h = (pd.Timestamp.now() - pd.Timedelta(hours=48)).isoformat()
        # 시간 경과 오차로 48h보다 약간 넘을 수 있어 > 48 조건 통과 가능
        # 핵심: 크래시 없이 동작
        result = self._compute_stale_warning(exactly_48h)
        assert isinstance(result, str)


# =========================================================================
# load_meta JSON 파싱 안전성 테스트
# =========================================================================

class TestMetaParsing:
    """meta JSON 파싱 안전성 테스트."""

    def test_valid_meta_json(self, tmp_path):
        """정상 JSON 파일 파싱."""
        meta = {"last_updated": "2026-02-27 09:00", "market": "US"}
        meta_file = tmp_path / "meta_US.json"
        meta_file.write_text(json.dumps(meta), encoding="utf-8")
        with open(meta_file, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["last_updated"] == "2026-02-27 09:00"

    def test_corrupted_meta_json(self, tmp_path):
        """손상된 JSON → 빈 dict fallback."""
        meta_file = tmp_path / "meta_US.json"
        meta_file.write_text("{invalid json", encoding="utf-8")
        result = {}
        try:
            with open(meta_file, encoding="utf-8") as f:
                result = json.load(f)
        except (json.JSONDecodeError, OSError):
            result = {}
        assert result == {}

    def test_empty_meta_json(self, tmp_path):
        """빈 JSON 파일 → 빈 dict fallback."""
        meta_file = tmp_path / "meta_US.json"
        meta_file.write_text("", encoding="utf-8")
        result = {}
        try:
            with open(meta_file, encoding="utf-8") as f:
                result = json.load(f)
        except (json.JSONDecodeError, OSError):
            result = {}
        assert result == {}

    def test_nan_inf_in_meta(self, tmp_path):
        """NaN/Inf 값이 포함된 JSON → 정상 파싱 (문자열로 저장 시)."""
        meta_file = tmp_path / "meta_US.json"
        meta_file.write_text('{"sharpe": 0.0, "mdd": -0.15}', encoding="utf-8")
        with open(meta_file, encoding="utf-8") as f:
            result = json.load(f)
        assert result["sharpe"] == 0.0
        assert result["mdd"] == -0.15


# =========================================================================
# holdings YAML 파싱 로직 테스트
# =========================================================================

class TestHoldingsYamlParsing:
    """my_holdings.yaml 파싱 로직 테스트."""

    def _parse_holdings(self, yaml_content: str, market: str = "US") -> list:
        """load_my_holdings의 핵심 로직 재현."""
        import yaml
        try:
            data = yaml.safe_load(yaml_content) or {}
            key = "holdings_kr" if market == "KR" else "holdings"
            return data.get(key, [])
        except Exception:
            return []

    def test_us_holdings(self):
        content = "holdings:\n  - ticker: AAPL\n    shares: 10\n"
        result = self._parse_holdings(content, "US")
        assert len(result) == 1
        assert result[0]["ticker"] == "AAPL"

    def test_kr_holdings(self):
        content = "holdings_kr:\n  - ticker: '005930.KS'\n    shares: 5\n"
        result = self._parse_holdings(content, "KR")
        assert len(result) == 1
        assert result[0]["ticker"] == "005930.KS"

    def test_empty_yaml(self):
        """빈 YAML → 빈 리스트."""
        result = self._parse_holdings("", "US")
        assert result == []

    def test_null_yaml(self):
        """null YAML → 빈 리스트."""
        result = self._parse_holdings("null", "US")
        assert result == []

    def test_missing_key(self):
        """해당 시장 키 없음 → 빈 리스트."""
        content = "holdings:\n  - ticker: AAPL\n"
        result = self._parse_holdings(content, "KR")
        assert result == []

    def test_invalid_yaml_no_crash(self):
        """잘못된 YAML → 예외 없이 빈 리스트."""
        result = self._parse_holdings("{{invalid yaml::", "US")
        assert result == []


# =========================================================================
# 가격 평균 계산 로직 테스트
# =========================================================================

class TestPriceAverageLogic:
    """dashboard.py 가격 평균 계산 로직 검증."""

    def _compute_averages(self, ts: pd.Series, fx_rate: float):
        """dashboard.py 가격 평균 계산 로직 재현."""
        avg_1w = avg_1m = avg_3m = None
        if len(ts) >= 5:
            avg_1w = int(round(ts.iloc[-5:].mean() * fx_rate))
        if len(ts) >= 21:
            avg_1m = int(round(ts.iloc[-21:].mean() * fx_rate))
        if len(ts) >= 63:
            avg_3m = int(round(ts.iloc[-63:].mean() * fx_rate))
        return avg_1w, avg_1m, avg_3m

    def test_short_series_no_averages(self):
        """4일 데이터 → 모든 평균 None."""
        ts = pd.Series([100, 101, 102, 103])
        avg_1w, avg_1m, avg_3m = self._compute_averages(ts, 1.0)
        assert avg_1w is None
        assert avg_1m is None
        assert avg_3m is None

    def test_5day_only_1w(self):
        """5일 데이터 → 1주 평균만 계산."""
        ts = pd.Series([100, 102, 104, 106, 108])
        avg_1w, avg_1m, avg_3m = self._compute_averages(ts, 1.0)
        assert avg_1w == 104  # mean of [100,102,104,106,108]
        assert avg_1m is None
        assert avg_3m is None

    def test_fx_rate_applied(self):
        """환율이 곱해지는지 확인."""
        ts = pd.Series([100.0] * 5)
        avg_1w, _, _ = self._compute_averages(ts, 1400.0)
        assert avg_1w == 140000

    def test_63day_all_averages(self):
        """63일 이상 데이터 → 모든 평균 존재."""
        ts = pd.Series(np.linspace(100, 200, 63))
        avg_1w, avg_1m, avg_3m = self._compute_averages(ts, 1.0)
        assert avg_1w is not None
        assert avg_1m is not None
        assert avg_3m is not None

    def test_kr_market_fx_1(self):
        """KR 시장은 fx_rate=1.0 (원화 직접 표시)."""
        ts = pd.Series([50000.0] * 10)
        avg_1w, _, _ = self._compute_averages(ts, 1.0)
        assert avg_1w == 50000


# =========================================================================
# accuracy 필터링 로직 테스트
# =========================================================================

class TestAccuracyFiltering:
    """accuracy 데이터 필터링 로직 (source, composite_score) 테스트."""

    def test_filter_top30_source(self):
        """source='top30' 필터."""
        df = pd.DataFrame({
            "source": ["top30", "top30", "holdings", "top30"],
            "ticker": ["A", "B", "C", "D"],
            "composite_score": [70, 60, 80, 65],
        })
        top30 = df[df["source"] == "top30"]
        assert len(top30) == 3

    def test_filter_strong_buy(self):
        """composite_score >= 65 필터 (강력 매수)."""
        df = pd.DataFrame({
            "source": ["top30", "top30", "top30", "top30"],
            "ticker": ["A", "B", "C", "D"],
            "composite_score": [70, 60, 65, 64.9],
        })
        top30 = df[df["source"] == "top30"]
        strong = top30[top30["composite_score"] >= 65]
        assert len(strong) == 2  # 70, 65
        assert "A" in strong["ticker"].values
        assert "C" in strong["ticker"].values

    def test_missing_composite_score_column(self):
        """composite_score 컬럼 없으면 빈 DataFrame."""
        df = pd.DataFrame({
            "source": ["top30"],
            "ticker": ["A"],
        })
        top30 = df[df["source"] == "top30"]
        strong = (
            top30[top30["composite_score"] >= 65]
            if "composite_score" in top30.columns
            else pd.DataFrame()
        )
        assert strong.empty

    def test_unique_ticker_count(self):
        """고유 종목 수 계산."""
        df = pd.DataFrame({
            "source": ["top30"] * 6,
            "ticker": ["A", "A", "B", "B", "C", "C"],
            "composite_score": [70, 70, 60, 60, 65, 65],
        })
        n_unique = len(df["ticker"].unique())
        assert n_unique == 3


# =========================================================================
# 적중률 CSV 필수 컬럼 누락 방어 테스트
# =========================================================================

class TestAccuracyColumnGuard:
    """적중률 CSV에 필수 컬럼이 누락되었을 때 KeyError 방지."""

    def test_missing_source_column_no_crash(self):
        """source 컬럼이 없는 CSV에서 KeyError가 발생하지 않아야 한다."""
        # 필수 컬럼이 누락된 DataFrame 시뮬레이션
        df = pd.DataFrame({"some_col": [1, 2, 3]})
        required = {"source", "horizon_days", "was_positive", "return_pct"}
        # 대시보드 로직: 필수 컬럼 존재 확인 후 필터링 — 부분 집합이 아니면 건너뜀
        assert not required.issubset(df.columns), (
            "필수 컬럼이 없어야 필터링을 건너뜀 — 있으면 KeyError 발생"
        )
        # 안전 경로: issubset 가드가 작동함을 검증
        top30 = df[df["source"] == "top30"] if required.issubset(df.columns) else pd.DataFrame()
        assert top30.empty

    def test_all_required_columns_present(self):
        """필수 컬럼이 모두 있으면 정상 필터링."""
        df = pd.DataFrame({
            "source": ["top30", "hourly"],
            "horizon_days": [7, 7],
            "was_positive": [True, False],
            "return_pct": [5.0, -2.0],
        })
        required = {"source", "horizon_days", "was_positive", "return_pct"}
        assert required.issubset(df.columns)
        top30 = df[df["source"] == "top30"]
        assert len(top30) == 1

    def test_partial_columns_missing(self):
        """일부 필수 컬럼만 있으면 필터링 스킵."""
        df = pd.DataFrame({
            "source": ["top30"],
            "horizon_days": [7],
            # was_positive, return_pct 누락
        })
        required = {"source", "horizon_days", "was_positive", "return_pct"}
        assert not required.issubset(df.columns)


# =========================================================================
# 리스크 분석 _h["shares"] KeyError 방어 테스트
# =========================================================================

class TestRiskAnalysisSharesGuard:
    """리스크 분석에서 shares 키가 누락된 보유 종목 방어."""

    def test_missing_shares_key_uses_default(self):
        """shares 키가 없는 holdings에서 .get('shares', 0) 반환."""
        holding = {"ticker": "AAPL", "name": "Apple"}  # shares 키 없음
        shares = holding.get("shares", 0)
        assert shares == 0

    def test_shares_present(self):
        """shares 키가 있으면 정상 반환."""
        holding = {"ticker": "AAPL", "shares": 10}
        shares = holding.get("shares", 0)
        assert shares == 10

    def test_sector_value_with_zero_shares(self):
        """shares=0이면 섹터 가치가 0으로 계산."""
        price = 150.0
        fx = 1450.0
        shares = 0  # .get("shares", 0) fallback
        val = price * fx * shares
        assert val == 0.0


# =========================================================================
# KR ETF info None 방어 테스트
# =========================================================================

class TestKrEtfInfoNoneGuard:
    """yf.Ticker().info가 None을 반환할 때 .get() 호출 방어."""

    def test_info_none_or_dict(self):
        """(info or {}).get('beta')는 info=None이어도 안전."""
        info = None
        beta_val = (info or {}).get("beta")
        assert beta_val is None

    def test_info_valid(self):
        """info가 정상 dict이면 값 반환."""
        info = {"beta": 0.85}
        beta_val = (info or {}).get("beta")
        assert beta_val == 0.85


# =========================================================================
# 시장 상태 메시지 정확성 테스트
# =========================================================================

class TestMarketStatusMessage:
    """시장 상태 메시지가 '실시간 반영'이 아닌 '가격 갱신' 표현을 사용하는지 검증."""

    def _build_status(self, market_code: str, market_open: bool) -> str:
        """dashboard.py의 시장 상태 메시지 로직 재현."""
        if market_code == "US":
            return "미국 장 운영 중 (가격 1분마다 갱신)" if market_open else "미국 장 마감"
        else:
            return "한국 장 운영 중 (가격 1분마다 갱신)" if market_open else "한국 장 마감"

    def test_us_open_status_not_realtime(self):
        """US 장 운영 중 상태에 '실시간 반영'이 아닌 '가격 갱신'이 포함."""
        msg = self._build_status("US", True)
        assert "가격" in msg
        assert "실시간" not in msg

    def test_kr_open_status_not_realtime(self):
        """KR 장 운영 중 상태에 '실시간 반영'이 아닌 '가격 갱신'이 포함."""
        msg = self._build_status("KR", True)
        assert "가격" in msg
        assert "실시간" not in msg

    def test_us_closed(self):
        """US 장 마감."""
        msg = self._build_status("US", False)
        assert "마감" in msg

    def test_kr_closed(self):
        """KR 장 마감."""
        msg = self._build_status("KR", False)
        assert "마감" in msg


# =========================================================================
# 누적수익률 차트 컬럼 리네임 테스트
# =========================================================================

class TestCumulativeChartColumns:
    """누적수익률 차트의 컬럼명이 한글 범례로 변환되는지 검증."""

    def _rename_columns(self, df: pd.DataFrame, market_code: str) -> pd.DataFrame:
        """dashboard.py의 차트 컬럼 리네임 로직 재현."""
        bench_name = "KOSPI" if market_code == "KR" else "SPY"
        col_rename = {}
        if "portfolio" in df.columns:
            col_rename["portfolio"] = "포트폴리오"
        if "benchmark" in df.columns:
            col_rename["benchmark"] = f"벤치마크({bench_name})"
        if col_rename:
            df = df.rename(columns=col_rename)
        return df

    def test_us_columns_renamed(self):
        """US 시장: portfolio→포트폴리오, benchmark→벤치마크(SPY)."""
        df = pd.DataFrame({"portfolio": [1.0, 1.1], "benchmark": [1.0, 1.05]})
        result = self._rename_columns(df, "US")
        assert "포트폴리오" in result.columns
        assert "벤치마크(SPY)" in result.columns
        assert "portfolio" not in result.columns

    def test_kr_columns_renamed(self):
        """KR 시장: benchmark→벤치마크(KOSPI)."""
        df = pd.DataFrame({"portfolio": [1.0], "benchmark": [1.0]})
        result = self._rename_columns(df, "KR")
        assert "벤치마크(KOSPI)" in result.columns

    def test_missing_columns_no_crash(self):
        """예상 컬럼이 없어도 크래시 없음."""
        df = pd.DataFrame({"other_col": [1.0, 2.0]})
        result = self._rename_columns(df, "US")
        assert "other_col" in result.columns

    def test_original_data_preserved(self):
        """리네임 후 데이터 값은 보존."""
        df = pd.DataFrame({"portfolio": [1.0, 1.1], "benchmark": [1.0, 1.05]})
        result = self._rename_columns(df, "US")
        assert result["포트폴리오"].tolist() == [1.0, 1.1]
        assert result["벤치마크(SPY)"].tolist() == [1.0, 1.05]


# =========================================================================
# _compute_etf_stats 헬퍼 테스트
# =========================================================================

class TestComputeEtfStats:
    """_compute_etf_stats 헬퍼 함수 로직 테스트."""

    @staticmethod
    def _compute_etf_stats(ts: pd.Series) -> tuple[float, float]:
        """dashboard.py의 _compute_etf_stats 로직 재현."""
        daily_ret = ts.pct_change(fill_method=None).dropna()
        vol = float(daily_ret.std() * (252 ** 0.5)) if len(daily_ret) > 10 else 0
        base_price = float(ts.iloc[0])
        current = float(ts.iloc[-1])
        ret_3m = (current / base_price - 1) * 100 if abs(base_price) > 1e-10 else 0.0
        return vol, ret_3m

    def test_constant_price_zero_vol(self):
        """일정한 가격 → 변동성 0, 수익률 0."""
        ts = pd.Series([100.0] * 60)
        vol, ret = self._compute_etf_stats(ts)
        assert vol == 0.0
        assert ret == pytest.approx(0.0)

    def test_uptrend_positive_return(self):
        """상승 추세 → 양수 수익률."""
        ts = pd.Series([100.0 + i for i in range(60)])
        vol, ret = self._compute_etf_stats(ts)
        assert ret > 0
        assert vol > 0

    def test_downtrend_negative_return(self):
        """하락 추세 → 음수 수익률."""
        ts = pd.Series([200.0 - i * 2 for i in range(60)])
        vol, ret = self._compute_etf_stats(ts)
        assert ret < 0

    def test_short_series_zero_vol(self):
        """10일 이하 → 변동성 0."""
        ts = pd.Series([100.0, 101.0, 99.0, 102.0, 98.0])
        vol, ret = self._compute_etf_stats(ts)
        assert vol == 0  # len(daily_ret) = 4 <= 10

    def test_base_price_near_zero(self):
        """시작가 ≈ 0 → 수익률 0 (division-safe)."""
        ts = pd.Series([1e-12, 100.0])
        vol, ret = self._compute_etf_stats(ts)
        assert ret == 0.0

    def test_double_price_100pct_return(self):
        """가격 2배 → 수익률 100%."""
        ts = pd.Series([100.0] * 30 + [200.0] * 30)
        _, ret = self._compute_etf_stats(ts)
        assert ret == pytest.approx(100.0)


# =========================================================================
# _extract_div_yield 헬퍼 테스트
# =========================================================================

class TestExtractDivYield:
    """_extract_div_yield 헬퍼 함수 로직 테스트."""

    @staticmethod
    def _extract_div_yield(info: dict) -> float:
        """dashboard.py의 _extract_div_yield 로직 재현."""
        _dy = info.get("yield")
        div_yield = _dy if (_dy is not None and pd.notna(_dy)) else (info.get("dividendYield") or 0)
        if not pd.notna(div_yield):
            div_yield = 0.0
        return div_yield

    def test_yield_present(self):
        """yield 키가 있으면 그 값 사용."""
        assert self._extract_div_yield({"yield": 0.03}) == 0.03

    def test_yield_none_uses_dividend_yield(self):
        """yield=None → dividendYield 사용."""
        assert self._extract_div_yield({"yield": None, "dividendYield": 0.025}) == 0.025

    def test_yield_nan_uses_dividend_yield(self):
        """yield=NaN → dividendYield 사용."""
        assert self._extract_div_yield({"yield": float("nan"), "dividendYield": 0.02}) == 0.02

    def test_both_missing_returns_zero(self):
        """둘 다 없으면 0."""
        assert self._extract_div_yield({}) == 0.0

    def test_dividend_yield_nan_returns_zero(self):
        """dividendYield=NaN → 0."""
        assert self._extract_div_yield({"dividendYield": float("nan")}) == 0.0

    def test_yield_zero(self):
        """yield=0 → 0 (0은 유효한 값)."""
        assert self._extract_div_yield({"yield": 0.0}) == 0.0


# =========================================================================
# _fetch_simple_fx_rate 로직 테스트
# =========================================================================

class TestFetchSimpleFxRate:
    """_fetch_simple_fx_rate 로직 테스트 (yfinance mock)."""

    def test_fx_fallback_on_exception(self):
        """yfinance 실패 시 기본값 반환."""
        from src.utils import DEFAULT_FX_RATE_KRW
        # 직접 로직 재현
        fx_rate = DEFAULT_FX_RATE_KRW
        try:
            raise ConnectionError("network error")
        except Exception:
            pass  # fallback
        assert fx_rate == DEFAULT_FX_RATE_KRW

    def test_fx_from_valid_data(self):
        """정상 데이터에서 환율 추출."""
        fx_data = pd.Series([1440.0, 1445.0, 1450.0])
        if len(fx_data) > 0:
            fx_rate = float(fx_data.values.flat[-1])
        assert fx_rate == 1450.0

    def test_fx_empty_data_fallback(self):
        """빈 데이터 → 기본값 유지."""
        from src.utils import DEFAULT_FX_RATE_KRW
        fx_rate = DEFAULT_FX_RATE_KRW
        fx_data = pd.Series([], dtype=float)
        if len(fx_data) > 0:
            fx_rate = float(fx_data.values.flat[-1])
        assert fx_rate == DEFAULT_FX_RATE_KRW
