"""DART 재무데이터 수집 모듈 테스트."""

import os
import pytest
from unittest.mock import patch

from src.data.fetcher_dart import DartFetcher


@pytest.fixture
def fetcher():
    """DartFetcher 인스턴스 (API 키 mock)."""
    with patch.dict(os.environ, {"DART_API_KEY": "test_key"}):
        f = DartFetcher()
    return f


class TestParseAmount:
    """_parse_amount 금액 파싱 테스트."""

    def test_standard_number(self, fetcher):
        assert fetcher._parse_amount("1,234,567") == 1234567.0

    def test_negative_number(self, fetcher):
        assert fetcher._parse_amount("-1,234") == -1234.0

    def test_empty_string(self, fetcher):
        assert fetcher._parse_amount("") is None

    def test_dash(self, fetcher):
        assert fetcher._parse_amount("-") is None

    def test_none(self, fetcher):
        assert fetcher._parse_amount(None) is None

    def test_invalid(self, fetcher):
        assert fetcher._parse_amount("abc") is None

    def test_zero(self, fetcher):
        assert fetcher._parse_amount("0") == 0.0

    def test_whitespace(self, fetcher):
        assert fetcher._parse_amount("  ") is None


class TestExtractMetrics:
    """_extract_metrics DART 재무제표 파싱 테스트."""

    def test_full_response(self, fetcher):
        items = [
            {"account_nm": "매출액", "thstrm_amount": "1,000,000", "frmtrm_amount": "800,000"},
            {"account_nm": "영업이익", "thstrm_amount": "200,000", "frmtrm_amount": "150,000"},
            {"account_nm": "당기순이익", "thstrm_amount": "100,000", "frmtrm_amount": "-50,000"},
            {"account_nm": "자산총계", "thstrm_amount": "5,000,000", "frmtrm_amount": "4,500,000"},
        ]
        result = fetcher._extract_metrics(items)
        assert result["revenue"] == 1000000.0
        assert result["revenue_prev"] == 800000.0
        assert result["operating_income"] == 200000.0
        assert result["net_income_prev"] == -50000.0
        assert result["total_assets"] == 5000000.0

    def test_empty_list(self, fetcher):
        assert fetcher._extract_metrics([]) == {}

    def test_unknown_account(self, fetcher):
        items = [{"account_nm": "기타수익", "thstrm_amount": "999"}]
        assert fetcher._extract_metrics(items) == {}

    def test_duplicate_account_first_wins(self, fetcher):
        items = [
            {"account_nm": "매출액", "thstrm_amount": "1,000", "frmtrm_amount": "500"},
            {"account_nm": "매출액", "thstrm_amount": "2,000", "frmtrm_amount": "999"},
        ]
        result = fetcher._extract_metrics(items)
        assert result["revenue"] == 1000.0  # 첫 번째 값

    def test_missing_prev(self, fetcher):
        items = [
            {"account_nm": "부채총계", "thstrm_amount": "2,000,000"},
        ]
        result = fetcher._extract_metrics(items)
        assert result["total_liabilities"] == 2000000.0
        assert "total_liabilities_prev" not in result

    def test_invalid_amount_skipped(self, fetcher):
        items = [
            {"account_nm": "매출액", "thstrm_amount": "-", "frmtrm_amount": "100"},
        ]
        result = fetcher._extract_metrics(items)
        assert "revenue" not in result
        assert result["revenue_prev"] == 100.0
