"""_fetch_listing_with_retry 단위 테스트."""

from __future__ import annotations

import types
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetcher_kr import _fetch_listing_with_retry


class TestFetchListingWithRetry:
    """_fetch_listing_with_retry 재시도 로직 테스트."""

    def test_success_first_attempt(self):
        """첫 시도에 성공하면 즉시 반환."""
        fdr = MagicMock()
        fdr.StockListing.return_value = pd.DataFrame({"Name": ["A"]})
        result = _fetch_listing_with_retry(fdr, "KOSPI", max_retries=2, delay=0)
        assert len(result) == 1
        assert fdr.StockListing.call_count == 1

    def test_empty_then_success(self):
        """빈 응답 후 재시도하여 성공."""
        fdr = MagicMock()
        fdr.StockListing.side_effect = [
            pd.DataFrame(),
            pd.DataFrame({"Name": ["B"]}),
        ]
        result = _fetch_listing_with_retry(fdr, "KOSDAQ", max_retries=2, delay=0)
        assert len(result) == 1
        assert fdr.StockListing.call_count == 2

    def test_none_then_success(self):
        """None 응답 후 재시도하여 성공."""
        fdr = MagicMock()
        fdr.StockListing.side_effect = [None, pd.DataFrame({"Name": ["C"]})]
        result = _fetch_listing_with_retry(fdr, "KOSPI", max_retries=1, delay=0)
        assert len(result) == 1

    def test_all_empty_returns_empty(self):
        """모든 시도가 빈 응답이면 빈 DataFrame 반환."""
        fdr = MagicMock()
        fdr.StockListing.return_value = pd.DataFrame()
        result = _fetch_listing_with_retry(fdr, "KOSPI", max_retries=1, delay=0)
        assert result.empty
        assert fdr.StockListing.call_count == 2  # 1 + 1 retry

    def test_exception_retry_then_success(self):
        """예외 발생 후 재시도하여 성공."""
        fdr = MagicMock()
        fdr.StockListing.side_effect = [
            ConnectionError("timeout"),
            pd.DataFrame({"Name": ["D"]}),
        ]
        result = _fetch_listing_with_retry(fdr, "KOSPI", max_retries=1, delay=0)
        assert len(result) == 1

    def test_exception_all_retries_raises(self):
        """모든 재시도에서 예외 → 최종 예외 전파."""
        fdr = MagicMock()
        fdr.StockListing.side_effect = ConnectionError("network error")
        with pytest.raises(ConnectionError, match="network error"):
            _fetch_listing_with_retry(fdr, "KOSPI", max_retries=1, delay=0)
        assert fdr.StockListing.call_count == 2

    def test_zero_retries_no_retry(self):
        """max_retries=0이면 재시도 없이 즉시 실패."""
        fdr = MagicMock()
        fdr.StockListing.side_effect = RuntimeError("fail")
        with pytest.raises(RuntimeError):
            _fetch_listing_with_retry(fdr, "KOSPI", max_retries=0, delay=0)
        assert fdr.StockListing.call_count == 1
