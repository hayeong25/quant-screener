"""US 데이터 수집 모듈(src/data/fetcher.py) 테스트.

DataFetcher의 fetch_sp500_tickers, fetch_financials, fetch_price_history 함수에 대해
외부 API 호출을 mock으로 대체하여 정상/빈/엣지 케이스를 검증한다.
"""

import io
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.data.fetcher import DataFetcher


# ─────────────────────────────────────────────────────────────
# 공통 헬퍼
# ─────────────────────────────────────────────────────────────
@pytest.fixture
def fetcher(tmp_path):
    """테스트용 DataFetcher (임시 settings.yaml)."""
    cfg = tmp_path / "settings.yaml"
    cfg.write_text("api:\n  request_delay: 0\n  max_retries: 1\n", encoding="utf-8")
    return DataFetcher(config_path=str(cfg))


@pytest.fixture
def fetcher_no_delay(tmp_path):
    """request_delay 없는 DataFetcher."""
    cfg = tmp_path / "settings.yaml"
    cfg.write_text("api: {}\n", encoding="utf-8")
    return DataFetcher(config_path=str(cfg))


# ─────────────────────────────────────────────────────────────
# fetch_sp500_tickers
# ─────────────────────────────────────────────────────────────
class TestFetchSP500Tickers:
    """S&P 500 티커 목록 수집 테스트."""

    SP500_HTML = """
    <html><body>
    <table id="constituents">
      <thead><tr><th>Symbol</th><th>Security</th></tr></thead>
      <tbody>
        <tr><td>AAPL</td><td>Apple Inc.</td></tr>
        <tr><td>MSFT</td><td>Microsoft Corp.</td></tr>
        <tr><td>BRK.B</td><td>Berkshire Hathaway</td></tr>
      </tbody>
    </table>
    </body></html>
    """

    @patch("urllib.request.urlopen")
    def test_normal_tickers(self, mock_urlopen, fetcher):
        """정상 응답 시 티커 리스트 반환."""
        mock_resp = MagicMock()
        mock_resp.read.return_value = self.SP500_HTML.encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        tickers = fetcher.fetch_sp500_tickers()
        assert "AAPL" in tickers
        assert "MSFT" in tickers
        # BRK.B → BRK-B 변환 확인
        assert "BRK-B" in tickers
        assert "BRK.B" not in tickers
        assert len(tickers) == 3

    @patch("urllib.request.urlopen")
    def test_dot_to_dash_conversion(self, mock_urlopen, fetcher):
        """심볼의 점(.)이 대시(-)로 변환된다."""
        html = """
        <html><body>
        <table><thead><tr><th>Symbol</th></tr></thead>
        <tbody><tr><td>BF.B</td></tr></tbody>
        </table></body></html>
        """
        mock_resp = MagicMock()
        mock_resp.read.return_value = html.encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        tickers = fetcher.fetch_sp500_tickers()
        assert tickers == ["BF-B"]

    @patch("urllib.request.urlopen")
    def test_network_error_propagates(self, mock_urlopen, fetcher):
        """네트워크 에러 시 예외 전파."""
        from urllib.error import URLError
        mock_urlopen.side_effect = URLError("Connection refused")

        with pytest.raises(URLError):
            fetcher.fetch_sp500_tickers()

    @patch("urllib.request.urlopen")
    def test_user_agent_header(self, mock_urlopen, fetcher):
        """User-Agent 헤더가 포함되어야 한다 (403 방지)."""
        mock_resp = MagicMock()
        mock_resp.read.return_value = (
            "<html><body><table><thead><tr><th>Symbol</th></tr></thead>"
            "<tbody><tr><td>AAPL</td></tr></tbody></table></body></html>"
        ).encode("utf-8")
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        fetcher.fetch_sp500_tickers()

        # urlopen은 Request 객체를 받아야 함
        call_args = mock_urlopen.call_args
        req_obj = call_args[0][0]
        assert hasattr(req_obj, "get_header")
        assert req_obj.get_header("User-agent") is not None


# ─────────────────────────────────────────────────────────────
# fetch_financials
# ─────────────────────────────────────────────────────────────
class TestFetchFinancials:
    """재무 데이터 수집 테스트."""

    @patch("src.data.fetcher.yf.Ticker")
    @patch("src.data.fetcher.time.sleep")
    def test_normal_financials(self, mock_sleep, mock_ticker_cls, fetcher):
        """정상 재무 데이터 반환."""
        mock_stock = MagicMock()
        mock_stock.financials = pd.DataFrame({"Revenue": [1e9]})
        mock_stock.balance_sheet = pd.DataFrame({"TotalAssets": [5e9]})
        mock_stock.cashflow = pd.DataFrame({"FreeCashFlow": [2e8]})
        mock_stock.info = {"marketCap": 2e12, "sector": "Technology"}
        mock_ticker_cls.return_value = mock_stock

        result = fetcher.fetch_financials("AAPL")

        assert "income_stmt" in result
        assert "balance_sheet" in result
        assert "cashflow" in result
        assert "info" in result
        assert result["info"]["sector"] == "Technology"
        mock_ticker_cls.assert_called_once_with("AAPL")

    @patch("src.data.fetcher.yf.Ticker")
    @patch("src.data.fetcher.time.sleep")
    def test_request_delay_applied(self, mock_sleep, mock_ticker_cls, fetcher):
        """request_delay 설정이 적용된다."""
        mock_stock = MagicMock()
        mock_stock.financials = pd.DataFrame()
        mock_stock.balance_sheet = pd.DataFrame()
        mock_stock.cashflow = pd.DataFrame()
        mock_stock.info = {}
        mock_ticker_cls.return_value = mock_stock

        fetcher.fetch_financials("MSFT")
        mock_sleep.assert_called_once_with(0)  # settings에 delay=0

    @patch("src.data.fetcher.yf.Ticker")
    @patch("src.data.fetcher.time.sleep")
    def test_default_delay(self, mock_sleep, mock_ticker_cls, fetcher_no_delay):
        """request_delay 미설정 시 기본값 0.5초."""
        mock_stock = MagicMock()
        mock_stock.financials = pd.DataFrame()
        mock_stock.balance_sheet = pd.DataFrame()
        mock_stock.cashflow = pd.DataFrame()
        mock_stock.info = {}
        mock_ticker_cls.return_value = mock_stock

        fetcher_no_delay.fetch_financials("GOOG")
        mock_sleep.assert_called_once_with(0.5)

    @patch("src.data.fetcher.yf.Ticker")
    @patch("src.data.fetcher.time.sleep")
    def test_empty_financials(self, mock_sleep, mock_ticker_cls, fetcher):
        """빈 재무 데이터 반환."""
        mock_stock = MagicMock()
        mock_stock.financials = pd.DataFrame()
        mock_stock.balance_sheet = pd.DataFrame()
        mock_stock.cashflow = pd.DataFrame()
        mock_stock.info = {}
        mock_ticker_cls.return_value = mock_stock

        result = fetcher.fetch_financials("INVALID")
        assert result["income_stmt"].empty
        assert result["balance_sheet"].empty
        assert result["info"] == {}

    @patch("src.data.fetcher.yf.Ticker")
    @patch("src.data.fetcher.time.sleep")
    def test_info_none_returns_none(self, mock_sleep, mock_ticker_cls, fetcher):
        """info가 None인 경우."""
        mock_stock = MagicMock()
        mock_stock.financials = pd.DataFrame()
        mock_stock.balance_sheet = pd.DataFrame()
        mock_stock.cashflow = pd.DataFrame()
        mock_stock.info = None
        mock_ticker_cls.return_value = mock_stock

        result = fetcher.fetch_financials("DELISTED")
        assert result["info"] is None


# ─────────────────────────────────────────────────────────────
# fetch_price_history
# ─────────────────────────────────────────────────────────────
class TestFetchPriceHistory:
    """가격 데이터 수집 테스트."""

    @patch("src.data.fetcher.yf.download")
    def test_normal_download(self, mock_download, fetcher):
        """정상 가격 데이터 다운로드."""
        dates = pd.date_range("2025-01-01", periods=5, freq="B")
        mock_data = pd.DataFrame(
            {"Close": [150, 151, 152, 153, 154]},
            index=dates,
        )
        mock_download.return_value = mock_data

        result = fetcher.fetch_price_history(["AAPL"], period="1y")
        mock_download.assert_called_once_with(
            ["AAPL"], period="1y", group_by="ticker", auto_adjust=True, timeout=30,
        )
        assert len(result) == 5

    @patch("src.data.fetcher.yf.download")
    def test_multiple_tickers(self, mock_download, fetcher):
        """복수 종목 다운로드."""
        dates = pd.date_range("2025-01-01", periods=3, freq="B")
        arrays = [
            ["AAPL", "AAPL", "MSFT", "MSFT"],
            ["Close", "Volume", "Close", "Volume"],
        ]
        tuples = list(zip(*arrays))
        index = pd.MultiIndex.from_tuples(tuples)
        mock_data = pd.DataFrame(
            [[150, 1e6, 400, 2e6]] * 3,
            index=dates,
            columns=index,
        )
        mock_download.return_value = mock_data

        result = fetcher.fetch_price_history(["AAPL", "MSFT"], period="5y")
        assert result.shape == (3, 4)

    @patch("src.data.fetcher.yf.download")
    def test_empty_ticker_list(self, mock_download, fetcher):
        """빈 티커 리스트."""
        mock_download.return_value = pd.DataFrame()

        result = fetcher.fetch_price_history([], period="1y")
        assert result.empty

    @patch("src.data.fetcher.yf.download")
    def test_default_period(self, mock_download, fetcher):
        """기본 period = 10y."""
        mock_download.return_value = pd.DataFrame()

        fetcher.fetch_price_history(["AAPL"])
        mock_download.assert_called_once_with(
            ["AAPL"], period="10y", group_by="ticker", auto_adjust=True, timeout=30,
        )

    @patch("src.data.fetcher.yf.download")
    def test_download_exception_propagates(self, mock_download, fetcher):
        """yf.download 예외 전파."""
        mock_download.side_effect = Exception("Rate limit exceeded")

        with pytest.raises(Exception, match="Rate limit"):
            fetcher.fetch_price_history(["AAPL"])


# ─────────────────────────────────────────────────────────────
# DataFetcher 초기화
# ─────────────────────────────────────────────────────────────
class TestDataFetcherInit:
    """DataFetcher 생성자 테스트."""

    def test_empty_yaml(self, tmp_path):
        """빈 YAML 파일 → api={} 기본값."""
        cfg = tmp_path / "empty.yaml"
        cfg.write_text("", encoding="utf-8")
        fetcher = DataFetcher(config_path=str(cfg))
        assert fetcher._cfg == {}

    def test_missing_api_section(self, tmp_path):
        """api 섹션 없는 YAML."""
        cfg = tmp_path / "no_api.yaml"
        cfg.write_text("database:\n  path: test.db\n", encoding="utf-8")
        fetcher = DataFetcher(config_path=str(cfg))
        assert fetcher._cfg == {}

    def test_file_not_found(self):
        """설정 파일 없음 → FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            DataFetcher(config_path="/nonexistent/settings.yaml")
