"""한국 주식 유니버스 수집 모듈 (fetcher_kr) 테스트."""

import pandas as pd
import pytest
from unittest.mock import patch, MagicMock


class TestFetchKoreanUniverse:
    """fetch_korean_universe 함수 테스트."""

    def _make_listing_df(self, records):
        """StockListing 반환용 DataFrame을 생성한다."""
        return pd.DataFrame(records)

    def _make_desc_df(self, records):
        """KRX-DESC 반환용 DataFrame을 생성한다."""
        return pd.DataFrame(records)

    @patch("src.data.fetcher_kr.fdr", create=True)
    def test_basic_kospi_kosdaq(self, mock_fdr_unused):
        """KOSPI + KOSDAQ 종목이 정상적으로 합쳐지는지 확인."""
        desc_df = self._make_desc_df([
            {"Code": "005930", "Sector": "반도체"},
            {"Code": "000660", "Sector": "반도체"},
            {"Code": "035720", "Sector": "소프트웨어"},
        ])
        kospi_df = self._make_listing_df([
            {"Code": "005930", "Name": "삼성전자", "Marcap": 500_000_000},
            {"Code": "000660", "Name": "SK하이닉스", "Marcap": 100_000_000},
        ])
        kosdaq_df = self._make_listing_df([
            {"Code": "035720", "Name": "카카오게임즈", "Marcap": 50_000_000},
        ])

        with patch("FinanceDataReader.StockListing") as mock_listing:
            mock_listing.side_effect = lambda market: {
                "KRX-DESC": desc_df,
                "KOSPI": kospi_df,
                "KOSDAQ": kosdaq_df,
            }[market]

            from src.data.fetcher_kr import fetch_korean_universe
            tickers, name_map, sector_map = fetch_korean_universe(
                kospi_top_n=10, kosdaq_top_n=10
            )

        assert "005930.KS" in tickers
        assert "000660.KS" in tickers
        assert "035720.KQ" in tickers
        assert len(tickers) == 3
        assert name_map["005930.KS"] == "삼성전자"
        assert sector_map["005930.KS"] == "반도체"
        assert sector_map["035720.KQ"] == "소프트웨어"

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_kospi_top_n_limits(self, mock_listing, mock_sleep):
        """kospi_top_n 제한이 적용되는지 확인."""
        desc_df = self._make_desc_df([])
        kospi_df = self._make_listing_df([
            {"Code": f"{i:06d}", "Name": f"종목{i}", "Marcap": (100 - i) * 1_000_000}
            for i in range(1, 21)
        ])
        kosdaq_df = self._make_listing_df([])
        kosdaq_df["Marcap"] = pd.Series(dtype=float)

        mock_listing.side_effect = lambda market: {
            "KRX-DESC": desc_df,
            "KOSPI": kospi_df,
            "KOSDAQ": kosdaq_df,
        }[market]

        from src.data.fetcher_kr import fetch_korean_universe
        tickers, name_map, sector_map = fetch_korean_universe(
            kospi_top_n=5, kosdaq_top_n=5
        )

        assert len(tickers) == 5

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_zero_marcap_excluded(self, mock_listing, mock_sleep):
        """시가총액이 0인 종목은 제외된다."""
        desc_df = self._make_desc_df([])
        kospi_df = self._make_listing_df([
            {"Code": "005930", "Name": "삼성전자", "Marcap": 500_000_000},
            {"Code": "999999", "Name": "상장폐지예정", "Marcap": 0},
        ])
        kosdaq_df = self._make_listing_df([])
        kosdaq_df["Marcap"] = pd.Series(dtype=float)

        mock_listing.side_effect = lambda market: {
            "KRX-DESC": desc_df,
            "KOSPI": kospi_df,
            "KOSDAQ": kosdaq_df,
        }[market]

        from src.data.fetcher_kr import fetch_korean_universe
        tickers, _, _ = fetch_korean_universe(kospi_top_n=10, kosdaq_top_n=10)

        assert len(tickers) == 1
        assert "999999.KS" not in tickers

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_missing_sector_not_in_sector_map(self, mock_listing, mock_sleep):
        """KRX-DESC에 없는 종목은 sector_map에 포함되지 않는다."""
        desc_df = self._make_desc_df([
            {"Code": "005930", "Sector": "반도체"},
        ])
        kospi_df = self._make_listing_df([
            {"Code": "005930", "Name": "삼성전자", "Marcap": 500_000_000},
            {"Code": "000660", "Name": "SK하이닉스", "Marcap": 100_000_000},
        ])
        kosdaq_df = self._make_listing_df([])
        kosdaq_df["Marcap"] = pd.Series(dtype=float)

        mock_listing.side_effect = lambda market: {
            "KRX-DESC": desc_df,
            "KOSPI": kospi_df,
            "KOSDAQ": kosdaq_df,
        }[market]

        from src.data.fetcher_kr import fetch_korean_universe
        _, _, sector_map = fetch_korean_universe(kospi_top_n=10, kosdaq_top_n=10)

        assert "005930.KS" in sector_map
        assert "000660.KS" not in sector_map

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_empty_desc_sector_and_code(self, mock_listing, mock_sleep):
        """KRX-DESC에 빈 Code/Sector가 있으면 무시된다."""
        desc_df = self._make_desc_df([
            {"Code": "", "Sector": "반도체"},
            {"Code": "005930", "Sector": ""},
            {"Code": "000660", "Sector": "반도체"},
        ])
        kospi_df = self._make_listing_df([
            {"Code": "005930", "Name": "삼성전자", "Marcap": 500_000_000},
            {"Code": "000660", "Name": "SK하이닉스", "Marcap": 100_000_000},
        ])
        kosdaq_df = self._make_listing_df([])
        kosdaq_df["Marcap"] = pd.Series(dtype=float)

        mock_listing.side_effect = lambda market: {
            "KRX-DESC": desc_df,
            "KOSPI": kospi_df,
            "KOSDAQ": kosdaq_df,
        }[market]

        from src.data.fetcher_kr import fetch_korean_universe
        _, _, sector_map = fetch_korean_universe(kospi_top_n=10, kosdaq_top_n=10)

        # 빈 Code/Sector 행은 매핑되지 않아야 함
        assert "005930.KS" not in sector_map  # Sector가 빈 문자열
        assert "000660.KS" in sector_map

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_kospi_failure_still_returns_kosdaq(self, mock_listing, mock_sleep):
        """KOSPI 수집 실패 시에도 KOSDAQ 종목이 반환된다."""
        desc_df = self._make_desc_df([])
        kosdaq_df = self._make_listing_df([
            {"Code": "035720", "Name": "카카오게임즈", "Marcap": 50_000_000},
        ])

        call_count = 0

        def side_effect(market):
            nonlocal call_count
            if market == "KRX-DESC":
                return desc_df
            if market == "KOSPI":
                raise RuntimeError("API 오류")
            return kosdaq_df

        mock_listing.side_effect = side_effect

        from src.data.fetcher_kr import fetch_korean_universe
        tickers, name_map, _ = fetch_korean_universe(kospi_top_n=10, kosdaq_top_n=10)

        assert len(tickers) == 1
        assert "035720.KQ" in tickers

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_both_fail_returns_empty(self, mock_listing, mock_sleep):
        """KOSPI, KOSDAQ 모두 실패 시 빈 리스트를 반환한다."""
        desc_df = self._make_desc_df([])

        def side_effect(market):
            if market == "KRX-DESC":
                return desc_df
            raise RuntimeError("API 오류")

        mock_listing.side_effect = side_effect

        from src.data.fetcher_kr import fetch_korean_universe
        tickers, name_map, sector_map = fetch_korean_universe()

        assert tickers == []
        assert name_map == {}
        assert sector_map == {}

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_krx_desc_failure_graceful(self, mock_listing, mock_sleep):
        """KRX-DESC 수집 실패 시에도 종목은 수집되고 섹터만 비어있다."""
        kospi_df = self._make_listing_df([
            {"Code": "005930", "Name": "삼성전자", "Marcap": 500_000_000},
        ])
        kosdaq_df = self._make_listing_df([])
        kosdaq_df["Marcap"] = pd.Series(dtype=float)

        def side_effect(market):
            if market == "KRX-DESC":
                raise RuntimeError("KRX-DESC 오류")
            if market == "KOSPI":
                return kospi_df
            return kosdaq_df

        mock_listing.side_effect = side_effect

        from src.data.fetcher_kr import fetch_korean_universe
        tickers, name_map, sector_map = fetch_korean_universe(
            kospi_top_n=10, kosdaq_top_n=10
        )

        assert len(tickers) == 1
        assert "005930.KS" in tickers
        assert sector_map == {}  # 섹터 매핑 없음

    @patch("src.data.fetcher_kr.time.sleep")
    @patch("FinanceDataReader.StockListing")
    def test_ticker_format_ks_kq(self, mock_listing, mock_sleep):
        """KOSPI는 .KS, KOSDAQ은 .KQ 접미사를 붙인다."""
        desc_df = self._make_desc_df([])
        kospi_df = self._make_listing_df([
            {"Code": "005930", "Name": "삼성전자", "Marcap": 500_000_000},
        ])
        kosdaq_df = self._make_listing_df([
            {"Code": "035720", "Name": "카카오게임즈", "Marcap": 50_000_000},
        ])

        mock_listing.side_effect = lambda market: {
            "KRX-DESC": desc_df,
            "KOSPI": kospi_df,
            "KOSDAQ": kosdaq_df,
        }[market]

        from src.data.fetcher_kr import fetch_korean_universe
        tickers, _, _ = fetch_korean_universe(kospi_top_n=10, kosdaq_top_n=10)

        ks_tickers = [t for t in tickers if t.endswith(".KS")]
        kq_tickers = [t for t in tickers if t.endswith(".KQ")]
        assert len(ks_tickers) == 1
        assert len(kq_tickers) == 1


class TestFetchKrInvestorFlow:
    """fetch_kr_investor_flow 함수 테스트."""

    @patch("src.data.fetcher_kr.pykrx_stock", create=True)
    def test_basic_flow_data(self, mock_pykrx_unused):
        """기본 수급 데이터가 올바르게 집계되는지 확인."""
        flow_df = pd.DataFrame({
            "외국인합계": [1_000_000_000, 2_000_000_000],  # 10억, 20억
            "기관합계": [-500_000_000, 1_500_000_000],      # -5억, 15억
        })

        with patch("pykrx.stock.get_market_trading_value_by_date") as mock_get:
            mock_get.return_value = flow_df

            from src.data.fetcher_kr import fetch_kr_investor_flow
            result = fetch_kr_investor_flow(["005930.KS"], days=20)

        assert "005930.KS" in result.index
        assert result.loc["005930.KS", "foreign_net_flow"] == pytest.approx(30.0, rel=1e-2)
        assert result.loc["005930.KS", "inst_net_flow"] == pytest.approx(10.0, rel=1e-2)

    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_empty_tickers_returns_empty_df(self, mock_get):
        """빈 티커 리스트에 대해 빈 DataFrame을 반환한다."""
        from src.data.fetcher_kr import fetch_kr_investor_flow
        result = fetch_kr_investor_flow([], days=20)

        assert isinstance(result, pd.DataFrame)
        assert result.empty

    @patch("src.data.fetcher_kr._try_naver_flow", return_value=[])
    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_none_response_skipped(self, mock_get, _mock_naver):
        """pykrx가 None을 반환하고 네이버도 실패하면 빈 결과."""
        mock_get.return_value = None

        from src.data.fetcher_kr import fetch_kr_investor_flow
        result = fetch_kr_investor_flow(["005930.KS"], days=20)

        assert result.empty

    @patch("src.data.fetcher_kr._try_naver_flow", return_value=[])
    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_empty_df_response_skipped(self, mock_get, _mock_naver):
        """pykrx가 빈 DataFrame을 반환하고 네이버도 실패하면 빈 결과."""
        mock_get.return_value = pd.DataFrame()

        from src.data.fetcher_kr import fetch_kr_investor_flow
        result = fetch_kr_investor_flow(["005930.KS"], days=20)

        assert result.empty

    @patch("src.data.fetcher_kr._try_pykrx_flow", return_value=[])
    def test_naver_fallback_works(self, _mock_pykrx):
        """pykrx 실패 시 네이버 금융 fallback이 작동한다."""
        from src.data.fetcher_kr import fetch_kr_investor_flow
        naver_records = [{"ticker": "005930.KS", "foreign_net_flow": -100.0, "inst_net_flow": 50.0}]
        with patch("src.data.fetcher_kr._try_naver_flow", return_value=naver_records):
            result = fetch_kr_investor_flow(["005930.KS"], days=20)
        assert not result.empty
        assert "005930.KS" in result.index

    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_missing_columns_defaults_to_zero(self, mock_get):
        """외국인합계/기관합계 컬럼이 없으면 0으로 처리된다."""
        # 컬럼 이름이 다른 DataFrame
        mock_get.return_value = pd.DataFrame({
            "개인": [100_000_000],
        })

        from src.data.fetcher_kr import fetch_kr_investor_flow
        result = fetch_kr_investor_flow(["005930.KS"], days=20)

        assert result.loc["005930.KS", "foreign_net_flow"] == 0
        assert result.loc["005930.KS", "inst_net_flow"] == 0

    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_exception_skips_ticker(self, mock_get):
        """pykrx 호출 예외 시 해당 종목만 건너뛴다."""
        def side_effect(start, end, code):
            if code == "005930":
                raise RuntimeError("네트워크 오류")
            return pd.DataFrame({
                "외국인합계": [1e8],
                "기관합계": [2e8],
            })

        mock_get.side_effect = side_effect

        from src.data.fetcher_kr import fetch_kr_investor_flow
        result = fetch_kr_investor_flow(
            ["005930.KS", "000660.KS"], days=20
        )

        assert "005930.KS" not in result.index
        assert "000660.KS" in result.index

    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_ticker_code_extraction(self, mock_get):
        """yfinance 티커에서 종목코드를 올바르게 추출한다 (.KS, .KQ 제거)."""
        mock_get.return_value = pd.DataFrame({
            "외국인합계": [1e8],
            "기관합계": [2e8],
        })

        from src.data.fetcher_kr import fetch_kr_investor_flow
        fetch_kr_investor_flow(["035720.KQ"], days=5)

        # pykrx에는 순수 종목코드로 호출되어야 함
        call_args = mock_get.call_args
        assert call_args[0][2] == "035720"

    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_tail_days_applied(self, mock_get):
        """days 파라미터만큼 tail() 적용되는지 확인."""
        # 30행 DataFrame 생성
        mock_get.return_value = pd.DataFrame({
            "외국인합계": [1e8] * 30,
            "기관합계": [2e8] * 30,
        })

        from src.data.fetcher_kr import fetch_kr_investor_flow
        result = fetch_kr_investor_flow(["005930.KS"], days=5)

        # 5일 × 1억 = 5억 → /1e8 = 5.0
        assert result.loc["005930.KS", "foreign_net_flow"] == pytest.approx(5.0)

    @patch("pykrx.stock.get_market_trading_value_by_date")
    @patch("time.sleep")
    def test_rate_limit_sleep_every_50(self, mock_sleep, mock_get):
        """50건마다 1초 대기가 호출되는지 확인."""
        mock_get.return_value = pd.DataFrame({
            "외국인합계": [1e8],
            "기관합계": [2e8],
        })

        tickers = [f"{i:06d}.KS" for i in range(100)]

        from src.data.fetcher_kr import fetch_kr_investor_flow
        fetch_kr_investor_flow(tickers, days=5)

        # 50번째, 100번째 → 2번 호출
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(1.0)

    @patch("pykrx.stock.get_market_trading_value_by_date")
    def test_multiple_tickers_combined(self, mock_get):
        """여러 종목이 하나의 DataFrame으로 합쳐지는지 확인."""
        def side_effect(start, end, code):
            val = int(code) * 1e8
            return pd.DataFrame({
                "외국인합계": [val],
                "기관합계": [val * 2],
            })

        mock_get.side_effect = side_effect

        from src.data.fetcher_kr import fetch_kr_investor_flow
        result = fetch_kr_investor_flow(
            ["000001.KS", "000002.KQ", "000003.KS"], days=20
        )

        assert len(result) == 3
        assert "000001.KS" in result.index
        assert "000002.KQ" in result.index
        assert "000003.KS" in result.index

    def test_fetch_naver_investor_flow_parsing(self):
        """네이버 금융 HTML 파싱이 올바르게 동작한다."""
        from unittest.mock import MagicMock
        from src.data.fetcher_kr import _fetch_naver_investor_flow

        html = """<table class="type2"><tr>
        <td>2026.03.06</td><td>50,000</td><td>100</td><td>200</td>
        <td>300</td><td>1,500</td><td>-2,000</td></tr>
        <tr><td>2026.03.05</td><td>49,000</td><td>100</td><td>200</td>
        <td>300</td><td>-500</td><td>3,000</td></tr></table>"""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = html

        with patch("requests.get", return_value=mock_resp):
            result = _fetch_naver_investor_flow("005930", days=2)
        assert result is not None
        assert result["days"] == 2
        assert result["inst_net"] == 1000   # 1500 + (-500)
        assert result["foreign_net"] == 1000  # -2000 + 3000

    def test_fetch_naver_investor_flow_empty_page(self):
        """네이버 금융에서 빈 페이지를 받으면 None을 반환한다."""
        from unittest.mock import MagicMock
        from src.data.fetcher_kr import _fetch_naver_investor_flow

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "<html><body>No data</body></html>"

        with patch("requests.get", return_value=mock_resp):
            result = _fetch_naver_investor_flow("005930", days=5)
        assert result is None

    def test_fetch_naver_investor_flow_network_error(self):
        """네이버 금융 네트워크 오류 시 None을 반환한다."""
        from src.data.fetcher_kr import _fetch_naver_investor_flow

        with patch("requests.get", side_effect=Exception("Connection timeout")):
            result = _fetch_naver_investor_flow("005930", days=5)
        assert result is None

    @patch("src.data.fetcher_kr._try_naver_flow", return_value=[])
    def test_pykrx_import_error_falls_back_to_naver(self, _mock_naver):
        """pykrx 미설치 + 네이버 fallback도 실패하면 빈 DataFrame."""
        import sys

        original = sys.modules.get("pykrx", None)
        original_stock = sys.modules.get("pykrx.stock", None)
        sys.modules["pykrx"] = None  # type: ignore[assignment]
        sys.modules["pykrx.stock"] = None  # type: ignore[assignment]

        try:
            from src.data.fetcher_kr import fetch_kr_investor_flow
            result = fetch_kr_investor_flow(["005930.KS"])
            assert isinstance(result, pd.DataFrame)
            assert result.empty
        finally:
            if original is not None:
                sys.modules["pykrx"] = original
            else:
                sys.modules.pop("pykrx", None)
            if original_stock is not None:
                sys.modules["pykrx.stock"] = original_stock
            else:
                sys.modules.pop("pykrx.stock", None)
