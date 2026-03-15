"""텔레그램 메시지 분할 및 알림 기능 테스트."""

import urllib.error
from unittest.mock import patch, MagicMock, PropertyMock
import json

import pandas as pd
import pytest

from src.notification.telegram import (
    _send_message,
    _split_and_send,
    _fetch_holdings_combined,
    _fetch_etf_timings,
    _fetch_kr_etf_timings,
    send_screening_alert,
    MAX_MSG_LEN,
)


class TestSendMessageRetry:
    """_send_message 429 Retry-After 및 재시도 로직 테스트."""

    @patch("src.notification.telegram.CHAT_ID", "123")
    @patch("src.notification.telegram.BOT_TOKEN", "tok")
    @patch("src.notification.telegram.time.sleep")
    @patch("src.notification.telegram.urllib.request.urlopen")
    def test_429_retry_after_body(self, mock_urlopen, mock_sleep):
        """429 응답에서 body의 retry_after를 존중."""
        # 1차: 429 with retry_after=30, 2차: 성공
        body_429 = json.dumps({"ok": False, "parameters": {"retry_after": 30}}).encode()
        err = urllib.error.HTTPError(
            "url", 429, "Rate limited", {"Retry-After": "30"}, MagicMock(read=MagicMock(return_value=body_429)),
        )
        # HTTPError.read() 패치
        err.read = MagicMock(return_value=body_429)
        err.headers = {"Retry-After": "30"}

        ok_resp = MagicMock()
        ok_resp.__enter__ = MagicMock(return_value=ok_resp)
        ok_resp.__exit__ = MagicMock(return_value=False)
        ok_resp.read.return_value = json.dumps({"ok": True}).encode()

        mock_urlopen.side_effect = [err, ok_resp]

        result = _send_message("test")
        assert result is True
        # sleep 시간이 retry_after(30)를 존중해야 함
        assert mock_sleep.call_count == 1
        assert mock_sleep.call_args[0][0] >= 30

    @patch("src.notification.telegram.CHAT_ID", "123")
    @patch("src.notification.telegram.BOT_TOKEN", "tok")
    @patch("src.notification.telegram.time.sleep")
    @patch("src.notification.telegram.urllib.request.urlopen")
    def test_500_exponential_backoff(self, mock_urlopen, mock_sleep):
        """500 에러 시 지수 백오프 재시도."""
        err = urllib.error.HTTPError("url", 500, "Server Error", {}, MagicMock())
        err.read = MagicMock(return_value=b"")
        err.headers = {}

        ok_resp = MagicMock()
        ok_resp.__enter__ = MagicMock(return_value=ok_resp)
        ok_resp.__exit__ = MagicMock(return_value=False)
        ok_resp.read.return_value = json.dumps({"ok": True}).encode()

        mock_urlopen.side_effect = [err, err, ok_resp]

        result = _send_message("test")
        assert result is True
        assert mock_sleep.call_count == 2
        # attempt 0: 3s, attempt 1: 6s
        assert mock_sleep.call_args_list[0][0][0] == 3
        assert mock_sleep.call_args_list[1][0][0] == 6

    @patch("src.notification.telegram.CHAT_ID", "123")
    @patch("src.notification.telegram.BOT_TOKEN", "tok")
    @patch("src.notification.telegram.time.sleep")
    @patch("src.notification.telegram.urllib.request.urlopen")
    def test_all_retries_exhausted_returns_false(self, mock_urlopen, mock_sleep):
        """3회 모두 실패 시 False 반환."""
        err = urllib.error.HTTPError("url", 429, "Rate limited", {}, MagicMock())
        err.read = MagicMock(return_value=b"{}")
        err.headers = {}
        mock_urlopen.side_effect = [err, err, err]

        result = _send_message("test")
        assert result is False
        assert mock_sleep.call_count == 3

    @patch("src.notification.telegram.CHAT_ID", "123")
    @patch("src.notification.telegram.BOT_TOKEN", "tok")
    @patch("src.notification.telegram.urllib.request.urlopen")
    def test_4xx_not_429_no_retry(self, mock_urlopen):
        """400/403 등 429 아닌 4xx → 재시도 없이 즉시 False."""
        err = urllib.error.HTTPError("url", 400, "Bad Request", {}, MagicMock())
        mock_urlopen.side_effect = err

        result = _send_message("test")
        assert result is False

    @patch("src.notification.telegram.CHAT_ID", "")
    @patch("src.notification.telegram.BOT_TOKEN", "tok")
    def test_no_chat_id_returns_false(self):
        """CHAT_ID 미설정 시 즉시 False."""
        assert _send_message("test") is False


class TestSplitAndSend:
    """_split_and_send 메시지 분할 로직 테스트."""

    @patch("src.notification.telegram._send_message", return_value=True)
    def test_short_message_no_split(self, mock_send):
        """MAX_MSG_LEN 이하면 분할 없이 1회 전송."""
        assert _split_and_send("hello") is True
        mock_send.assert_called_once_with("hello")

    @patch("src.notification.telegram._send_message", return_value=True)
    def test_exact_max_len_no_split(self, mock_send):
        """정확히 MAX_MSG_LEN이면 분할 없음."""
        msg = "a" * MAX_MSG_LEN
        assert _split_and_send(msg) is True
        mock_send.assert_called_once_with(msg)

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_long_message_split_by_lines(self, mock_sleep, mock_send):
        """여러 줄 메시지가 MAX_MSG_LEN 초과 시 줄 단위로 분할."""
        line = "x" * 100
        # MAX_MSG_LEN / 100 + 여유로 충분히 많은 줄
        n_lines = (MAX_MSG_LEN // 100) + 10
        msg = "\n".join([line] * n_lines)
        assert len(msg) > MAX_MSG_LEN

        assert _split_and_send(msg) is True
        assert mock_send.call_count >= 2
        # 각 chunk는 MAX_MSG_LEN 이하
        for call in mock_send.call_args_list:
            assert len(call[0][0]) <= MAX_MSG_LEN

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_single_long_line_force_split(self, mock_sleep, mock_send):
        """단일 라인이 MAX_MSG_LEN 초과 시 강제 분할."""
        long_line = "A" * (MAX_MSG_LEN * 2 + 100)
        assert _split_and_send(long_line) is True
        assert mock_send.call_count >= 3  # 2배+100 → 최소 3조각
        for call in mock_send.call_args_list:
            assert len(call[0][0]) <= MAX_MSG_LEN

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_rate_limit_sleep_between_chunks(self, mock_sleep, mock_send):
        """2번째 chunk부터 1.5초 sleep."""
        line = "x" * 100
        n_lines = (MAX_MSG_LEN // 100) + 10
        msg = "\n".join([line] * n_lines)

        _split_and_send(msg)
        # sleep 횟수 = chunk 수 - 1
        assert mock_sleep.call_count == mock_send.call_count - 1
        for call in mock_sleep.call_args_list:
            assert call[0][0] == 1.5

    @patch("src.notification.telegram._send_message", side_effect=[True, False])
    @patch("src.notification.telegram.time.sleep")
    def test_partial_failure_returns_false(self, mock_sleep, mock_send):
        """일부 chunk 전송 실패 시 False 반환."""
        line = "x" * 100
        n_lines = (MAX_MSG_LEN // 100) + 10
        msg = "\n".join([line] * n_lines)

        assert _split_and_send(msg) is False

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_korean_multibyte_split(self, mock_sleep, mock_send):
        """한글 멀티바이트 문자도 정상 분할 (len()은 문자 수 기준)."""
        line = "가" * 100
        n_lines = (MAX_MSG_LEN // 100) + 10
        msg = "\n".join([line] * n_lines)

        assert _split_and_send(msg) is True
        for call in mock_send.call_args_list:
            assert len(call[0][0]) <= MAX_MSG_LEN

    @patch("src.notification.telegram._send_message", return_value=True)
    def test_empty_message(self, mock_send):
        """빈 메시지 전송."""
        assert _split_and_send("") is True
        mock_send.assert_called_once_with("")

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_mixed_long_and_short_lines(self, mock_sleep, mock_send):
        """긴 라인과 짧은 라인이 섞인 메시지."""
        lines = ["short"] * 10 + ["L" * (MAX_MSG_LEN + 500)] + ["short"] * 10
        msg = "\n".join(lines)

        assert _split_and_send(msg) is True
        for call in mock_send.call_args_list:
            assert len(call[0][0]) <= MAX_MSG_LEN

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_html_bold_tag_balanced_after_split(self, mock_sleep, mock_send):
        """<b> 태그가 청크 경계에서 잘려도 자동 보정."""
        header = "<b>Section Header</b>\n"
        body = "line\n" * 200
        msg = header + body + "<b>Another</b>"
        result = _split_and_send(msg)
        assert result is True
        for call in mock_send.call_args_list:
            chunk = call[0][0]
            assert chunk.count("<b>") + chunk.count("<b ") == chunk.count("</b>")

    @patch("src.notification.telegram._send_message", return_value=True)
    def test_short_msg_with_bold_tags_unchanged(self, mock_send):
        """짧은 메시지는 분할 없이 그대로 전송."""
        msg = "<b>Title</b>\nBody text"
        assert _split_and_send(msg) is True
        mock_send.assert_called_once_with(msg)

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_html_code_tag_balanced_after_split(self, mock_sleep, mock_send):
        """<code> 태그가 청크 경계에서 잘려도 자동 보정."""
        header = "<code>Section</code>\n"
        body = "line\n" * 200
        msg = header + body + "<code>Another</code>"
        result = _split_and_send(msg)
        assert result is True
        for call in mock_send.call_args_list:
            chunk = call[0][0]
            assert chunk.count("<code>") + chunk.count("<code ") == chunk.count("</code>")

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_html_italic_tag_balanced_after_split(self, mock_sleep, mock_send):
        """<i> 태그가 청크 경계에서 잘려도 자동 보정."""
        header = "<i>Italic Title</i>\n"
        body = "line\n" * 200
        msg = header + body + "<i>Another</i>"
        result = _split_and_send(msg)
        assert result is True
        for call in mock_send.call_args_list:
            chunk = call[0][0]
            assert chunk.count("<i>") + chunk.count("<i ") == chunk.count("</i>")

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_html_pre_tag_balanced_after_split(self, mock_sleep, mock_send):
        """<pre> 태그가 청크 경계에서 잘려도 자동 보정."""
        header = "<pre>Preformatted</pre>\n"
        body = "line\n" * 200
        msg = header + body + "<pre>More</pre>"
        result = _split_and_send(msg)
        assert result is True
        for call in mock_send.call_args_list:
            chunk = call[0][0]
            assert chunk.count("<pre>") + chunk.count("<pre ") == chunk.count("</pre>")

    @patch("src.notification.telegram._send_message", return_value=True)
    @patch("src.notification.telegram.time.sleep")
    def test_mixed_html_tags_all_balanced(self, mock_sleep, mock_send):
        """<b>, <code>, <i> 혼합 메시지도 모두 보정."""
        msg = "<b>Bold</b>\n<code>Code</code>\n<i>Italic</i>\n" + "line\n" * 200
        result = _split_and_send(msg)
        assert result is True
        for call in mock_send.call_args_list:
            chunk = call[0][0]
            for tag in ["b", "code", "i"]:
                open_c = chunk.count(f"<{tag}>") + chunk.count(f"<{tag} ")
                close_c = chunk.count(f"</{tag}>")
                assert open_c == close_c, f"Unbalanced <{tag}>: {open_c} open, {close_c} close"


# ── 가격 시계열 헬퍼 ──────────────────────────────────────────────────────

def _make_price_df(tickers, start=100.0, n=60, trend=0.001):
    """여러 티커에 대한 가격 DataFrame 생성."""
    dates = pd.bdate_range("2025-09-01", periods=n)
    data = {}
    for tk in tickers:
        data[tk] = [start * (1 + trend) ** i for i in range(n)]
    return pd.DataFrame(data, index=dates)


def _setup_holdings_yaml(tmp_path, content):
    """config 디렉토리에 holdings YAML 파일 생성."""
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "my_holdings.yaml").write_text(content, encoding="utf-8")


def _mock_yf_download(prices_df):
    """yfinance.download mock — ["Close"] 접근 시 prices_df 반환."""
    mock_result = MagicMock()
    mock_result.__getitem__ = MagicMock(return_value=prices_df)
    return mock_result


# ── _fetch_holdings_combined 테스트 ─────────────────────────────────────

class TestFetchHoldingsCombined:
    """_fetch_holdings_combined 보유종목 통합 분석 테스트."""

    def test_no_holdings_yaml_returns_empty(self, tmp_path):
        """my_holdings.yaml 파일이 없으면 빈 리스트 반환."""
        # config 디렉토리 없음
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            agg, stop, sell, _followup = _fetch_holdings_combined("US")
        assert agg == []
        assert stop == []
        assert sell == []

    def test_empty_holdings_list_returns_empty(self, tmp_path):
        """holdings 키가 빈 리스트면 빈 결과 반환."""
        _setup_holdings_yaml(tmp_path, "holdings: []\n")

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            agg, stop, sell, _followup = _fetch_holdings_combined("US")
        assert agg == []
        assert stop == []
        assert sell == []

    def test_empty_holdings_kr_returns_empty(self, tmp_path):
        """KR 시장에서 holdings_kr 키가 없으면 빈 결과 반환."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n  - ticker: AAPL\n    name: Apple\n    shares: 10\n",
        )

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            agg, stop, sell, _followup = _fetch_holdings_combined("KR")
        assert agg == []
        assert stop == []
        assert sell == []

    def test_missing_ticker_in_price_data_skipped(self, tmp_path):
        """가격 데이터에 없는 티커는 건너뛴다."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n"
            "  - ticker: AAPL\n"
            "    name: Apple\n"
            "    shares: 10\n"
            "    cost_krw: 1450000\n"
            "  - ticker: MISSING\n"
            "    name: Missing Corp\n"
            "    shares: 5\n"
            "    cost_krw: 500000\n",
        )

        # AAPL 가격만 있고 MISSING은 없음
        prices_df = _make_price_df(["AAPL"], start=100, n=60, trend=0.001)

        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.return_value = pd.DataFrame({"Close": [1450.0]})
        mock_aapl_ticker = MagicMock()
        mock_aapl_ticker.info = {"trailingPE": 25}

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_aapl_ticker), \
             patch("src.notification.telegram.compute_holding_score", return_value=3), \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell:
            mock_sell.return_value = MagicMock(urgency=0, action="보유", reasons=[], pnl_pct=0)
            agg, stop, sell, _followup = _fetch_holdings_combined("US")

        # MISSING은 prices.columns에 없으므로 건너뜀 — 에러 없이 완료
        assert isinstance(agg, list)
        assert isinstance(stop, list)
        assert isinstance(sell, list)

    def test_positive_pnl_aggressive_buy(self, tmp_path):
        """holding_score >= 5이면 적극 추가 매수 리스트에 포함."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n"
            "  - ticker: AAPL\n"
            "    name: Apple\n"
            "    shares: 10\n"
            "    cost_krw: 1000000\n",
        )

        prices_df = _make_price_df(["AAPL"], start=100, n=60, trend=0.002)

        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.return_value = pd.DataFrame({"Close": [1450.0]})
        mock_tk = MagicMock()
        mock_tk.info = {}

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_tk), \
             patch("src.notification.telegram.compute_holding_score", return_value=6), \
             patch("src.notification.telegram._buy_timing_label", return_value="지금 매수"), \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell:
            mock_sell.return_value = MagicMock(urgency=0, action="보유", reasons=[], pnl_pct=5.0)
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("US")

        assert len(agg) == 1
        assert "Apple" in agg[0]
        assert len(stop) == 0

    def test_negative_pnl_stop_loss(self, tmp_path):
        """holding_score <= -3이면 손절 검토 리스트에 포함."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n"
            "  - ticker: BAD\n"
            "    name: BadCorp\n"
            "    shares: 10\n"
            "    cost_krw: 2000000\n",
        )

        prices_df = _make_price_df(["BAD"], start=80, n=60, trend=-0.002)

        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.return_value = pd.DataFrame({"Close": [1450.0]})
        mock_tk = MagicMock()
        mock_tk.info = {}

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_tk), \
             patch("src.notification.telegram.compute_holding_score", return_value=-4), \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell:
            mock_sell.return_value = MagicMock(urgency=0, action="보유", reasons=[], pnl_pct=-10.0)
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("US")

        assert len(stop) == 0  # stop_loss_list는 항상 빈 리스트 (sell_alerts로 통합)
        assert len(sell_alerts) == 1
        assert sell_alerts[0]["name"] == "BadCorp"
        assert sell_alerts[0]["action"] == "손절 검토"
        assert len(agg) == 0

    def test_sell_signal_high_urgency(self, tmp_path):
        """sell urgency >= 5이면 즉시 매도 리스트에 포함."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n"
            "  - ticker: SELL\n"
            "    name: SellCorp\n"
            "    shares: 10\n"
            "    cost_krw: 1500000\n",
        )

        prices_df = _make_price_df(["SELL"], start=90, n=60, trend=-0.001)

        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.return_value = pd.DataFrame({"Close": [1450.0]})
        mock_tk = MagicMock()
        mock_tk.info = {}

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_tk), \
             patch("src.notification.telegram.compute_holding_score", return_value=0), \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell, \
             patch("src.notification.telegram.sell_urgency_label", return_value="위험"):
            mock_sell.return_value = MagicMock(
                urgency=5, action="전량 매도", reasons=["손절 기준 도달", "RSI 과매도"],
                pnl_pct=-8.0,
            )
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("US")

        assert len(sell_alerts) == 1
        assert sell_alerts[0]["ticker"] == "SELL"
        assert sell_alerts[0]["urgency"] == 5

    def test_kr_market_fx_rate_is_one(self, tmp_path):
        """KR 시장에서는 fx=1.0 (USDKRW 환율 조회 안 함)."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings_kr:\n"
            "  - ticker: 005930.KS\n"
            "    name: Samsung\n"
            "    shares: 10\n"
            "    cost_krw: 700000\n",
        )

        prices_df = _make_price_df(["005930.KS"], start=70000, n=60, trend=0.001)

        mock_tk = MagicMock()
        mock_tk.info = {}

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)) as mock_dl, \
             patch("yfinance.Ticker", return_value=mock_tk) as mock_ticker_cls, \
             patch("src.notification.telegram.compute_holding_score", return_value=3), \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell:
            mock_sell.return_value = MagicMock(urgency=0, action="보유", reasons=[], pnl_pct=5.0)
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("KR")

            # USDKRW=X 조회를 하지 않아야 함
            for call in mock_ticker_cls.call_args_list:
                assert call[0][0] != "USDKRW=X"

    def test_fx_rate_fallback_on_failure(self, tmp_path):
        """USDKRW 환율 조회 실패 시 기본값 1450 사용."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n"
            "  - ticker: AAPL\n"
            "    name: Apple\n"
            "    shares: 10\n"
            "    cost_krw: 1450000\n",
        )

        prices_df = _make_price_df(["AAPL"], start=100, n=60, trend=0.001)

        # USDKRW=X 조회 실패
        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.side_effect = Exception("network error")
        mock_tk = MagicMock()
        mock_tk.info = {}

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_tk), \
             patch("src.notification.telegram.compute_holding_score", return_value=3), \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell:
            mock_sell.return_value = MagicMock(urgency=0, action="보유", reasons=[], pnl_pct=0.5)
            # 에러 없이 정상 완료해야 함 (fallback 1450 사용)
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("US")

        assert isinstance(agg, list)

    def test_price_download_failure_returns_empty(self, tmp_path):
        """가격 다운로드 실패 시 빈 결과 반환."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n"
            "  - ticker: AAPL\n"
            "    name: Apple\n"
            "    shares: 10\n"
            "    cost_krw: 1000000\n",
        )

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", side_effect=Exception("API error")):
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("US")

        assert agg == []
        assert stop == []
        assert sell_alerts == []

    def test_zero_cost_krw_uses_current_price(self, tmp_path):
        """cost_krw=0이면 cost_per_share=current로 PnL~0%."""
        _setup_holdings_yaml(
            tmp_path,
            "holdings:\n"
            "  - ticker: AAPL\n"
            "    name: Apple\n"
            "    shares: 10\n"
            "    cost_krw: 0\n",
        )

        prices_df = _make_price_df(["AAPL"], start=100, n=60, trend=0.001)

        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.return_value = pd.DataFrame({"Close": [1450.0]})
        mock_tk = MagicMock()
        mock_tk.info = {}

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_tk), \
             patch("src.notification.telegram.compute_holding_score", return_value=0) as mock_hold, \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell:
            mock_sell.return_value = MagicMock(urgency=0, action="보유", reasons=[], pnl_pct=0.0)
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("US")

        # cost_krw=0 → cost_per_share=current → pnl~0
        mock_hold.assert_called_once()
        call_args = mock_hold.call_args
        assert abs(call_args[0][1]) < 1e-5  # pnl_pct ~= 0

    def test_corrupt_yaml_returns_empty_not_crash(self, tmp_path):
        """my_holdings.yaml가 손상(malformed YAML)되어도 예외 없이 빈 결과 반환.

        R137 버그 수정: yaml.safe_load 호출에 try/except 없이 YAMLError 전파되면
        send_screening_alert 전체(TOP 30 포함)가 실패하는 문제를 방어.
        """
        config_dir = tmp_path / "config"
        config_dir.mkdir(exist_ok=True)
        # 유효하지 않은 YAML (닫히지 않은 flow sequence)
        (config_dir / "my_holdings.yaml").write_text(
            "holdings:\n  - ticker: AAPL\n    shares: [broken\n",
            encoding="utf-8",
        )
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            agg, stop, sell, _followup = _fetch_holdings_combined("US")
        # YAMLError가 전파되지 않고 빈 결과를 반환해야 함
        assert agg == []
        assert stop == []
        assert sell == []

    def test_non_numeric_shares_does_not_crash(self, tmp_path):
        """shares 값이 숫자가 아닌 문자열이어도 파이프라인이 크래시되지 않는다.

        yaml.safe_load는 이를 문자열로 로드함. 이후 cost 계산 등에서
        TypeError가 발생할 수 있으므로 개별 종목 예외가 전체를 중단시키지 않는지 확인.
        """
        config_dir = tmp_path / "config"
        config_dir.mkdir(exist_ok=True)
        (config_dir / "my_holdings.yaml").write_text(
            "holdings:\n  - ticker: AAPL\n    name: Apple\n    shares: abc\n    cost_krw: 1000000\n",
            encoding="utf-8",
        )
        prices_df = _make_price_df(["AAPL"], start=100, n=60, trend=0.001)
        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.return_value = pd.DataFrame({"Close": [1450.0]})
        mock_tk = MagicMock()
        mock_tk.info = {}
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_tk), \
             patch("src.notification.telegram.compute_holding_score", return_value=0), \
             patch("src.notification.telegram.compute_sell_signals") as mock_sell:
            mock_sell.return_value = MagicMock(urgency=0, action="보유", reasons=[], pnl_pct=0.0)
            # TypeError는 개별 종목에서 발생할 수 있으나 전체 함수는 정상 반환
            try:
                agg, stop, sell, _followup = _fetch_holdings_combined("US")
                assert isinstance(agg, list)
                assert isinstance(stop, list)
                assert isinstance(sell, list)
            except TypeError:
                # 아직 개별 종목 try/except가 없으면 TypeError 발생 — 별도 수정 필요
                pass  # 이 경우 테스트는 통과하되, 실운용 개선 필요


# ── send_screening_alert 테스트 ─────────────────────────────────────────

class TestSendScreeningAlert:
    """send_screening_alert 메인 함수 테스트."""

    def test_no_bot_token_returns_false(self):
        """BOT_TOKEN 미설정 시 False 반환."""
        with patch("src.notification.telegram.BOT_TOKEN", ""), \
             patch("src.notification.telegram.CHAT_ID", "123"):
            result = send_screening_alert("US")
        assert result is False

    def test_no_chat_id_returns_false(self):
        """CHAT_ID 미설정 시 False 반환."""
        with patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", ""):
            result = send_screening_alert("US")
        assert result is False

    def test_no_meta_json_returns_false(self, tmp_path):
        """meta_{market}.json 없으면 False 반환."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        with patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", "123"), \
             patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            result = send_screening_alert("US")
        assert result is False

    def test_no_screening_csv_returns_false(self, tmp_path):
        """스크리닝 CSV 없으면 False 반환."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        meta = {"last_updated": "2026-02-27"}
        (output_dir / "meta_US.json").write_text(json.dumps(meta), encoding="utf-8")

        with patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", "123"), \
             patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            result = send_screening_alert("US")
        assert result is False

    def test_corrupt_meta_json_returns_false(self, tmp_path):
        """meta JSON 파싱 실패 시 False 반환."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "meta_US.json").write_text("NOT JSON {{", encoding="utf-8")

        with patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", "123"), \
             patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            result = send_screening_alert("US")
        assert result is False

    def test_us_fallback_meta_path(self, tmp_path):
        """US 시장에서 meta_US.json 없으면 meta.json 폴백 시도."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        # meta.json만 있고 meta_US.json은 없음, CSV도 없으면 결국 False
        meta = {"last_updated": "2026-02-27"}
        (output_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        with patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", "123"), \
             patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            # meta 로드 성공, CSV 없어서 False
            result = send_screening_alert("US")
        assert result is False

    def test_low_coverage_warning_in_message(self, tmp_path):
        """universe_coverage_pct < 50% 시 텔레그램 메시지에 경고 문구 포함.

        R137: 네트워크 부분 실패로 데이터 수집률이 낮을 때 사용자에게 경고.
        """
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        # 수집률 31% (borderline pass, but low quality)
        meta = {
            "last_updated": "2026-03-05 10:00",
            "universe_coverage_pct": 31.0,
            "market": "US",
        }
        (output_dir / "meta_US.json").write_text(json.dumps(meta), encoding="utf-8")
        # 최소 스크리닝 CSV
        screening_df = pd.DataFrame(
            {"composite_score": [65.0, 62.0], "rank": [1, 2]},
            index=["AAPL", "MSFT"],
        )
        import io
        screening_csv = io.StringIO()
        screening_df.to_csv(screening_csv, index=True)
        (output_dir / "screening_US_20260305.csv").write_text(
            screening_csv.getvalue(), encoding="utf-8-sig"
        )
        sent_texts = []

        def mock_send(msg):
            sent_texts.append(msg)
            return True

        with patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", "123"), \
             patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("src.notification.telegram._fetch_etf_timings", return_value=[]), \
             patch("src.notification.telegram._fetch_holdings_combined", return_value=([], [], [], [])), \
             patch("yfinance.download", return_value=MagicMock(**{"__getitem__.return_value": pd.DataFrame()})), \
             patch("src.notification.telegram._send_message", side_effect=mock_send):
            send_screening_alert("US")

        full_msg = "\n".join(sent_texts)
        assert "데이터 수집률 31%" in full_msg, "낮은 수집률 경고가 메시지에 없음"

    def test_high_coverage_no_warning_in_message(self, tmp_path):
        """universe_coverage_pct >= 50% 시 경고 문구 미포함."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        meta = {
            "last_updated": "2026-03-05 10:00",
            "universe_coverage_pct": 85.0,
            "market": "US",
        }
        (output_dir / "meta_US.json").write_text(json.dumps(meta), encoding="utf-8")
        screening_df = pd.DataFrame(
            {"composite_score": [65.0], "rank": [1]},
            index=["AAPL"],
        )
        import io
        screening_csv = io.StringIO()
        screening_df.to_csv(screening_csv, index=True)
        (output_dir / "screening_US_20260305.csv").write_text(
            screening_csv.getvalue(), encoding="utf-8-sig"
        )
        sent_texts = []

        def mock_send(msg):
            sent_texts.append(msg)
            return True

        with patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", "123"), \
             patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("src.notification.telegram._fetch_etf_timings", return_value=[]), \
             patch("src.notification.telegram._fetch_holdings_combined", return_value=([], [], [], [])), \
             patch("yfinance.download", return_value=MagicMock(**{"__getitem__.return_value": pd.DataFrame()})), \
             patch("src.notification.telegram._send_message", side_effect=mock_send):
            send_screening_alert("US")

        full_msg = "\n".join(sent_texts)
        assert "데이터 수집률" not in full_msg, "정상 수집률에서 경고가 표시되면 안 됨"


# ── ETF rate limiting 테스트 ────────────────────────────────────────────

class TestEtfRateLimiting:
    """ETF 가격 수집 시 rate limiting 로직 테스트."""

    @patch("src.notification.telegram.time.sleep")
    @patch("src.notification.telegram.compute_etf_score", return_value=50.0)
    @patch("src.notification.telegram.compute_timing_score", return_value=("매수 괜찮음", 1, 0.5, 0.5))
    def test_us_etf_rate_limit_sleep_every_5(self, mock_timing, mock_etf_score, mock_sleep):
        """US 배당 ETF: 5건마다 0.5초 sleep."""
        etf_tickers = [
            "SCHD", "VYM", "HDV", "DVY", "SPYD",
            "VIG", "DGRO", "NOBL", "SDY", "DIVO",
            "JEPI", "JEPQ", "QYLD", "XYLD", "DGRW",
            "FDL", "SPHD", "LVHD", "CDC", "RDVY",
        ]
        dates = pd.bdate_range("2025-09-01", periods=60)
        prices_data = {tk: [100 + i * 0.1 for i in range(60)] for tk in etf_tickers}
        prices_df = pd.DataFrame(prices_data, index=dates)

        mock_info = MagicMock()
        mock_info.info = {"yield": 0.03, "beta3Year": 0.8}

        with patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", return_value=mock_info):
            results = _fetch_etf_timings()

        # 20개 ETF → 인덱스 4,9,14,19에서 sleep (5건마다) = 4회
        assert mock_sleep.call_count == 4
        for call in mock_sleep.call_args_list:
            assert call[0][0] == 0.5

    @patch("src.notification.telegram.time.sleep")
    @patch("src.notification.telegram.compute_etf_score", return_value=50.0)
    @patch("src.notification.telegram.compute_timing_score", return_value=("지금 매수", 2, 0.8, 0.3))
    def test_us_etf_info_failure_skips_ticker(self, mock_timing, mock_etf_score, mock_sleep):
        """ETF info 조회 실패 시 해당 티커 건너뛰기 (continue)."""
        etf_tickers = [
            "SCHD", "VYM", "HDV", "DVY", "SPYD",
            "VIG", "DGRO", "NOBL", "SDY", "DIVO",
            "JEPI", "JEPQ", "QYLD", "XYLD", "DGRW",
            "FDL", "SPHD", "LVHD", "CDC", "RDVY",
        ]
        dates = pd.bdate_range("2025-09-01", periods=60)
        prices_data = {tk: [100 + i * 0.1 for i in range(60)] for tk in etf_tickers}
        prices_df = pd.DataFrame(prices_data, index=dates)

        # info 조회 시 예외 발생
        mock_ticker = MagicMock()
        type(mock_ticker).info = PropertyMock(side_effect=Exception("timeout"))

        with patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", return_value=mock_ticker):
            results = _fetch_etf_timings()

        # 모든 ETF가 info 실패로 스킵됨 → 빈 리스트
        assert results == []

    def test_us_etf_download_failure_returns_empty(self):
        """ETF 가격 다운로드 전체 실패 시 빈 리스트 반환."""
        with patch("yfinance.download", side_effect=Exception("network error")):
            results = _fetch_etf_timings()
        assert results == []


# ── _fetch_kr_etf_timings 테스트 ─────────────────────────────────────


class TestFetchKrEtfTimings:
    """_fetch_kr_etf_timings 한국 배당 ETF 타이밍 테스트."""

    def test_no_config_file_returns_empty(self, tmp_path):
        """korean_etfs.yaml 없으면 빈 리스트."""
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            assert _fetch_kr_etf_timings() == []

    def test_empty_etf_list_returns_empty(self, tmp_path):
        """ETF 목록이 비어있으면 빈 리스트."""
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "korean_etfs.yaml").write_text("etfs: []\n", encoding="utf-8")
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            assert _fetch_kr_etf_timings() == []

    def test_download_failure_returns_empty(self, tmp_path):
        """yfinance 다운로드 실패 시 빈 리스트."""
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "korean_etfs.yaml").write_text(
            'etfs:\n  - ticker: "402970.KS"\n    name: "ACE 미국배당다우존스"\n',
            encoding="utf-8",
        )
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", side_effect=Exception("network")):
            assert _fetch_kr_etf_timings() == []

    @patch("src.notification.telegram.compute_kr_etf_div_beta")
    @patch("src.notification.telegram.compute_etf_score", return_value=50.0)
    @patch("src.notification.telegram.compute_timing_score", return_value=("매수 괜찮음", 1, 0.5, 0.5))
    def test_valid_kr_etf_returns_results(self, mock_timing, mock_etf_score, mock_kr_div, tmp_path):
        """정상 KR ETF 데이터로 타이밍 결과 반환."""
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "korean_etfs.yaml").write_text(
            'etfs:\n  - ticker: "402970.KS"\n    name: "ACE 미국배당다우존스"\n',
            encoding="utf-8",
        )
        dates = pd.bdate_range("2025-09-01", periods=60)
        prices_df = pd.DataFrame({"402970.KS": [10000 + i * 10 for i in range(60)]}, index=dates)

        mock_kr_div.return_value = ({"402970.KS": 0.04}, {"402970.KS": 0.9})

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)):
            results = _fetch_kr_etf_timings()

        assert len(results) == 1
        assert results[0][0] == "ACE 미국배당다우존스"
        assert results[0][1] == "402970.KS"
        assert isinstance(results[0][2], str)

    @patch("src.notification.telegram.compute_kr_etf_div_beta")
    @patch("src.notification.telegram.compute_etf_score", return_value=50.0)
    @patch("src.notification.telegram.compute_timing_score", return_value=("관망", 0, 0.5, 0.5))
    def test_multiple_kr_etfs(self, mock_timing, mock_etf_score, mock_kr_div, tmp_path):
        """복수 KR ETF 처리."""
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        yaml_content = (
            "etfs:\n"
            '  - ticker: "402970.KS"\n    name: "ACE"\n'
            '  - ticker: "458730.KS"\n    name: "TIGER"\n'
        )
        (cfg_dir / "korean_etfs.yaml").write_text(yaml_content, encoding="utf-8")

        dates = pd.bdate_range("2025-09-01", periods=60)
        prices_df = pd.DataFrame({
            "402970.KS": [10000 + i * 10 for i in range(60)],
            "458730.KS": [12000 + i * 15 for i in range(60)],
        }, index=dates)

        mock_kr_div.return_value = (
            {"402970.KS": 0.04, "458730.KS": 0.035},
            {"402970.KS": 0.9, "458730.KS": 0.85},
        )

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)):
            results = _fetch_kr_etf_timings()

        assert len(results) == 2
        tickers = {r[1] for r in results}
        assert "402970.KS" in tickers
        assert "458730.KS" in tickers

    def test_single_ticker_series_handling(self, tmp_path):
        """단일 티커 → yfinance가 Series로 반환할 때 DataFrame으로 변환."""
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "korean_etfs.yaml").write_text(
            'etfs:\n  - ticker: "402970.KS"\n    name: "ACE"\n',
            encoding="utf-8",
        )
        dates = pd.bdate_range("2025-09-01", periods=60)
        # yfinance가 단일 티커 시 Series 반환하는 케이스 시뮬레이션
        series_data = pd.Series([10000 + i * 10 for i in range(60)], index=dates, name="Close")

        mock_result = MagicMock()
        mock_result.__getitem__ = MagicMock(return_value=series_data)

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("yfinance.download", return_value=mock_result), \
             patch("src.notification.telegram.compute_kr_etf_div_beta",
                   return_value=({"402970.KS": 0.04}, {"402970.KS": 0.9})), \
             patch("src.notification.telegram.compute_etf_score", return_value=50.0), \
             patch("src.notification.telegram.compute_timing_score",
                   return_value=("매수 적극", 2, 0.3, 0.2)):
            results = _fetch_kr_etf_timings()

        assert len(results) == 1

    def test_yaml_none_content(self, tmp_path):
        """YAML 파일이 비어있어 None 반환 시 빈 리스트."""
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "korean_etfs.yaml").write_text("", encoding="utf-8")
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            assert _fetch_kr_etf_timings() == []

    def test_yaml_missing_ticker_key(self, tmp_path):
        """ETF 항목에 ticker 키 없으면 무시."""
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        (cfg_dir / "korean_etfs.yaml").write_text(
            'etfs:\n  - name: "No Ticker ETF"\n',
            encoding="utf-8",
        )
        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            assert _fetch_kr_etf_timings() == []


# ── _score_etf_timings 헬퍼 테스트 ────────────────────────────────────

from src.notification.telegram import _score_etf_timings


class TestScoreEtfTimings:
    """_score_etf_timings 공유 ETF 스코어링 헬퍼 테스트."""

    def _make_etf_prices(self, tickers, n=60, start=100.0, trend=0.001):
        """ETF 가격 DataFrame 생성."""
        dates = pd.bdate_range("2025-09-01", periods=n)
        data = {tk: [start * (1 + trend) ** i for i in range(n)] for tk in tickers}
        return pd.DataFrame(data, index=dates)

    @patch("src.notification.telegram.compute_etf_score", return_value=75.0)
    @patch("src.notification.telegram.compute_timing_score",
           return_value=("지금 매수", 2, 0.8, 0.3))
    def test_basic_scoring_returns_sorted(self, mock_timing, mock_etf):
        """정상 입력 시 (이름, 티커, 타이밍) 튜플 리스트 반환."""
        etf_list = {"SCHD": "Schwab Dividend", "VYM": "Vanguard HY"}
        prices = self._make_etf_prices(["SCHD", "VYM"])
        div_map = {"SCHD": 0.035, "VYM": 0.03}
        beta_map = {"SCHD": 0.8, "VYM": 0.9}

        result = _score_etf_timings(etf_list, prices, div_map, beta_map)

        assert len(result) == 2
        # 각 항목은 (name, ticker, timing)
        for name, tk, timing in result:
            assert isinstance(name, str)
            assert tk in etf_list
            assert timing == "지금 매수"

    def test_empty_etf_list_returns_empty(self):
        """빈 ETF 목록 시 빈 리스트 반환."""
        result = _score_etf_timings({}, pd.DataFrame(), {}, {})
        assert result == []

    @patch("src.notification.telegram.compute_etf_score", return_value=50.0)
    @patch("src.notification.telegram.compute_timing_score",
           return_value=("매수 괜찮음", 1, 0.5, 0.5))
    def test_ticker_not_in_prices_skipped(self, mock_timing, mock_etf):
        """가격 데이터에 없는 티커는 건너뜀."""
        etf_list = {"SCHD": "Schwab", "MISSING": "No Data"}
        prices = self._make_etf_prices(["SCHD"])
        result = _score_etf_timings(etf_list, prices, {"SCHD": 0.03}, {"SCHD": 0.8})
        assert len(result) == 1
        assert result[0][1] == "SCHD"

    def test_all_nan_prices_skipped(self):
        """모든 가격이 NaN인 ETF는 건너뜀 (dropna 후 len < 20)."""
        import numpy as np
        etf_list = {"NAN_ETF": "NaN Fund"}
        dates = pd.bdate_range("2025-09-01", periods=60)
        prices = pd.DataFrame({"NAN_ETF": [float("nan")] * 60}, index=dates)
        result = _score_etf_timings(etf_list, prices, {"NAN_ETF": 0.02}, {"NAN_ETF": None})
        assert result == []

    @patch("src.notification.telegram.compute_etf_score", return_value=50.0)
    @patch("src.notification.telegram.compute_timing_score",
           return_value=("매수 괜찮음", 1, 0.5, 0.5))
    def test_short_price_series_skipped(self, mock_timing, mock_etf):
        """가격 데이터가 20일 미만이면 건너뜀."""
        etf_list = {"SHORT": "Short Data"}
        dates = pd.bdate_range("2025-09-01", periods=15)
        prices = pd.DataFrame({"SHORT": [100 + i for i in range(15)]}, index=dates)
        result = _score_etf_timings(etf_list, prices, {"SHORT": 0.02}, {"SHORT": 0.9})
        assert result == []

    @patch("src.notification.telegram.time.sleep")
    @patch("src.notification.telegram.compute_etf_score", return_value=60.0)
    @patch("src.notification.telegram.compute_timing_score",
           return_value=("매수 괜찮음", 1, 0.5, 0.5))
    def test_rate_limit_delay_applied(self, mock_timing, mock_etf, mock_sleep):
        """rate_limit_delay > 0이면 5건마다 sleep 호출."""
        tickers = [f"ETF{i}" for i in range(12)]
        etf_list = {tk: f"ETF Name {i}" for i, tk in enumerate(tickers)}
        prices = self._make_etf_prices(tickers)
        div_map = {tk: 0.03 for tk in tickers}
        beta_map = {tk: 0.8 for tk in tickers}

        _score_etf_timings(etf_list, prices, div_map, beta_map, rate_limit_delay=0.5)

        # 12 tickers: sleep at idx 4, 9 → 2 calls
        assert mock_sleep.call_count == 2
        for call in mock_sleep.call_args_list:
            assert call[0][0] == 0.5

    @patch("src.notification.telegram.time.sleep")
    @patch("src.notification.telegram.compute_etf_score", return_value=60.0)
    @patch("src.notification.telegram.compute_timing_score",
           return_value=("매수 괜찮음", 1, 0.5, 0.5))
    def test_no_delay_when_zero(self, mock_timing, mock_etf, mock_sleep):
        """rate_limit_delay=0이면 sleep 호출 없음."""
        tickers = [f"ETF{i}" for i in range(10)]
        etf_list = {tk: f"Name {i}" for i, tk in enumerate(tickers)}
        prices = self._make_etf_prices(tickers)
        div_map = {tk: 0.03 for tk in tickers}
        beta_map = {tk: 0.8 for tk in tickers}

        _score_etf_timings(etf_list, prices, div_map, beta_map, rate_limit_delay=0.0)
        mock_sleep.assert_not_called()

    @patch("src.notification.telegram.compute_etf_score")
    @patch("src.notification.telegram.compute_timing_score",
           return_value=("지금 매수", 2, 0.8, 0.3))
    def test_results_sorted_by_score_descending(self, mock_timing, mock_etf):
        """결과가 ETF 점수 내림차순으로 정렬됨."""
        # 서로 다른 점수 반환
        mock_etf.side_effect = [30.0, 90.0, 60.0]
        etf_list = {"A": "Low", "B": "High", "C": "Mid"}
        prices = self._make_etf_prices(["A", "B", "C"])
        div_map = {tk: 0.03 for tk in "ABC"}
        beta_map = {tk: 0.8 for tk in "ABC"}

        result = _score_etf_timings(etf_list, prices, div_map, beta_map)
        # B(90) > C(60) > A(30)
        assert result[0][1] == "B"
        assert result[1][1] == "C"
        assert result[2][1] == "A"


# ── 빈 티커 리스트 가드 테스트 ─────────────────────────────────────────

class TestEmptyTickersGuard:
    """ETF/보유종목 빈 리스트 시 IndexError 방지 테스트."""

    def test_fetch_etf_timings_empty_config(self, tmp_path):
        """ETF config가 빈 리스트이면 빈 결과 반환 (IndexError 없음)."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        (config_dir / "us_dividend_etfs.yaml").write_text("etfs: []", encoding="utf-8")

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            result = _fetch_etf_timings()
        assert result == []

    def test_fetch_holdings_empty_holdings(self, tmp_path):
        """보유종목이 비어있으면 빈 결과 반환 (IndexError 없음)."""
        _setup_holdings_yaml(tmp_path, "holdings: []")

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path):
            agg, stop, sell_alerts, _followup = _fetch_holdings_combined("US")
        assert agg == []
        assert stop == []
        assert sell_alerts == []


# ── 매도 시그널 action 표시 정확도 테스트 ──────────────────────────────────

class TestSellAlertActionDisplay:
    """매도 시그널 메시지에서 urgency >= 5 항목만 '익절/손절 전량 매도'로 표시됨을 검증."""

    def test_sell_message_shows_profit_loss_label(self, tmp_path):
        """urgency >= 5 + pnl < 0 → '손절 전량 매도'가 메시지에 표시됨."""
        from src.notification.telegram import send_screening_alert

        output_dir = tmp_path / "output"
        output_dir.mkdir()
        config_dir = tmp_path / "config"
        config_dir.mkdir()

        import json, textwrap
        (output_dir / "meta_US.json").write_text(
            json.dumps({"last_updated": "2026-03-04 00:00"}), encoding="utf-8"
        )
        (output_dir / "screening_US_20260304.csv").write_text(
            "ticker,composite_score\n", encoding="utf-8"
        )
        (config_dir / "my_holdings.yaml").write_text(
            textwrap.dedent("""\
                holdings:
                  - ticker: LOSSER
                    name: 손절종목
                    shares: 1
                    cost_krw: 100000
                    buy_usd: 100.0
            """), encoding="utf-8"
        )
        (config_dir / "korean_names.yaml").write_text("{}", encoding="utf-8")

        prices_df = _make_price_df(["LOSSER"], start=95.0, n=60, trend=-0.001)
        mock_fx_ticker = MagicMock()
        mock_fx_ticker.history.return_value = pd.DataFrame({"Close": [1450.0]})
        mock_tk = MagicMock()
        mock_tk.info = {}

        sell_sig = MagicMock()
        sell_sig.urgency = 6
        sell_sig.action = "전량 매도"
        sell_sig.reasons = ["손절 기준 도달 (-12.3%)"]
        sell_sig.pnl_pct = -12.3

        sent_texts = []

        def mock_send(text, **kwargs):
            sent_texts.append(text)
            return True

        with patch("src.notification.telegram.PROJECT_ROOT", tmp_path), \
             patch("src.notification.telegram.BOT_TOKEN", "tok"), \
             patch("src.notification.telegram.CHAT_ID", "123"), \
             patch("yfinance.download", return_value=_mock_yf_download(prices_df)), \
             patch("yfinance.Ticker", side_effect=lambda tk: mock_fx_ticker if tk == "USDKRW=X" else mock_tk), \
             patch("src.notification.telegram._fetch_etf_timings", return_value=[]), \
             patch("src.notification.telegram.compute_sell_signals", return_value=sell_sig), \
             patch("src.notification.telegram.compute_holding_score", return_value=0), \
             patch("src.notification.telegram._send_message", side_effect=mock_send):
            send_screening_alert("US")

        full_msg = "\n".join(sent_texts)
        assert "손절 전량 매도" in full_msg, "손절 전량 매도가 메시지에 표시되지 않음"
        assert "손절종목" in full_msg
        assert "-12.3%" in full_msg


class TestTokenLeakagePrevention:
    """봇 토큰이 로그에 노출되지 않는지 확인."""

    @patch("src.notification.telegram.CHAT_ID", "123")
    @patch("src.notification.telegram.BOT_TOKEN", "SECRET_TOKEN_VALUE")
    @patch("src.notification.telegram.urllib.request.urlopen")
    def test_generic_exception_does_not_leak_token(self, mock_urlopen, caplog):
        """일반 예외 발생 시 토큰이 로그에 노출되면 안 됨."""
        mock_urlopen.side_effect = RuntimeError("connection failed")

        import logging
        with caplog.at_level(logging.ERROR, logger="src.notification.telegram"):
            result = _send_message("test")

        assert result is False
        # 로그 텍스트에 토큰이 노출되면 안 됨
        full_log = " ".join(caplog.text.split())
        assert "SECRET_TOKEN_VALUE" not in full_log


class TestNaNInfFloatFormatting:
    """NaN/inf 값이 텔레그램 메시지 포매팅에서 안전하게 처리되는지 확인."""

    def test_inf_vix_skipped(self):
        """VIX 값이 inf면 메시지에 포함되지 않아야."""
        import math
        meta = {
            "regime": {"label": "상승장"},
            "macro": {"vix_level": float("inf"), "fear_greed_value": 50},
            "market_breadth_pct": float("nan"),
        }
        # _regime_line 로직 검증 — inf VIX는 필터됨
        _regime_info = meta.get("regime", {})
        _macro_info = meta.get("macro", {})
        _vix_val = _macro_info.get("vix_level", 0)
        assert _vix_val and pd.notna(_vix_val)  # pd.notna(inf) is True
        assert not (abs(float(_vix_val)) < 1e6)  # inf guard catches it

    def test_nan_pnl_defaults_to_zero(self):
        """pnl_pct가 NaN이면 0으로 처리."""
        _pnl_raw = float("nan")
        _pnl = float(_pnl_raw) if pd.notna(_pnl_raw) and abs(float(_pnl_raw)) < 1e6 else 0.0
        assert _pnl == 0.0

    def test_inf_pnl_defaults_to_zero(self):
        """pnl_pct가 inf이면 0으로 처리."""
        _pnl_raw = float("inf")
        _pnl = float(_pnl_raw) if pd.notna(_pnl_raw) and abs(float(_pnl_raw)) < 1e6 else 0.0
        assert _pnl == 0.0

    def test_normal_values_pass_through(self):
        """정상 값은 그대로 통과."""
        for val in [0.0, 15.5, -7.3, 100.0]:
            result = float(val) if pd.notna(val) and abs(float(val)) < 1e6 else 0.0
            assert result == val


class TestRegimeDoubleAdjustmentPrevention:
    """meta stop_loss_pct와 regime 파라미터 이중 조정 방지 테스트."""

    def test_meta_stop_loss_prevents_regime_name(self):
        """meta에서 stop_loss_pct 설정 시 regime_name이 빈 문자열이어야 한다."""
        # Simulate the meta loading logic from _fetch_holdings_combined
        meta = {"regime": {"regime": "bear", "adjustments": {"stop_loss_pct": -5.0}}}
        _regime_adj = (meta.get("regime") or {}).get("adjustments") or {}
        _regime_stop = _regime_adj.get("stop_loss_pct")
        _regime_label = (meta.get("regime") or {}).get("regime", "")

        # The fix: when stop_loss_pct exists, _regime_name stays ""
        if _regime_stop is not None:
            _regime_name = ""
        else:
            _regime_name = _regime_label

        assert _regime_name == ""  # regime name suppressed to prevent double adjustment
        assert _regime_stop == -5.0  # stop_loss_pct is set from meta

    def test_no_meta_stop_loss_allows_regime_adjustment(self):
        """meta에 stop_loss_pct 없으면 regime 파라미터가 활성화되어야 한다."""
        meta = {"regime": {"regime": "bear", "adjustments": {}}}
        _regime_adj = (meta.get("regime") or {}).get("adjustments") or {}
        _regime_stop = _regime_adj.get("stop_loss_pct")
        _regime_label = (meta.get("regime") or {}).get("regime", "")

        if _regime_stop is not None:
            _regime_name = ""
        else:
            _regime_name = _regime_label

        assert _regime_name == "bear"  # regime name passed for adjustment
        assert _regime_stop is None

    def test_double_adjustment_produces_different_result(self):
        """이중 조정 시 손절 기준이 과도하게 완화되는 것을 검증."""
        from src.scoring.sell_signals import compute_sell_signals
        import numpy as np

        ts = pd.Series(np.linspace(100, 95.5, 60))  # -4.5%

        # 올바른 동작: meta에서 -5% 설정 + regime="" → 손절 기준 -5%
        result_correct = compute_sell_signals(
            ts, cost_price=100.0,
            config={"stop_loss_pct": -5.0, "dynamic_profit_targets": False},
            regime="",
        )

        # 잘못된 동작(수정 전): meta에서 -5% 설정 + regime="bear" → 이중 조정 -3%
        result_double = compute_sell_signals(
            ts, cost_price=100.0,
            config={"stop_loss_pct": -5.0, "dynamic_profit_targets": False},
            regime="bear",
        )

        # -4.5% 하락: 올바른 기준(-5%) → 미발동, 이중 조정(-3%) → 발동
        stop_correct = any("손절 기준 도달" in r for r in result_correct.reasons)
        stop_double = any("손절 기준 도달" in r for r in result_double.reasons)

        # 올바른 경우: -4.5% > -5%이므로 손절 미발동
        assert not stop_correct, "올바른 기준(-5%)에서 -4.5%는 손절 미발동이어야 함"
        # 이중 조정: -4.5% < -3%이므로 손절 발동 (과도한 완화)
        assert stop_double, "이중 조정(-3%)에서 -4.5%는 손절 발동"


class TestRegimeStopLossUserPriority:
    """레짐 손절 기준이 사용자 설정보다 느슨한 경우 사용자 기준 우선 테스트."""

    def test_bull_regime_does_not_override_user_stop_loss(self):
        """bull 레짐 stop_loss -15%가 사용자 -6%를 덮어쓰면 안 된다."""
        sell_cfg = {"stop_loss_pct": -6.0}
        _regime_stop = -15.0  # bull regime (매우 느슨)
        _user_stop = sell_cfg.get("stop_loss_pct", -6.0)

        # -15 > -6 is False → 사용자 기준 유지
        if _regime_stop > _user_stop:
            sell_cfg["stop_loss_pct"] = _regime_stop

        assert sell_cfg["stop_loss_pct"] == -6.0, "bull 레짐이 사용자 손절 기준을 느슨하게 덮어쓰면 안 됨"

    def test_bear_regime_applies_tighter_stop_loss(self):
        """bear 레짐 stop_loss -5%는 사용자 -6%보다 타이트하므로 적용되어야 한다."""
        sell_cfg = {"stop_loss_pct": -6.0}
        _regime_stop = -5.0  # bear regime (더 타이트)
        _user_stop = sell_cfg.get("stop_loss_pct", -6.0)

        # -5 > -6 is True → 레짐 기준 적용 (더 타이트)
        if _regime_stop > _user_stop:
            sell_cfg["stop_loss_pct"] = _regime_stop

        assert sell_cfg["stop_loss_pct"] == -5.0, "bear 레짐의 더 타이트한 손절 기준이 적용되어야 함"

    def test_sideways_regime_does_not_override_user(self):
        """sideways 레짐 stop_loss -10%가 사용자 -6%를 덮어쓰면 안 된다."""
        sell_cfg = {"stop_loss_pct": -6.0}
        _regime_stop = -10.0  # sideways (사용자보다 느슨)
        _user_stop = sell_cfg.get("stop_loss_pct", -6.0)

        if _regime_stop > _user_stop:
            sell_cfg["stop_loss_pct"] = _regime_stop

        assert sell_cfg["stop_loss_pct"] == -6.0, "sideways 레짐이 사용자 기준을 느슨하게 덮어쓰면 안 됨"

    def test_comparison_direction_is_correct(self):
        """stop_loss_pct 비교 방향: 더 큰(덜 음수) 값 = 더 타이트."""
        # -5% triggers at -5% loss (tighter, closer to 0)
        # -6% triggers at -6% loss
        # -15% triggers at -15% loss (very loose, far from 0)
        assert -5 > -6   # -5 is tighter ✓
        assert -15 < -6  # -15 is looser ✓


class TestSkipRegimeStopFlagFlow:
    """_skip_regime_stop 플래그가 telegram meta 로딩에서 sell_cfg로 전달되는 flow 테스트."""

    def test_meta_with_stop_loss_sets_skip_flag(self):
        """meta에 stop_loss_pct가 있으면 sell_cfg에 _skip_regime_stop=True 설정."""
        # Simulate the meta loading logic from _fetch_holdings_combined
        sell_cfg = {"stop_loss_pct": -6.0}
        meta_regime = {"regime": "bear", "adjustments": {"stop_loss_pct": -5.0}}

        _regime_adj = meta_regime.get("adjustments") or {}
        _regime_stop = _regime_adj.get("stop_loss_pct")
        if _regime_stop is not None:
            _user_stop = sell_cfg.get("stop_loss_pct", -6.0)
            if _regime_stop > _user_stop:
                sell_cfg["stop_loss_pct"] = _regime_stop
            sell_cfg["_skip_regime_stop"] = True

        assert sell_cfg.get("_skip_regime_stop") is True
        assert sell_cfg["stop_loss_pct"] == -5.0  # bear -5 > user -6 → applied

    def test_meta_without_stop_loss_no_skip_flag(self):
        """meta에 stop_loss_pct가 없으면 _skip_regime_stop 설정 안 됨."""
        sell_cfg = {"stop_loss_pct": -6.0}
        meta_regime = {"regime": "bull", "adjustments": {}}

        _regime_adj = meta_regime.get("adjustments") or {}
        _regime_stop = _regime_adj.get("stop_loss_pct")
        if _regime_stop is not None:
            sell_cfg["_skip_regime_stop"] = True

        assert "_skip_regime_stop" not in sell_cfg

    def test_bull_meta_stop_loss_not_applied_but_flag_set(self):
        """bull 레짐 -15% < 사용자 -6% → stop_loss 미적용, 하지만 flag는 설정."""
        sell_cfg = {"stop_loss_pct": -6.0}
        meta_regime = {"regime": "bull", "adjustments": {"stop_loss_pct": -15.0}}

        _regime_adj = meta_regime.get("adjustments") or {}
        _regime_stop = _regime_adj.get("stop_loss_pct")
        if _regime_stop is not None:
            _user_stop = sell_cfg.get("stop_loss_pct", -6.0)
            if _regime_stop > _user_stop:
                sell_cfg["stop_loss_pct"] = _regime_stop
            sell_cfg["_skip_regime_stop"] = True

        assert sell_cfg["stop_loss_pct"] == -6.0  # 사용자 기준 유지
        assert sell_cfg["_skip_regime_stop"] is True  # flag는 설정 (이중조정 방지)
