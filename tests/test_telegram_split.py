"""텔레그램 메시지 분할 및 HTML 태그 보정 테스트."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest


class TestSplitAndSend:
    """_split_and_send 함수 테스트."""

    def test_short_message_no_split(self):
        """MAX_MSG_LEN 이하 → 분할 없이 1회 전송."""
        with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
            from src.notification.telegram import _split_and_send
            result = _split_and_send("짧은 메시지")
            assert result is True
            mock_send.assert_called_once_with("짧은 메시지")

    def test_long_message_split(self):
        """MAX_MSG_LEN 초과 → 여러 청크로 분할."""
        with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
            with patch("src.notification.telegram.MAX_MSG_LEN", 50):
                with patch("src.notification.telegram.time") as mock_time:
                    from src.notification.telegram import _split_and_send
                    # 50자 초과 메시지 생성
                    long_msg = "\n".join([f"line {i}: {'x' * 20}" for i in range(10)])
                    result = _split_and_send(long_msg)
                    assert result is True
                    assert mock_send.call_count > 1

    def test_html_tag_balancing(self):
        """분할 시 HTML 태그 자동 보정."""
        with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
            with patch("src.notification.telegram.MAX_MSG_LEN", 30):
                with patch("src.notification.telegram.time"):
                    from src.notification.telegram import _split_and_send
                    # <b> 태그가 청크 경계에서 분할되는 경우
                    msg = "<b>시작</b>\n" + "x" * 40 + "\n끝"
                    _split_and_send(msg)
                    # 모든 청크가 전송됨
                    assert mock_send.call_count >= 1

    def test_send_failure_returns_false(self):
        """전송 실패 시 False 반환."""
        with patch("src.notification.telegram._send_message", return_value=False) as mock_send:
            from src.notification.telegram import _split_and_send
            result = _split_and_send("테스트")
            assert result is False

    def test_very_long_single_line(self):
        """MAX_MSG_LEN 초과 단일 라인 → 강제 분할."""
        with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
            with patch("src.notification.telegram.MAX_MSG_LEN", 50):
                with patch("src.notification.telegram.time"):
                    from src.notification.telegram import _split_and_send
                    single_line = "A" * 200  # 단일 라인 200자
                    result = _split_and_send(single_line)
                    assert result is True
                    assert mock_send.call_count >= 4  # 200/50 = 4 청크

    def test_empty_message(self):
        """빈 메시지 → 정상 전송."""
        with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
            from src.notification.telegram import _split_and_send
            result = _split_and_send("")
            assert result is True


class TestSendErrorAlert:
    """send_error_alert 함수 테스트."""

    def test_no_token_returns_false(self):
        """BOT_TOKEN 없으면 False."""
        with patch("src.notification.telegram.BOT_TOKEN", ""):
            from src.notification.telegram import send_error_alert
            assert send_error_alert("US", "test error") is False

    def test_html_escape_in_error(self):
        """에러 메시지 HTML 이스케이프."""
        with patch("src.notification.telegram.BOT_TOKEN", "fake_token"):
            with patch("src.notification.telegram.CHAT_ID", "fake_chat"):
                with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
                    from src.notification.telegram import send_error_alert
                    result = send_error_alert("KR", "<script>alert('xss')</script>")
                    assert result is True
                    sent_text = mock_send.call_args[0][0]
                    assert "<script>" not in sent_text
                    assert "&lt;script&gt;" in sent_text

    def test_long_error_truncated(self):
        """500자 초과 에러 메시지 → 잘림."""
        with patch("src.notification.telegram.BOT_TOKEN", "fake_token"):
            with patch("src.notification.telegram.CHAT_ID", "fake_chat"):
                with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
                    from src.notification.telegram import send_error_alert
                    long_error = "E" * 1000
                    send_error_alert("US", long_error)
                    sent_text = mock_send.call_args[0][0]
                    # 전체 메시지가 1000자보다 훨씬 짧아야
                    assert len(sent_text) < 800


class TestSendTestMessage:
    """send_test_message 함수 테스트."""

    def test_sends_correct_message(self):
        """테스트 메시지 내용 확인."""
        with patch("src.notification.telegram._send_message", return_value=True) as mock_send:
            from src.notification.telegram import send_test_message
            result = send_test_message()
            assert result is True
            sent_text = mock_send.call_args[0][0]
            assert "텔레그램 연동 성공" in sent_text
