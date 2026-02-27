"""텔레그램 메시지 분할 테스트."""

from unittest.mock import patch

from src.notification.telegram import _split_and_send, MAX_MSG_LEN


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
