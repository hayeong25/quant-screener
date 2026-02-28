"""거래내역서 파싱 모듈(scripts/parse_trades.py) 테스트.

parse_krw_trades, parse_usd_trades, analyze_trades 함수의
정상 입력, 빈 입력, 엣지 케이스를 검증한다.
"""

import pytest

from scripts.parse_trades import parse_krw_trades, parse_usd_trades, analyze_trades


# ─────────────────────────────────────────────────────────────
# parse_krw_trades
# ─────────────────────────────────────────────────────────────
class TestParseKrwTrades:
    """원화 거래내역 파싱 테스트."""

    def _make_line(
        self,
        date="2025.01.15",
        trade_type="구매",
        name="삼성전자",
        code="A005930",
        qty="10",
        amount="700000",
        price="70000",
        fee="100",
        tax="0",
        other_tax="0",
        realized="0",
        balance_qty="10",
        balance_amount="700000",
    ):
        """한 줄짜리 원화 거래 라인 생성."""
        return (
            f"{date} {trade_type} {name}({code}) "
            f"{qty} {amount} {price} {fee} {tax} {other_tax} "
            f"{realized} {balance_qty} {balance_amount}"
        )

    def test_single_buy(self):
        """구매 1건 파싱."""
        line = self._make_line()
        result = parse_krw_trades([line])
        assert len(result) == 1
        t = result[0]
        assert t["date"] == "2025.01.15"
        assert t["type"] == "구매"
        assert t["name"] == "삼성전자"
        assert t["code"] == "A005930"
        assert t["market"] == "KR"
        assert t["fx_rate"] == 1.0
        assert t["qty"] == 10.0
        assert t["amount_krw"] == 700000
        assert t["price_krw"] == 70000
        assert t["fee_krw"] == 100
        assert t["tax_krw"] == 0

    def test_sell_trade(self):
        """판매 거래 파싱."""
        line = self._make_line(trade_type="판매", realized="-5000")
        result = parse_krw_trades([line])
        assert len(result) == 1
        assert result[0]["type"] == "판매"

    def test_multiple_trades_across_pages(self):
        """여러 페이지에 걸친 거래."""
        page1 = self._make_line(date="2025.01.01", name="삼성전자")
        page2 = self._make_line(date="2025.01.02", name="SK하이닉스", code="A000660")
        result = parse_krw_trades([page1, page2])
        assert len(result) == 2
        assert result[0]["date"] == "2025.01.01"
        assert result[1]["name"] == "SK하이닉스"

    def test_comma_separated_amounts(self):
        """쉼표 포함 금액 파싱."""
        line = self._make_line(
            qty="1,000", amount="70,000,000", price="70,000",
            fee="1,000", tax="175,000", other_tax="0",
            realized="0", balance_qty="1,000", balance_amount="70,000,000",
        )
        result = parse_krw_trades([line])
        assert len(result) == 1
        assert result[0]["qty"] == 1000.0
        assert result[0]["amount_krw"] == 70000000
        assert result[0]["price_krw"] == 70000
        assert result[0]["tax_krw"] == 175000

    def test_fractional_qty(self):
        """소수점 수량 파싱."""
        line = self._make_line(qty="0.5")
        result = parse_krw_trades([line])
        assert len(result) == 1
        assert result[0]["qty"] == pytest.approx(0.5)

    def test_empty_pages(self):
        """빈 페이지 목록."""
        assert parse_krw_trades([]) == []

    def test_no_matching_lines(self):
        """매칭되는 거래가 없는 텍스트."""
        result = parse_krw_trades(["이 줄은 거래 형식이 아닙니다", "헤더 라인"])
        assert result == []

    def test_multiple_trades_same_page(self):
        """같은 페이지에 여러 거래."""
        lines = "\n".join([
            self._make_line(date="2025.01.01"),
            self._make_line(date="2025.01.02", trade_type="판매"),
        ])
        result = parse_krw_trades([lines])
        assert len(result) == 2

    def test_negative_realized_pnl(self):
        """음수 실현손익."""
        line = self._make_line(realized="-50000", balance_amount="-50000")
        result = parse_krw_trades([line])
        assert len(result) == 1


# ─────────────────────────────────────────────────────────────
# parse_usd_trades
# ─────────────────────────────────────────────────────────────
class TestParseUsdTrades:
    """달러 거래내역 파싱 테스트."""

    def _make_single_line_trade(self):
        """단일 라인 형식의 달러 거래 (code가 같은 줄에 있는 경우)."""
        return (
            "2025.03.10 구매 APPLE INC(USAAPL) 1,450.00 5 7,250,000\n"
            "($ 1,000.00)\n"
            "1,450,000\n"
            "($ 200.00)\n"
            "100\n"
            "($ 0.07)\n"
            "0\n"
            "($ 0.00)\n"
            "0\n"
            "($ 0.00)\n"
            "10 14,500,000\n"
            "($ 2,000.00)\n"
        )

    def test_single_line_format(self):
        """단일 라인 형식 달러 거래 파싱."""
        text = self._make_single_line_trade()
        result = parse_usd_trades([text])
        assert len(result) == 1
        t = result[0]
        assert t["date"] == "2025.03.10"
        assert t["type"] == "구매"
        assert t["name"] == "APPLE INC"
        assert t["code"] == "USAAPL"
        assert t["market"] == "US"
        assert t["fx_rate"] == pytest.approx(1450.0)
        assert t["qty"] == pytest.approx(5.0)
        assert t["amount_krw"] == 7250000

    def test_multiline_format(self):
        """멀티라인 형식 (코드가 다음 줄)."""
        text = (
            "2025.03.10 구매 NVIDIA CORP\n"
            "(USNVDA)\n"
            "1,400.00 3 4,200,000\n"
            "($ 1,000.00)\n"
            "1,400,000\n"
            "($ 333.33)\n"
            "50\n"
            "($ 0.04)\n"
            "0\n"
            "($ 0.00)\n"
            "0\n"
            "($ 0.00)\n"
            "5 7,000,000\n"
            "($ 1,666.67)\n"
        )
        result = parse_usd_trades([text])
        assert len(result) == 1
        t = result[0]
        assert t["name"] == "NVIDIA CORP"
        assert t["code"] == "USNVDA"
        assert t["qty"] == pytest.approx(3.0)

    def test_empty_pages(self):
        """빈 페이지."""
        assert parse_usd_trades([]) == []
        assert parse_usd_trades([""]) == []

    def test_header_lines_skipped(self):
        """헤더 라인은 건너뛴다."""
        text = (
            "거래일자 거래구분 종목명\n"
            "1 / 3\n"
            "수량단위: 주\n"
            "발급일: 2025.03.01\n"
            "\n"
        )
        result = parse_usd_trades([text])
        assert result == []

    def test_sell_trade(self):
        """판매 거래 파싱."""
        text = (
            "2025.04.01 판매 APPLE INC(USAAPL) 1,450.00 2 2,900,000\n"
            "($ 400.00)\n"
            "1,450,000\n"
            "($ 200.00)\n"
            "50\n"
            "($ 0.03)\n"
            "10\n"
            "($ 0.01)\n"
            "0\n"
            "($ 0.00)\n"
            "8 11,600,000\n"
            "($ 1,600.00)\n"
        )
        result = parse_usd_trades([text])
        assert len(result) == 1
        assert result[0]["type"] == "판매"

    def test_multiple_trades(self):
        """여러 달러 거래 연속 파싱."""
        trade1 = self._make_single_line_trade()
        trade2 = (
            "2025.03.11 구매 TESLA INC(USTSLA) 1,450.00 2 2,900,000\n"
            "($ 400.00)\n"
            "1,450,000\n"
            "($ 200.00)\n"
            "50\n"
            "($ 0.03)\n"
            "0\n"
            "($ 0.00)\n"
            "0\n"
            "($ 0.00)\n"
            "2 2,900,000\n"
            "($ 400.00)\n"
        )
        result = parse_usd_trades([trade1 + trade2])
        assert len(result) == 2
        assert result[0]["code"] == "USAAPL"
        assert result[1]["code"] == "USTSLA"


# ─────────────────────────────────────────────────────────────
# analyze_trades
# ─────────────────────────────────────────────────────────────
class TestAnalyzeTrades:
    """거래 분석 함수 테스트."""

    def test_kr_buy_aggregation(self):
        """KR 매수 집계."""
        trades = [
            {"date": "2025.01.01", "type": "구매", "name": "삼성전자", "code": "A005930",
             "qty": 10, "amount_krw": 700000, "price_krw": 70000,
             "fee_krw": 100, "tax_krw": 0, "other_tax_krw": 0},
            {"date": "2025.01.02", "type": "구매", "name": "삼성전자", "code": "A005930",
             "qty": 5, "amount_krw": 350000, "price_krw": 70000,
             "fee_krw": 50, "tax_krw": 0, "other_tax_krw": 0},
        ]
        kr, us = analyze_trades(trades, [])
        key = "삼성전자(A005930)"
        assert key in kr
        assert kr[key]["buys"] == 2
        assert kr[key]["buy_amount"] == 1050000
        assert kr[key]["buy_qty"] == 15
        assert kr[key]["fees"] == 150
        assert kr[key]["first_buy"] == "2025.01.01"

    def test_kr_buy_and_sell(self):
        """KR 매수 + 매도 집계."""
        trades = [
            {"date": "2025.01.01", "type": "구매", "name": "삼성전자", "code": "A005930",
             "qty": 10, "amount_krw": 700000, "price_krw": 70000,
             "fee_krw": 100, "tax_krw": 0, "other_tax_krw": 0},
            {"date": "2025.02.01", "type": "판매", "name": "삼성전자", "code": "A005930",
             "qty": 10, "amount_krw": 750000, "price_krw": 75000,
             "fee_krw": 100, "tax_krw": 175, "other_tax_krw": 0},
        ]
        kr, us = analyze_trades(trades, [])
        key = "삼성전자(A005930)"
        assert kr[key]["sells"] == 1
        assert kr[key]["sell_amount"] == 750000
        assert kr[key]["last_sell"] == "2025.02.01"
        assert kr[key]["taxes"] == 175

    def test_us_buy_aggregation(self):
        """US 매수 집계."""
        trades = [
            {"date": "2025.03.01", "type": "구매", "name": "APPLE",
             "code": "USAAPL", "qty": 5, "amount_krw": 7250000,
             "amount_usd": 5000.0, "price_krw": 1450000,
             "fee_krw": 100, "tax_krw": 0, "balance_qty": 5},
        ]
        kr, us = analyze_trades([], trades)
        assert "APPLE" in us
        assert us["APPLE"]["buys"] == 1
        assert us["APPLE"]["buy_amount_usd"] == 5000.0
        assert us["APPLE"]["buy_qty"] == 5
        assert us["APPLE"]["balance_qty"] == 5

    def test_us_sell_updates_last_sell(self):
        """US 매도 시 last_sell 업데이트."""
        trades = [
            {"date": "2025.03.01", "type": "구매", "name": "TSLA",
             "code": "USTSLA", "qty": 3, "amount_krw": 4350000,
             "amount_usd": 3000.0, "price_krw": 1450000,
             "fee_krw": 50, "tax_krw": 0, "balance_qty": 3},
            {"date": "2025.04.01", "type": "판매", "name": "TSLA",
             "code": "USTSLA", "qty": 3, "amount_krw": 5000000,
             "amount_usd": 3450.0, "price_krw": 1666666,
             "fee_krw": 50, "tax_krw": 10, "balance_qty": 0},
        ]
        kr, us = analyze_trades([], trades)
        assert us["TSLA"]["sells"] == 1
        assert us["TSLA"]["last_sell"] == "2025.04.01"
        assert us["TSLA"]["sell_amount_usd"] == pytest.approx(3450.0)

    def test_empty_trades(self):
        """빈 거래 목록."""
        kr, us = analyze_trades([], [])
        assert len(kr) == 0
        assert len(us) == 0

    def test_multiple_kr_stocks(self):
        """여러 KR 종목 분리 집계."""
        trades = [
            {"date": "2025.01.01", "type": "구매", "name": "삼성전자", "code": "A005930",
             "qty": 10, "amount_krw": 700000, "price_krw": 70000,
             "fee_krw": 100, "tax_krw": 0, "other_tax_krw": 0},
            {"date": "2025.01.01", "type": "구매", "name": "SK하이닉스", "code": "A000660",
             "qty": 5, "amount_krw": 600000, "price_krw": 120000,
             "fee_krw": 80, "tax_krw": 0, "other_tax_krw": 0},
        ]
        kr, us = analyze_trades(trades, [])
        assert len(kr) == 2
        assert "삼성전자(A005930)" in kr
        assert "SK하이닉스(A000660)" in kr

    def test_missing_optional_fields(self):
        """optional 필드 누락 시 기본값 사용."""
        trades_us = [
            {"date": "2025.03.01", "type": "구매", "name": "TEST",
             "code": "USTEST", "qty": 1, "amount_krw": 100000,
             "price_krw": 100000, "fee_krw": 0, "tax_krw": 0},
        ]
        kr, us = analyze_trades([], trades_us)
        # amount_usd 키가 없으면 .get()으로 0 반환
        assert us["TEST"]["buy_amount_usd"] == 0
