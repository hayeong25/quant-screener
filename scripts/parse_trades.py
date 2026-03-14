"""거래내역서 PDF 파싱 및 수익률 분석 스크립트."""
import os
import pypdf
import re
import csv
import json
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"


def parse_krw_trades(pages_text: list[str]) -> list[dict]:
    """원화 거래내역 파싱."""
    trades = []
    for page_text in pages_text:
        for line in page_text.split("\n"):
            m = re.match(
                r"(\d{4}\.\d{2}\.\d{2})\s+(구매|판매)\s+(.+?)\((A\d+)\)\s+"
                r"(\d[\d,]*(?:\.\d+)?)\s+"
                r"([\d,]+)\s+"
                r"([\d,]+)\s+"
                r"([\d,]+)\s+"
                r"([\d,]+)\s+"
                r"([\d,]+)\s+"
                r"(-?[\d,]+)\s+"
                r"(-?\d[\d,]*)\s+"
                r"(-?[\d,]+)",
                line.strip(),
            )
            if m:
                trades.append({
                    "date": m.group(1),
                    "type": m.group(2),
                    "name": m.group(3).strip(),
                    "code": m.group(4),
                    "market": "KR",
                    "fx_rate": 1.0,
                    "qty": float(m.group(5).replace(",", "")),
                    "amount_krw": int(m.group(6).replace(",", "")),
                    "price_krw": int(m.group(7).replace(",", "")),
                    "fee_krw": int(m.group(8).replace(",", "")),
                    "tax_krw": int(m.group(9).replace(",", "")),
                    "other_tax_krw": int(m.group(10).replace(",", "")),
                })
    return trades


def parse_usd_trades(pages_text: list[str]) -> list[dict]:
    """달러 거래내역 파싱 (멀티라인 포맷)."""
    trades = []
    full_text = "\n".join(pages_text)
    lines = full_text.split("\n")

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Skip headers, page numbers, empty
        if (
            line.startswith("거래일자")
            or re.match(r"^\d+ / \d+", line)
            or line.startswith("수량단위")
            or line.startswith("발급")
            or line.startswith("종목")
            or line.startswith("원화")
            or line.startswith("달러")
            or line.startswith("거래구분")
            or line.startswith("조회")
            or line.startswith("요청")
            or line.startswith("성명")
            or line.startswith("계좌")
            or line.startswith("거래내역서")
            or re.match(r"^\d{8}\s*$", line)  # 날짜만 있는 줄 (발급일 등)
            or "표시할 내역" in line
            or not line
        ):
            i += 1
            continue

        # Match: date type name(UScode) fx_rate qty amount_krw
        m1 = re.match(
            r"^(\d{4}\.\d{2}\.\d{2})\s+(구매|판매)\s+(.+?)\((US[\w]+)\)\s+([\d,]+\.\d+)\s+([\d,.]+)\s+([\d,]+)$",
            line,
        )
        # Match: date type name (code on next line)
        m2 = re.match(
            r"^(\d{4}\.\d{2}\.\d{2})\s+(구매|판매)\s+(.+?)$",
            line,
        )

        if m1:
            date, trade_type, name, code = m1.group(1), m1.group(2), m1.group(3).strip(), m1.group(4)
            fx_rate = float(m1.group(5).replace(",", ""))
            qty = float(m1.group(6).replace(",", ""))
            amount_krw = int(m1.group(7).replace(",", ""))
            i += 1
        elif m2:
            date, trade_type, name = m2.group(1), m2.group(2), m2.group(3).strip()
            # Check if name already has code
            code_in_name = re.search(r"\((US[\w]+)\)$", name)
            if code_in_name:
                code = code_in_name.group(1)
                name = name[: code_in_name.start()].strip()
                # Rest of numbers on same line?
                rest = line[m2.end():].strip()
                if rest:
                    nums = re.findall(r"[\d,]+(?:\.\d+)?", rest)
                    if len(nums) >= 3:
                        fx_rate = float(nums[0].replace(",", ""))
                        qty = float(nums[1].replace(",", ""))
                        amount_krw = int(float(nums[2].replace(",", "")))
                    else:
                        i += 1
                        continue
                else:
                    i += 1
                    continue
                i += 1
            else:
                # Next line should have (UScode)
                i += 1
                if i >= len(lines):
                    break
                code_line = lines[i].strip()
                code_m = re.match(r"\((US[\w]+)\)", code_line)
                if not code_m:
                    continue
                code = code_m.group(1)
                i += 1
                if i >= len(lines):
                    break
                # This line has: fx_rate qty amount_krw
                num_line = lines[i].strip()
                nums = re.findall(r"[\d,]+(?:\.\d+)?", num_line)
                if len(nums) >= 3:
                    fx_rate = float(nums[0].replace(",", ""))
                    qty = float(nums[1].replace(",", ""))
                    amount_krw = int(float(nums[2].replace(",", "")))
                else:
                    continue
                i += 1
        else:
            i += 1
            continue

        # Parse remaining lines: ($ amount_usd), price_krw, ($ price_usd),
        # fee_krw, ($ fee_usd), tax_krw, ($ tax_usd), other, ($other),
        # balance_qty balance_krw, ($ balance_usd)

        def read_val_and_usd():
            nonlocal i
            # current line already consumed; next is ($ usd)
            usd_val = 0.0
            if i < len(lines):
                um = re.search(r"\$\s*([\d,]+(?:\.\d+)?)", lines[i].strip())
                if um:
                    usd_val = float(um.group(1).replace(",", ""))
                i += 1
            return usd_val

        amount_usd = read_val_and_usd()

        # price_krw
        price_krw = 0
        if i < len(lines):
            pn = re.findall(r"[\d,]+(?:\.\d+)?", lines[i].strip())
            if pn:
                price_krw = int(float(pn[0].replace(",", "")))
            i += 1
        price_usd = read_val_and_usd()

        # fee
        fee_krw = 0
        if i < len(lines):
            fn = re.findall(r"[\d,]+(?:\.\d+)?", lines[i].strip())
            if fn:
                fee_krw = int(round(float(fn[0].replace(",", ""))))
            i += 1
        fee_usd = read_val_and_usd()

        # tax
        tax_krw = 0
        if i < len(lines):
            tn = re.findall(r"[\d,]+(?:\.\d+)?", lines[i].strip())
            if tn:
                tax_krw = int(round(float(tn[0].replace(",", ""))))
            i += 1
        tax_usd = read_val_and_usd()

        # 변제/연체합
        if i < len(lines):
            i += 1  # skip krw
        read_val_and_usd()  # skip usd

        # balance_qty balance_krw
        balance_qty = 0.0
        if i < len(lines):
            bn = re.findall(r"[\d,]+(?:\.\d+)?", lines[i].strip())
            if len(bn) >= 1:
                balance_qty = float(bn[0].replace(",", ""))
            i += 1
        read_val_and_usd()  # skip balance usd

        trades.append({
            "date": date,
            "type": trade_type,
            "name": name,
            "code": code,
            "market": "US",
            "fx_rate": fx_rate,
            "qty": qty,
            "amount_krw": amount_krw,
            "amount_usd": amount_usd,
            "price_krw": price_krw,
            "price_usd": price_usd,
            "fee_krw": fee_krw,
            "tax_krw": tax_krw,
            "balance_qty": balance_qty,
        })

    return trades


def analyze_trades(krw_trades, usd_trades):
    """거래 분석 및 수익률 계산."""
    # ── KR 종목별 집계 ──
    kr_stocks = defaultdict(lambda: {
        "buys": 0, "sells": 0, "buy_amount": 0, "sell_amount": 0,
        "buy_qty": 0, "sell_qty": 0, "fees": 0, "taxes": 0, "other_taxes": 0,
        "first_buy": None, "last_sell": None,
    })
    for t in krw_trades:
        s = kr_stocks[f"{t['name']}({t['code']})"]
        if t["type"] == "구매":
            s["buys"] += 1
            s["buy_amount"] += t["amount_krw"]
            s["buy_qty"] += t["qty"]
            if not s["first_buy"]:
                s["first_buy"] = t["date"]
        else:
            s["sells"] += 1
            s["sell_amount"] += t["amount_krw"]
            s["sell_qty"] += t["qty"]
            s["last_sell"] = t["date"]
        s["fees"] += t["fee_krw"]
        s["taxes"] += t["tax_krw"]
        s["other_taxes"] += t.get("other_tax_krw", 0)

    # ── US 종목별 집계 ──
    us_stocks = defaultdict(lambda: {
        "buys": 0, "sells": 0, "buy_amount_krw": 0, "sell_amount_krw": 0,
        "buy_amount_usd": 0, "sell_amount_usd": 0,
        "buy_qty": 0, "sell_qty": 0, "fees_krw": 0, "taxes_krw": 0,
        "balance_qty": 0, "first_buy": None, "last_sell": None,
    })
    for t in usd_trades:
        s = us_stocks[t["name"]]
        if t["type"] == "구매":
            s["buys"] += 1
            s["buy_amount_krw"] += t["amount_krw"]
            s["buy_amount_usd"] += t.get("amount_usd", 0)
            s["buy_qty"] += t["qty"]
            if not s["first_buy"]:
                s["first_buy"] = t["date"]
        else:
            s["sells"] += 1
            s["sell_amount_krw"] += t["amount_krw"]
            s["sell_amount_usd"] += t.get("amount_usd", 0)
            s["sell_qty"] += t["qty"]
            s["last_sell"] = t["date"]
        s["fees_krw"] += t["fee_krw"]
        s["taxes_krw"] += t["tax_krw"]
        s["balance_qty"] = t.get("balance_qty", s["balance_qty"])

    return kr_stocks, us_stocks


def main():
    # ── PDF 파싱 ──
    pdf1 = PROJECT_ROOT / "거래내역서_20240921-20250920.pdf"
    pdf2 = PROJECT_ROOT / "거래내역서_20250921_20260308.pdf"

    pdf_password = os.environ.get("PDF_PASSWORD", "")
    if not pdf_password:
        raise SystemExit("환경변수 PDF_PASSWORD를 설정하세요. (예: set PDF_PASSWORD=xxxx)")

    if not pdf1.exists():
        raise SystemExit(f"PDF 파일을 찾을 수 없습니다: {pdf1}")
    if not pdf2.exists():
        raise SystemExit(f"PDF 파일을 찾을 수 없습니다: {pdf2}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    reader1 = pypdf.PdfReader(str(pdf1))
    reader1.decrypt(pdf_password)
    pages1 = [p.extract_text() or "" for p in reader1.pages]

    reader2 = pypdf.PdfReader(str(pdf2))
    reader2.decrypt(pdf_password)
    pages2 = [p.extract_text() or "" for p in reader2.pages]

    krw_trades = parse_krw_trades(pages1)
    print(f"PDF1 원화 거래: {len(krw_trades)}건")

    # PDF1에 달러 섹션이 있으면 파싱
    pdf1_full = "\n".join(pages1)
    usd_from_pdf1 = []
    if "달러 거래내역" in pdf1_full:
        usd_start_idx = None
        for pi, pt in enumerate(pages1):
            if "달러 거래내역" in pt:
                usd_start_idx = pi
                break
        if usd_start_idx is not None:
            usd_from_pdf1 = parse_usd_trades(pages1[usd_start_idx:])
            print(f"PDF1 달러 거래: {len(usd_from_pdf1)}건")

    usd_trades = parse_usd_trades(pages2)
    print(f"PDF2 달러 거래: {len(usd_trades)}건")

    all_usd = usd_from_pdf1 + usd_trades

    # ── 분석 ──
    kr_stocks, us_stocks = analyze_trades(krw_trades, all_usd)

    # ── KR 결과 출력 ──
    print("\n" + "=" * 80)
    print("KR 주식 거래 분석")
    print("=" * 80)
    total_kr_realized = 0
    total_kr_cost = 0
    kr_results = []
    for name, s in sorted(kr_stocks.items()):
        net_qty = s["buy_qty"] - s["sell_qty"]
        total_cost = s["fees"] + s["taxes"] + s["other_taxes"]
        realized = s["sell_amount"] - s["buy_amount"] - total_cost
        total_kr_realized += realized
        total_kr_cost += s["buy_amount"]
        pct = (realized / s["buy_amount"] * 100) if s["buy_amount"] > 0 else 0
        status = f"보유 {net_qty:.0f}주" if abs(net_qty) > 0.01 else "청산"
        print(f"  {name:<30s} 매수{s['buy_amount']:>10,}원 매도{s['sell_amount']:>10,}원 | P&L: {realized:>+8,}원 ({pct:>+6.1f}%) | {status}")
        kr_results.append({
            "name": name, "buy_amount": s["buy_amount"], "sell_amount": s["sell_amount"],
            "realized_pnl": realized, "pnl_pct": round(pct, 2), "status": status,
            "period": f"{s['first_buy'] or '?'} ~ {s['last_sell'] or '보유중'}",
        })

    print(f"\n  KR 총 투자금: {total_kr_cost:,}원")
    print(f"  KR 총 실현 손익: {total_kr_realized:+,}원 ({total_kr_realized/total_kr_cost*100 if total_kr_cost else 0.0:+.1f}%)")

    # ── US 결과 출력 ──
    print("\n" + "=" * 80)
    print("US 주식 거래 분석")
    print("=" * 80)
    total_us_buy = 0
    total_us_sell = 0
    total_us_fees = 0
    us_results = []
    for name, s in sorted(us_stocks.items()):
        net_qty = s["buy_qty"] - s["sell_qty"]
        total_us_buy += s["buy_amount_krw"]
        total_us_sell += s["sell_amount_krw"]
        total_us_fees += s["fees_krw"] + s["taxes_krw"]
        status = f"보유 {net_qty:.6f}주" if net_qty > 0.0001 else "청산"
        avg_buy_price = s["buy_amount_usd"] / s["buy_qty"] if s["buy_qty"] > 0 else 0
        print(f"  {name:<35s} 매수{s['buys']:>3d}건 ${s['buy_amount_usd']:>10,.2f} | 매도{s['sells']:>3d}건 ${s['sell_amount_usd']:>10,.2f} | {status} | 평단가 ${avg_buy_price:.2f}")
        us_results.append({
            "name": name, "buy_count": s["buys"], "sell_count": s["sells"],
            "buy_usd": round(s["buy_amount_usd"], 2),
            "sell_usd": round(s["sell_amount_usd"], 2),
            "buy_krw": s["buy_amount_krw"], "sell_krw": s["sell_amount_krw"],
            "net_qty": round(net_qty, 6), "avg_buy_usd": round(avg_buy_price, 2),
            "status": status,
            "period": f"{s['first_buy'] or '?'} ~ {s['last_sell'] or '보유중'}",
        })

    print(f"\n  US 총 매수: {total_us_buy:,}원")
    print(f"  US 총 매도: {total_us_sell:,}원")
    print(f"  US 총 수수료+세금: {total_us_fees:,}원")
    print(f"  US 총 거래: {len(all_usd)}건, 종목 {len(us_stocks)}개")

    # ── 결과 저장 ──
    result = {
        "kr": {
            "total_trades": len(krw_trades),
            "unique_stocks": len(kr_stocks),
            "total_invested_krw": total_kr_cost,
            "total_realized_pnl_krw": total_kr_realized,
            "realized_return_pct": round(total_kr_realized / total_kr_cost * 100 if total_kr_cost else 0, 2),
            "stocks": kr_results,
        },
        "us": {
            "total_trades": len(all_usd),
            "unique_stocks": len(us_stocks),
            "total_buy_krw": total_us_buy,
            "total_sell_krw": total_us_sell,
            "total_fees_krw": total_us_fees,
            "stocks": us_results,
        },
    }

    with open(OUTPUT_DIR / "trade_analysis.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # CSV for all trades
    all_trades = krw_trades + all_usd
    with open(OUTPUT_DIR / "trade_history_all.csv", "w", newline="", encoding="utf-8-sig") as f:
        fields = ["date", "type", "name", "code", "market", "fx_rate", "qty",
                  "amount_krw", "price_krw", "fee_krw", "tax_krw"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_trades)

    print(f"\n분석 결과 저장: {OUTPUT_DIR / 'trade_analysis.json'}")
    print(f"전체 거래 CSV: {OUTPUT_DIR / 'trade_history_all.csv'}")


if __name__ == "__main__":
    main()
