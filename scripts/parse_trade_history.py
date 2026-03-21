"""거래내역서 PDF → CSV 변환 스크립트.

증권사 거래내역서 PDF를 파싱하여 output/trade_history.csv로 저장한다.
대시보드 거래 캘린더 탭에서 사용한다.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _num(s: str) -> float:
    """콤마 제거 후 float 변환."""
    return float(s.replace(",", ""))


def parse_trade_pdf(pdf_path: str | Path, password: str | None = None) -> list[dict]:
    if password is None:
        password = os.environ.get("PDF_PASSWORD", "")
    """거래내역서 PDF에서 거래 내역을 파싱한다."""
    import pdfplumber

    records: list[dict] = []

    currency = "KRW"

    with pdfplumber.open(str(pdf_path), password=password) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue

            for line in text.split("\n"):
                # 통화 섹션 감지
                if "원화 거래내역" in line:
                    currency = "KRW"
                    continue
                if "달러 거래내역" in line:
                    currency = "USD"
                    continue

                # 보조행 건너뛰기
                if line.strip().startswith("($"):
                    continue
                if "거래일자" in line and "거래구분" in line:
                    continue
                if "수량단위" in line or "발급" in line:
                    continue

                # 거래 데이터행: YYYY.MM.DD 구매|판매 ...
                m = re.match(r"(\d{4}\.\d{2}\.\d{2})\s+(구매|판매)\s+", line)
                if not m:
                    continue

                date_str = m.group(1).replace(".", "-")
                trade_type = "매수" if m.group(2) == "구매" else "매도"

                rest = line[m.end():]

                # 종목명(코드) 추출 — 코드는 괄호 안 영문숫자
                code_match = re.search(r"\(([A-Z0-9.]+)\)", rest)
                if not code_match:
                    continue

                name = rest[:code_match.start()].strip()
                code = code_match.group(1)
                nums_str = rest[code_match.end():]

                # 모든 숫자 필드 추출
                nums = re.findall(r"-?[\d,]+\.?\d*", nums_str)
                if len(nums) < 4:
                    continue

                try:
                    if currency == "USD":
                        fx_rate = _num(nums[0])
                        qty = _num(nums[1])
                        amount = _num(nums[2])
                        price = _num(nums[3])
                        fee = _num(nums[4]) if len(nums) > 4 else 0
                    else:
                        fx_rate = 0
                        qty = _num(nums[0])
                        amount = _num(nums[1])
                        price = _num(nums[2])
                        fee = _num(nums[3]) if len(nums) > 3 else 0
                except (IndexError, ValueError):
                    continue

                if amount <= 0:
                    continue

                records.append({
                    "date": date_str,
                    "type": trade_type,
                    "name": name,
                    "code": code,
                    "currency": currency,
                    "fx_rate": fx_rate,
                    "qty": qty,
                    "amount_krw": amount,
                    "price_krw": price,
                    "fee": fee,
                })

    return records


def main():
    pdf_files = [
        ROOT / "거래내역서_20240921-20250920.pdf",
        ROOT / "거래내역서_20250921_20260308.pdf",
    ]

    all_records = []
    for pdf_path in pdf_files:
        if not pdf_path.exists():
            print(f"파일 없음: {pdf_path}")
            continue
        print(f"파싱 중: {pdf_path.name}")
        records = parse_trade_pdf(pdf_path)
        all_records.extend(records)
        print(f"  → {len(records)}건 추출")

    if not all_records:
        print("추출된 거래 없음")
        return

    df = pd.DataFrame(all_records)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)

    # 중복 제거 (동일 날짜+종목+타입+수량+금액)
    df = df.drop_duplicates(subset=["date", "type", "name", "qty", "amount_krw"])

    from src.utils import atomic_csv_write
    out_path = ROOT / "output" / "trade_history.csv"
    atomic_csv_write(out_path, df, index=False)
    print(f"\n저장 완료: {out_path} ({len(df)}건)")
    print(f"기간: {df['date'].min().date()} ~ {df['date'].max().date()}")
    print(f"매수: {len(df[df['type'] == '매수'])}건, 매도: {len(df[df['type'] == '매도'])}건")
    print(f"\nKRW: {len(df[df['currency'] == 'KRW'])}건, USD: {len(df[df['currency'] == 'USD'])}건")

    # 검증: 첫 몇 건 출력
    print("\n--- 샘플 (처음 5건) ---")
    print(df.head().to_string())
    print("\n--- 샘플 (USD 처음 5건) ---")
    print(df[df["currency"] == "USD"].head().to_string())


if __name__ == "__main__":
    main()
