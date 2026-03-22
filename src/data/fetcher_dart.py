"""DART OpenAPI 재무제표 수집 모듈.

DART API: https://opendart.fss.or.kr/
KR 종목의 재무데이터를 yfinance 대신 공시 데이터에서 직접 수집한다.
환경변수: DART_API_KEY
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

logger = logging.getLogger(__name__)

DART_BASE = "https://opendart.fss.or.kr/api"
CORP_CODE_CACHE = Path(__file__).resolve().parent.parent.parent / "output" / "dart_corp_codes.json"


class DartFetcher:
    """DART OpenAPI를 통해 한국 상장법인 재무제표를 수집한다."""

    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv()
        self.api_key = os.getenv("DART_API_KEY", "")
        if not self.api_key:
            logger.warning("DART_API_KEY 미설정 — DART 재무데이터 수집 불가")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    # ── corp_code 매핑 ────────────────────────────────────────────────

    def _load_corp_codes(self) -> dict[str, str]:
        """DART 고유번호 파일(corpCode.xml)에서 종목코드→corp_code 매핑을 구축한다."""
        if CORP_CODE_CACHE.exists():
            age = time.time() - CORP_CODE_CACHE.stat().st_mtime
            if age < 7 * 86400:  # 7일 캐시
                try:
                    with open(CORP_CODE_CACHE, encoding="utf-8") as f:
                        return json.load(f)
                except (json.JSONDecodeError, OSError) as e:
                    logger.warning("캐시 파일 손상, 삭제 후 재다운로드: %s", e)
                    try:
                        CORP_CODE_CACHE.unlink(missing_ok=True)
                    except OSError:
                        pass

        _params = urllib.parse.urlencode({"crtfc_key": self.api_key})
        url = f"{DART_BASE}/corpCode.xml?{_params}"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = resp.read()
        except Exception as e:
            logger.error("DART corpCode 다운로드 실패: %s — %s", type(e).__name__, e)
            return {}

        mapping: dict[str, str] = {}
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
                if not names:
                    logger.error("DART corpCode ZIP 파일이 비어있습니다")
                    return {}
                xml_data = zf.read(names[0])
            root = ET.fromstring(xml_data)
            for item in root.iter("list"):
                stock_code = item.findtext("stock_code", "").strip()
                corp_code = item.findtext("corp_code", "").strip()
                if stock_code and corp_code:
                    mapping[stock_code] = corp_code
        except Exception as e:
            logger.error("DART corpCode 파싱 오류: %s", e)
            return {}

        try:
            from src.utils import atomic_json_write
            atomic_json_write(CORP_CODE_CACHE, mapping)
        except Exception as e:
            logger.warning("DART corp_code 캐시 저장 실패 (무시): %s", e)
        logger.info("DART corp_code 매핑 완료: %d건", len(mapping))
        return mapping

    def _ticker_to_corp_code(self, ticker: str, mapping: dict[str, str]) -> str | None:
        """yfinance 티커 (005930.KS) → DART corp_code."""
        stock_code = ticker.replace(".KS", "").replace(".KQ", "")
        return mapping.get(stock_code)

    # ── 재무제표 조회 ─────────────────────────────────────────────────

    def _fetch_single_account(
        self, corp_code: str, bsns_year: str, reprt_code: str = "11011", fs_div: str = "CFS",
    ) -> list[dict]:
        """단일 기업의 전체 재무제표 항목을 조회한다.
        reprt_code: 11011(사업보고서), 11012(반기), 11013(1분기), 11014(3분기)
        fs_div: CFS(연결), OFS(별도)
        """
        params = urllib.parse.urlencode({
            "crtfc_key": self.api_key,
            "corp_code": corp_code,
            "bsns_year": bsns_year,
            "reprt_code": reprt_code,
            "fs_div": fs_div,
        })
        url = f"{DART_BASE}/fnlttSinglAcntAll.json?{params}"
        for _attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=15) as resp:
                    data = json.loads(resp.read())
                if data.get("status") == "000":
                    return data.get("list") or []
                _dart_status = data.get("status", "?")
                _dart_msg = data.get("message", data.get("msg", ""))
                if _dart_status not in ("013",):  # 013=조회 데이터 없음 (정상)
                    logger.debug("DART API 상태 %s (%s/%s): %s", _dart_status, corp_code, bsns_year, _dart_msg)
                break  # 비-000 상태는 재시도 불필요
            except Exception as e:
                if _attempt < 2:
                    time.sleep(3 * (2 ** _attempt))  # 3s, 6s 지수 백오프
                    continue
                logger.warning("DART API 호출 실패 (%s/%s, %d회 재시도): %s: %s",
                               corp_code, bsns_year, _attempt + 1, type(e).__name__, e)
        return []

    def _parse_amount(self, val: str | None) -> float | None:
        """DART 금액 문자열 → float (쉼표 제거, 빈값 None)."""
        if not val or val.strip() in ("", "-"):
            return None
        try:
            return float(val.replace(",", ""))
        except (ValueError, TypeError):
            return None

    def _extract_metrics(self, items: list[dict], reprt_code: str = "11011") -> dict:
        """DART 재무제표 항목 리스트에서 핵심 지표를 추출한다.

        Args:
            items: DART API 응답 항목 리스트
            reprt_code: 보고서 코드 (11011=사업, 11012=반기, 11014=3분기)
        """
        result: dict = {}
        account_map = {
            "매출액": "revenue",
            "영업이익": "operating_income",
            "당기순이익": "net_income",
            "자산총계": "total_assets",
            "부채총계": "total_liabilities",
            "자본총계": "total_equity",
            "유동자산": "current_assets",
            "유동부채": "current_liabilities",
            "매출원가": "cost_of_goods",
            "매출총이익": "gross_profit",
        }
        # 손익계산서 항목: Q3(11014)→9개월 누적, H1(11012)→6개월 누적 → 연간화 필요
        income_keys = {"revenue", "operating_income", "net_income", "cost_of_goods", "gross_profit"}
        annualize_factor = 1.0
        if reprt_code == "11014":
            annualize_factor = 12.0 / 9.0
        elif reprt_code == "11012":
            annualize_factor = 12.0 / 6.0

        for item in items:
            name = item.get("account_nm", "").strip()
            if name in account_map:
                key = account_map[name]
                val = self._parse_amount(item.get("thstrm_amount"))
                if val is not None and key not in result:
                    result[key] = val * annualize_factor if key in income_keys else val
                # 전기(전년도) 데이터도 추출
                prev_val = self._parse_amount(item.get("frmtrm_amount"))
                if prev_val is not None:
                    prev_key = f"{key}_prev"
                    if prev_key not in result:
                        result[prev_key] = prev_val * annualize_factor if key in income_keys else prev_val
        return result

    # ── 전체 KR 유니버스 재무데이터 수집 ──────────────────────────────

    def fetch_all_kr_fundamentals(self, tickers: list[str]) -> pd.DataFrame:
        """KR 유니버스 전체의 재무데이터를 DART에서 수집한다."""
        if not self.available:
            return pd.DataFrame()

        mapping = self._load_corp_codes()
        if not mapping:
            logger.warning("DART 종목코드 매핑 실패 — KR 재무데이터 수집 불가")
            return pd.DataFrame()

        now = pd.Timestamp.now()
        # 사업보고서(11011)는 3월 말 제출, 반기(11012)는 8월, 3분기(11014)는 11월
        # 시기별 최적 보고서 선택: 1~3월은 전전년 사업보고서, 4~8월은 전년 사업보고서 등
        year_prev = str(now.year - 1)
        year_prev2 = str(now.year - 2)

        # 조회 우선순위: 최신 보고서 우선
        report_attempts = []
        if now.month >= 4:
            # 4월 이후: 전년도 사업보고서 제출 완료
            report_attempts.append((year_prev, "11011"))
        else:
            # 1~3월: 전년도 3분기/반기 보고서가 전전년 사업보고서보다 최신
            report_attempts.append((year_prev, "11014"))  # 전년 3분기 (11월 제출)
            report_attempts.append((year_prev, "11012"))  # 전년 반기 (8월 제출)
        report_attempts.append((year_prev2, "11011"))  # 전전년도 사업보고서
        # 사업보고서 누락 시 분기/반기 보고서 fallback (비표준 결산월 기업 대응)
        if now.month >= 11:
            report_attempts.append((year_prev, "11014"))  # 3분기
        elif now.month >= 4:
            report_attempts.append((year_prev, "11014"))  # 3분기 fallback
        if now.month >= 8:
            report_attempts.append((year_prev, "11012"))  # 반기
        elif now.month >= 4:
            report_attempts.append((year_prev, "11012"))  # 반기 fallback

        records = []
        success = 0
        for tk in tickers:
            corp_code = self._ticker_to_corp_code(tk, mapping)
            if not corp_code:
                continue

            items = []
            for bsns_year, reprt_code in report_attempts:
                # 연결(CFS) 우선, 없으면 별도(OFS)
                items = self._fetch_single_account(corp_code, bsns_year, reprt_code, "CFS")
                if not items:
                    items = self._fetch_single_account(corp_code, bsns_year, reprt_code, "OFS")
                if items:
                    break
            if not items:
                continue

            metrics = self._extract_metrics(items, reprt_code=reprt_code)
            if metrics:
                metrics["ticker"] = tk
                records.append(metrics)
                success += 1

            # Rate limit: 분당 600건 — 종목당 2~6 API 호출 고려하여 0.5초 간격
            time.sleep(0.5)
            if success % 30 == 0 and success > 0:
                time.sleep(3.0)

        if not records:
            logger.warning("DART 재무데이터 수집 0건 — %d종목 모두 실패", len(tickers))
            return pd.DataFrame()

        df = pd.DataFrame(records).set_index("ticker")
        logger.info("DART 재무데이터 수집 완료: %d/%d종목", success, len(tickers))
        return df


def merge_dart_fundamentals(fundamentals: pd.DataFrame, dart_df: pd.DataFrame) -> pd.DataFrame:
    """DART 데이터로 yfinance fundamentals를 보완한다. DART 우선, yfinance fallback."""
    if dart_df.empty:
        return fundamentals

    def _is_na(col: str) -> bool:
        """fundamentals에 컬럼이 없거나 NaN이면 True."""
        if col not in fundamentals.columns:
            return True
        return pd.isna(fundamentals.loc[tk, col])

    def _set(col: str, val) -> None:
        """fundamentals에 값을 설정 (컬럼 자동 생성)."""
        fundamentals.loc[tk, col] = val

    for tk in dart_df.index:
        if tk not in fundamentals.index:
            continue
        d = dart_df.loc[tk]

        # 매출액
        if pd.notna(d.get("revenue")) and _is_na("totalRevenue"):
            _set("totalRevenue", d["revenue"])

        # 순이익
        if pd.notna(d.get("net_income")) and _is_na("netIncomeToCommon"):
            _set("netIncomeToCommon", d["net_income"])

        # ROE = 순이익 / 자본총계
        equity = d.get("total_equity")
        net_income = d.get("net_income")
        if pd.notna(equity) and pd.notna(net_income) and equity > 0 and _is_na("returnOnEquity"):
            _set("returnOnEquity", net_income / equity)

        # ROA = 순이익 / 자산총계
        assets = d.get("total_assets")
        if pd.notna(assets) and pd.notna(net_income) and assets > 0 and _is_na("returnOnAssets"):
            _set("returnOnAssets", net_income / assets)

        # 매출총이익률
        revenue = d.get("revenue")
        gross_profit = d.get("gross_profit")
        if pd.notna(revenue) and pd.notna(gross_profit) and revenue > 0 and _is_na("grossMargins"):
            _set("grossMargins", gross_profit / revenue)

        # 영업이익률
        op_income = d.get("operating_income")
        if pd.notna(revenue) and pd.notna(op_income) and revenue > 0:
            if _is_na("operatingMargins"):
                _set("operatingMargins", op_income / revenue)

        # debtToEquity: yfinance는 금융부채(Total Debt)/자본총계를 사용하지만
        # DART에서는 금융부채를 분리할 수 없음 → 부채총계 사용 시 2~5배 과장
        # yfinance 값이 없으면 NaN 유지 (F-Score에서 0점 처리되어 무해)

        # 유동비율 = 유동자산 / 유동부채
        ca = d.get("current_assets")
        cl = d.get("current_liabilities")
        if pd.notna(ca) and pd.notna(cl) and cl > 0 and _is_na("currentRatio"):
            _set("currentRatio", ca / cl)

        # EBIT (영업이익) → ROIC 계산용 (yfinance 값이 없을 때만 채움)
        if pd.notna(d.get("operating_income")) and _is_na("fs_ebit"):
            _set("fs_ebit", d["operating_income"])
        # DART에서는 금융부채(차입금+사채)를 별도 구분할 수 없으므로
        # 자본총계만 사용 (total_liabilities 합산 시 total_assets가 되어 ROIC→ROA로 왜곡)
        if pd.notna(d.get("total_equity")) and _is_na("fs_invested_capital"):
            _set("fs_invested_capital", d["total_equity"])
        if pd.notna(d.get("revenue")) and _is_na("fs_revenue_latest"):
            _set("fs_revenue_latest", d["revenue"])
        if pd.notna(d.get("revenue_prev")) and _is_na("fs_revenue_3y_ago"):
            _set("fs_revenue_3y_ago", d["revenue_prev"])
            _set("fs_cagr_years", 1.0)  # 전기 대비

        # F-Score용 전년도 데이터
        if pd.notna(d.get("total_assets")) and pd.notna(d.get("total_assets_prev")):
            if d["total_assets"] > 0 and d.get("total_assets_prev", 0) > 0:
                # revenue가 없으면 NaN 유지 (0 기록 시 F-Score 왜곡)
                if pd.notna(revenue) and revenue:
                    _set("fs_asset_turnover", revenue / d["total_assets"])
                _rev_prev = d.get("revenue_prev")
                if pd.notna(_rev_prev) and _rev_prev:
                    _set("fs_asset_turnover_prev", _rev_prev / d["total_assets_prev"])

        shares = fundamentals.loc[tk, "sharesOutstanding"] if "sharesOutstanding" in fundamentals.columns else None
        if pd.notna(shares):
            _set("fs_shares_prev", shares)  # 근사값 (DART에서 전기 주식수 미제공 시)

    logger.info("DART → yfinance 보완 완료: %d종목", len(dart_df))
    return fundamentals
