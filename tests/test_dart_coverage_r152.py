"""R152 fetcher_dart.py 핵심 함수 커버리지 보강."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
from xml.etree import ElementTree as ET

import pandas as pd
import pytest


# ── _load_corp_codes 테스트 ───────────────────────────────────────

class TestLoadCorpCodes:

    def _make_fetcher(self):
        from src.data.fetcher_dart import DartFetcher
        fetcher = object.__new__(DartFetcher)
        fetcher.api_key = "test_key"
        return fetcher

    def _make_corp_xml_zip(self, codes: dict[str, str]) -> bytes:
        """corp_code XML을 ZIP으로 패키징."""
        root = ET.Element("result")
        for stock_code, corp_code in codes.items():
            item = ET.SubElement(root, "list")
            ET.SubElement(item, "stock_code").text = stock_code
            ET.SubElement(item, "corp_code").text = corp_code
        xml_bytes = ET.tostring(root, encoding="utf-8")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("CORPCODE.xml", xml_bytes)
        return buf.getvalue()

    def test_cache_hit(self, tmp_path, monkeypatch):
        """캐시 파일이 최신이면 네트워크 호출 없이 반환."""
        import src.data.fetcher_dart as dart_mod

        cache_file = tmp_path / "dart_corp_codes.json"
        expected = {"005930": "00126380"}
        cache_file.write_text(json.dumps(expected), encoding="utf-8")
        monkeypatch.setattr(dart_mod, "CORP_CODE_CACHE", cache_file)

        fetcher = self._make_fetcher()
        result = fetcher._load_corp_codes()
        assert result == expected

    def test_cache_expired_refetches(self, tmp_path, monkeypatch):
        """캐시가 7일 초과면 재다운로드."""
        import time
        import src.data.fetcher_dart as dart_mod

        cache_file = tmp_path / "dart_corp_codes.json"
        cache_file.write_text("{}", encoding="utf-8")
        # 파일 mtime을 8일 전으로 설정
        import os
        old_time = time.time() - 8 * 86400
        os.utime(cache_file, (old_time, old_time))
        monkeypatch.setattr(dart_mod, "CORP_CODE_CACHE", cache_file)

        zip_data = self._make_corp_xml_zip({"005930": "00126380"})

        mock_resp = MagicMock()
        mock_resp.read.return_value = zip_data
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            fetcher = self._make_fetcher()
            result = fetcher._load_corp_codes()

        assert "005930" in result
        assert result["005930"] == "00126380"

    def test_corrupted_cache_refetches(self, tmp_path, monkeypatch):
        """캐시 JSON이 손상되면 재다운로드."""
        import src.data.fetcher_dart as dart_mod

        cache_file = tmp_path / "dart_corp_codes.json"
        cache_file.write_text("not valid json!!!", encoding="utf-8")
        monkeypatch.setattr(dart_mod, "CORP_CODE_CACHE", cache_file)

        zip_data = self._make_corp_xml_zip({"000660": "00164742"})

        mock_resp = MagicMock()
        mock_resp.read.return_value = zip_data
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            fetcher = self._make_fetcher()
            result = fetcher._load_corp_codes()

        assert "000660" in result

    def test_network_failure_returns_empty(self, tmp_path, monkeypatch):
        """네트워크 실패 시 빈 dict 반환."""
        import src.data.fetcher_dart as dart_mod

        monkeypatch.setattr(dart_mod, "CORP_CODE_CACHE", tmp_path / "nonexistent.json")

        with patch("urllib.request.urlopen", side_effect=OSError("DNS failure")):
            fetcher = self._make_fetcher()
            result = fetcher._load_corp_codes()

        assert result == {}


# ── _fetch_single_account 테스트 ──────────────────────────────────

class TestFetchSingleAccount:

    def _make_fetcher(self):
        from src.data.fetcher_dart import DartFetcher
        fetcher = object.__new__(DartFetcher)
        fetcher.api_key = "test_key"
        return fetcher

    def test_success_status_000(self):
        """status=000이면 list 반환."""
        fetcher = self._make_fetcher()
        response_data = json.dumps({
            "status": "000",
            "list": [{"account_nm": "매출액", "thstrm_amount": "1,000,000"}],
        }).encode()

        mock_resp = MagicMock()
        mock_resp.read.return_value = response_data
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = fetcher._fetch_single_account("00126380", "2024")

        assert len(result) == 1
        assert result[0]["account_nm"] == "매출액"

    def test_status_not_000_returns_empty(self):
        """status != 000이면 빈 리스트."""
        fetcher = self._make_fetcher()
        response_data = json.dumps({
            "status": "013",
            "message": "조회된 데이터가 없습니다.",
        }).encode()

        mock_resp = MagicMock()
        mock_resp.read.return_value = response_data
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = fetcher._fetch_single_account("00126380", "2024")

        assert result == []

    def test_network_error_returns_empty(self):
        """네트워크 에러 시 빈 리스트."""
        fetcher = self._make_fetcher()

        with patch("urllib.request.urlopen", side_effect=TimeoutError("timeout")):
            result = fetcher._fetch_single_account("00126380", "2024")

        assert result == []


# ── fetch_all_kr_fundamentals 테스트 ──────────────────────────────

class TestFetchAllKrFundamentals:

    def _make_fetcher(self, available=True):
        from src.data.fetcher_dart import DartFetcher
        fetcher = object.__new__(DartFetcher)
        fetcher.api_key = "test_key" if available else ""
        return fetcher

    def test_not_available_returns_empty(self):
        """API 키 없으면 빈 DataFrame."""
        fetcher = self._make_fetcher(available=False)
        result = fetcher.fetch_all_kr_fundamentals(["005930.KS"])
        assert result.empty

    def test_empty_mapping_returns_empty(self):
        """corp_code 매핑 빈 dict이면 빈 DataFrame."""
        fetcher = self._make_fetcher()
        with patch.object(fetcher, "_load_corp_codes", return_value={}):
            result = fetcher.fetch_all_kr_fundamentals(["005930.KS"])
        assert result.empty

    @patch("time.sleep")
    def test_cfs_fallback_to_ofs(self, mock_sleep):
        """CFS 비어있으면 OFS로 fallback."""
        fetcher = self._make_fetcher()
        mapping = {"005930": "00126380"}

        items = [{"account_nm": "매출액", "thstrm_amount": "300,000,000,000"}]

        call_count = {"n": 0}
        def mock_fetch(corp, year, reprt, fs_div):
            call_count["n"] += 1
            if fs_div == "CFS":
                return []  # CFS 비어있음
            return items  # OFS fallback

        with patch.object(fetcher, "_load_corp_codes", return_value=mapping):
            with patch.object(fetcher, "_fetch_single_account", side_effect=mock_fetch):
                result = fetcher.fetch_all_kr_fundamentals(["005930.KS"])

        assert not result.empty
        assert "005930.KS" in result.index
        # CFS 1회 + OFS 1회 호출
        assert call_count["n"] >= 2

    @patch("time.sleep")
    def test_no_data_returns_empty_row(self, mock_sleep):
        """모든 보고서에 데이터 없으면 해당 종목 스킵."""
        fetcher = self._make_fetcher()
        mapping = {"005930": "00126380"}

        with patch.object(fetcher, "_load_corp_codes", return_value=mapping):
            with patch.object(fetcher, "_fetch_single_account", return_value=[]):
                result = fetcher.fetch_all_kr_fundamentals(["005930.KS"])

        assert result.empty


# ── atomic_csv_write 테스트 ───────────────────────────────────────

class TestAtomicCsvWrite:

    def test_basic_write(self, tmp_path):
        """기본 CSV 쓰기 (index=False 기본값)."""
        from src.utils import atomic_csv_write

        path = tmp_path / "test.csv"
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        atomic_csv_write(path, df)

        loaded = pd.read_csv(path)
        assert len(loaded) == 3
        assert list(loaded.columns) == ["a", "b"]

    def test_encoding_utf8_sig(self, tmp_path):
        """UTF-8-SIG 인코딩 확인."""
        from src.utils import atomic_csv_write

        path = tmp_path / "test.csv"
        df = pd.DataFrame({"이름": ["삼성", "현대"]})
        atomic_csv_write(path, df)

        with open(path, "rb") as f:
            raw = f.read()
        # BOM 존재 확인
        assert raw[:3] == b"\xef\xbb\xbf"

    def test_overwrites_existing(self, tmp_path):
        """기존 파일 덮어쓰기."""
        from src.utils import atomic_csv_write

        path = tmp_path / "test.csv"
        df1 = pd.DataFrame({"a": [1]})
        df2 = pd.DataFrame({"a": [2, 3]})
        atomic_csv_write(path, df1)
        atomic_csv_write(path, df2)

        loaded = pd.read_csv(path, index_col=0)
        assert len(loaded) == 2
