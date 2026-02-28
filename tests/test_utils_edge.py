"""유틸리티 모듈 (atomic_json_write) 엣지 케이스 테스트."""

import json
import os
import threading
from pathlib import Path

import pytest

from src.utils import atomic_json_write


class TestAtomicJsonWriteBasic:
    """기본 쓰기 + 읽기."""

    def test_write_and_read_back(self, tmp_path):
        """쓰기 후 읽기 → 동일한 데이터."""
        filepath = tmp_path / "test.json"
        data = {"key": "value", "number": 42, "nested": {"a": [1, 2, 3]}}
        atomic_json_write(filepath, data)
        with open(filepath, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == data

    def test_creates_parent_directories(self, tmp_path):
        """중간 디렉토리 자동 생성."""
        filepath = tmp_path / "deep" / "nested" / "dir" / "test.json"
        data = {"created": True}
        atomic_json_write(filepath, data)
        assert filepath.exists()
        with open(filepath, encoding="utf-8") as f:
            assert json.load(f) == data

    def test_overwrites_existing_file(self, tmp_path):
        """기존 파일 덮어쓰기."""
        filepath = tmp_path / "test.json"
        atomic_json_write(filepath, {"version": 1})
        atomic_json_write(filepath, {"version": 2})
        with open(filepath, encoding="utf-8") as f:
            assert json.load(f)["version"] == 2

    def test_unicode_content(self, tmp_path):
        """한글 등 유니코드 정상 저장."""
        filepath = tmp_path / "unicode.json"
        data = {"이름": "테스트", "emoji": "OK"}
        atomic_json_write(filepath, data)
        with open(filepath, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["이름"] == "테스트"

    def test_empty_dict(self, tmp_path):
        """빈 딕셔너리 쓰기."""
        filepath = tmp_path / "empty.json"
        atomic_json_write(filepath, {})
        with open(filepath, encoding="utf-8") as f:
            assert json.load(f) == {}

    def test_large_data(self, tmp_path):
        """큰 데이터 쓰기 (10000 키)."""
        filepath = tmp_path / "large.json"
        data = {f"key_{i}": i for i in range(10000)}
        atomic_json_write(filepath, data)
        with open(filepath, encoding="utf-8") as f:
            loaded = json.load(f)
        assert len(loaded) == 10000

    def test_no_temp_file_left_on_success(self, tmp_path):
        """성공 시 임시 파일이 남지 않음."""
        filepath = tmp_path / "clean.json"
        atomic_json_write(filepath, {"ok": True})
        files = list(tmp_path.iterdir())
        assert len(files) == 1
        assert files[0].name == "clean.json"


class TestAtomicJsonWriteConcurrency:
    """동시 쓰기 안전성."""

    def test_concurrent_writes_no_corruption(self, tmp_path):
        """10개 스레드 동시 쓰기 → 최종 파일이 유효한 JSON.

        Windows에서 os.replace()가 다른 프로세스의 파일 잠금과 충돌할 수 있으므로
        PermissionError는 허용하되, 최종 파일은 유효한 JSON이어야 한다.
        """
        filepath = tmp_path / "concurrent.json"

        def writer(thread_id):
            for i in range(20):
                try:
                    atomic_json_write(filepath, {"thread": thread_id, "iter": i})
                except PermissionError:
                    pass  # Windows file locking — expected

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 최종 파일이 유효한 JSON
        assert filepath.exists()
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        assert "thread" in data and "iter" in data

    def test_concurrent_writes_to_different_files(self, tmp_path):
        """서로 다른 파일에 동시 쓰기."""
        errors = []

        def writer(thread_id):
            try:
                fp = tmp_path / f"file_{thread_id}.json"
                atomic_json_write(fp, {"id": thread_id})
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        for i in range(20):
            fp = tmp_path / f"file_{i}.json"
            with open(fp, encoding="utf-8") as f:
                assert json.load(f)["id"] == i


class TestAtomicJsonWriteFailure:
    """실패 시 원본 파일 보존."""

    def test_non_serializable_data_raises(self, tmp_path):
        """직렬화 불가능한 데이터 → 예외 + 파일 미생성."""
        filepath = tmp_path / "bad.json"
        with pytest.raises(TypeError):
            atomic_json_write(filepath, {"func": lambda x: x})
        assert not filepath.exists()

    def test_original_preserved_on_failure(self, tmp_path):
        """실패 시 기존 파일이 손상되지 않음."""
        filepath = tmp_path / "preserve.json"
        original = {"original": True}
        atomic_json_write(filepath, original)

        # 직렬화 불가능한 객체로 덮어쓰기 시도
        with pytest.raises(TypeError):
            atomic_json_write(filepath, {"bad": set([1, 2, 3])})

        # 원본 파일 보존
        with open(filepath, encoding="utf-8") as f:
            assert json.load(f) == original

    def test_no_temp_file_left_on_failure(self, tmp_path):
        """실패 시 임시 파일이 남지 않음."""
        filepath = tmp_path / "no_temp.json"
        try:
            atomic_json_write(filepath, {"bad": object()})
        except TypeError:
            pass
        # tmp 파일이 남아있으면 안 됨
        tmp_files = [f for f in tmp_path.iterdir() if f.suffix == ".tmp"]
        assert len(tmp_files) == 0


class TestAtomicJsonWritePathTypes:
    """다양한 경로 타입 지원."""

    def test_pathlib_path(self, tmp_path):
        fp = tmp_path / "pathlib.json"
        atomic_json_write(fp, {"type": "pathlib"})
        assert fp.exists()

    def test_path_with_spaces(self, tmp_path):
        """공백이 포함된 경로."""
        dir_with_space = tmp_path / "dir with spaces"
        dir_with_space.mkdir()
        fp = dir_with_space / "test.json"
        atomic_json_write(fp, {"spaces": True})
        with open(fp, encoding="utf-8") as f:
            assert json.load(f)["spaces"] is True
