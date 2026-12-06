from __future__ import annotations

import gzip

import pytest

from jsonl_dataset_lint.reader import DatasetReadError, read_dataset

from .conftest import write_jsonl, write_lines


def test_reads_plain_jsonl(tmp_path):
    path = write_jsonl(tmp_path / "d.jsonl", [{"a": 1}, {"a": 2}])
    loaded = read_dataset(path)
    assert len(loaded.records) == 2
    assert [r.data for r in loaded.records] == [{"a": 1}, {"a": 2}]
    assert loaded.blank_lines == 0
    assert loaded.issues == []


def test_reads_gzip(tmp_path):
    path = write_jsonl(tmp_path / "d.jsonl.gz", [{"a": 1}], gz=True)
    loaded = read_dataset(path)
    assert loaded.records[0].data == {"a": 1}


def test_line_numbers_start_at_one(tmp_path):
    path = write_jsonl(tmp_path / "d.jsonl", [{"a": 1}])
    loaded = read_dataset(path)
    assert loaded.records[0].line == 1
    assert loaded.records[0].index == 0


def test_blank_lines_are_counted_not_records(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", ['{"a": 1}', "", '   ', '{"a": 2}'])
    loaded = read_dataset(path)
    assert len(loaded.records) == 2
    assert loaded.blank_lines == 2
    assert loaded.issues[0].code == "blank-line"
    assert loaded.issues[0].level == "warning"
    assert [r.line for r in loaded.records] == [1, 4]


def test_invalid_json_kept_as_record_with_error(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", ['{"a": 1}', '{"a": '])
    loaded = read_dataset(path)
    assert len(loaded.records) == 2
    assert loaded.records[1].data is None
    error = loaded.records[1].error
    assert error is not None
    assert error.code == "invalid-json"
    assert error.line == 2
    assert error.record == 1


def test_bom_is_stripped(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_bytes(b'\xef\xbb\xbf{"a": 1}\n')
    loaded = read_dataset(path)
    assert loaded.records[0].data == {"a": 1}


def test_crlf_is_handled(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_bytes(b'{"a": 1}\r\n{"a": 2}\r\n')
    loaded = read_dataset(path)
    assert [r.data for r in loaded.records] == [{"a": 1}, {"a": 2}]


def test_missing_file_raises(tmp_path):
    with pytest.raises(DatasetReadError, match="not found"):
        read_dataset(tmp_path / "nope.jsonl")


def test_directory_raises(tmp_path):
    with pytest.raises(DatasetReadError, match="directory"):
        read_dataset(tmp_path)


def test_empty_file_is_an_error_issue(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", [])
    loaded = read_dataset(path)
    assert loaded.records == []
    assert loaded.issues[-1].code == "empty-file"
    assert loaded.issues[-1].level == "error"


def test_non_utf8_raises(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_bytes(b'{"a": "\xff"}\n')
    with pytest.raises(DatasetReadError, match="UTF-8"):
        read_dataset(path)


def test_corrupt_gzip_raises(tmp_path):
    path = tmp_path / "d.jsonl.gz"
    path.write_bytes(b"not really gzip")
    with pytest.raises(DatasetReadError):
        read_dataset(path)


def test_unicode_preserved(tmp_path):
    path = write_jsonl(tmp_path / "d.jsonl", [{"text": "고양이 🐈"}])
    loaded = read_dataset(path)
    assert loaded.records[0].data["text"] == "고양이 🐈"


def test_top_level_list_is_loaded(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", ["[1, 2, 3]"])
    loaded = read_dataset(path)
    assert loaded.records[0].data == [1, 2, 3]


def test_gzip_output_matches_plain(tmp_path):
    records = [{"a": 1}, {"a": 2}]
    plain = read_dataset(write_jsonl(tmp_path / "a.jsonl", records))
    packed = read_dataset(write_jsonl(tmp_path / "a.jsonl.gz", records, gz=True))
    assert [r.data for r in plain.records] == [r.data for r in packed.records]


def test_gzip_file_has_correct_suffix(tmp_path):
    path = write_jsonl(tmp_path / "d.jsonl.gz", [{"a": 1}], gz=True)
    assert gzip.decompress(path.read_bytes()).startswith(b'{"a"')
