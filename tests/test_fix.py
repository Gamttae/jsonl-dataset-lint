from __future__ import annotations

import gzip
import json

from jsonl_dataset_lint.analyze import analyze_file
from jsonl_dataset_lint.fix import build_fixed_records, write_jsonl

from .conftest import chat, write_lines
from .conftest import write_jsonl as write_input


def test_drops_invalid_json(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", ['{"prompt":"a","completion":"b"}', "broken"])
    analysis = analyze_file(str(path))
    fixed, summary = build_fixed_records(analysis)
    assert len(fixed) == 1
    assert summary.dropped_invalid == 1


def test_drops_error_records(tmp_path):
    path = write_input(
        tmp_path / "d.jsonl",
        [chat(("user", ""), ("assistant", "a")), chat(("user", "q"), ("assistant", "a"))],
    )
    analysis = analyze_file(str(path))
    fixed, summary = build_fixed_records(analysis)
    assert len(fixed) == 1
    assert summary.dropped_invalid == 1


def test_drops_exact_duplicates(tmp_path):
    row = chat(("user", "q"), ("assistant", "a"))
    path = write_input(tmp_path / "d.jsonl", [row, row, chat(("user", "x"), ("assistant", "y"))])
    analysis = analyze_file(str(path))
    fixed, summary = build_fixed_records(analysis)
    assert len(fixed) == 2
    assert summary.dropped_duplicates == 1
    assert fixed[1]["messages"][0]["content"] == "x"


def test_drops_leakage_indices(tmp_path):
    rows = [
        chat(("user", "q"), ("assistant", "a")),
        chat(("user", "x"), ("assistant", "y")),
    ]
    path = write_input(tmp_path / "d.jsonl", rows)
    analysis = analyze_file(str(path))
    fixed, summary = build_fixed_records(analysis, drop_indices={1})
    assert len(fixed) == 1
    assert summary.dropped_leakage == 1


def test_keeps_order(tmp_path):
    rows = [chat(("user", f"q{i}"), ("assistant", f"a{i}")) for i in range(3)]
    path = write_input(tmp_path / "d.jsonl", rows)
    analysis = analyze_file(str(path))
    fixed, _ = build_fixed_records(analysis)
    assert [row["messages"][0]["content"] for row in fixed] == ["q0", "q1", "q2"]


def test_merge_roles_rewrites_messages(tmp_path):
    row = {
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    path = write_input(tmp_path / "d.jsonl", [row])
    analysis = analyze_file(str(path))
    fixed, _ = build_fixed_records(analysis, merge_roles=True)
    assert len(fixed[0]["messages"]) == 2
    assert fixed[0]["messages"][0]["content"] == "one\n\ntwo"


def test_no_merge_keeps_original(tmp_path):
    row = {
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    path = write_input(tmp_path / "d.jsonl", [row])
    analysis = analyze_file(str(path))
    fixed, _ = build_fixed_records(analysis)
    assert fixed[0]["messages"][0] == {"role": "user", "content": "one"}


def test_merge_preserves_anthropic_system(tmp_path):
    row = {
        "system": "be brief",
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "answer"},
        ],
    }
    path = write_input(tmp_path / "d.jsonl", [row])
    analysis = analyze_file(str(path))
    fixed, _ = build_fixed_records(analysis, merge_roles=True)
    assert fixed[0]["system"] == "be brief"


def test_merge_does_not_touch_instruction_rows(tmp_path):
    row = {"instruction": "Translate", "input": "cat", "output": "고양이"}
    path = write_input(tmp_path / "d.jsonl", [row])
    analysis = analyze_file(str(path))
    fixed, _ = build_fixed_records(analysis, merge_roles=True)
    assert fixed[0] == row


def test_summary_total(tmp_path):
    rows = [chat(("user", f"q{i}"), ("assistant", f"a{i}")) for i in range(2)]
    path = write_input(tmp_path / "d.jsonl", rows + rows)
    analysis = analyze_file(str(path))
    fixed, summary = build_fixed_records(analysis, drop_indices={0})
    assert summary.written == 1
    assert summary.dropped == 3
    assert summary.as_dict()["dropped_total"] == 3


def test_write_jsonl_plain(tmp_path):
    target = tmp_path / "clean.jsonl"
    write_jsonl([{"a": "고양이"}], str(target))
    lines = target.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"a": "고양이"}


def test_write_jsonl_gz(tmp_path):
    target = tmp_path / "clean.jsonl.gz"
    write_jsonl([{"a": 1}, {"a": 2}], str(target))
    with gzip.open(target, "rt", encoding="utf-8") as fh:
        assert len(fh.read().splitlines()) == 2


def test_write_jsonl_creates_parent(tmp_path):
    target = tmp_path / "nested" / "dir" / "clean.jsonl"
    write_jsonl([{"a": 1}], str(target))
    assert target.exists()


def test_write_empty_list(tmp_path):
    target = tmp_path / "clean.jsonl"
    write_jsonl([], str(target))
    assert target.read_text(encoding="utf-8") == ""


def test_keeps_extra_top_level_keys(tmp_path):
    row = {
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        "meta": {"source": "x"},
    }
    path = write_input(tmp_path / "d.jsonl", [row])
    analysis = analyze_file(str(path))
    fixed, _ = build_fixed_records(analysis, merge_roles=True)
    assert fixed[0]["meta"] == {"source": "x"}
