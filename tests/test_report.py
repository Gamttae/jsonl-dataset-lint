from __future__ import annotations

import json

from jsonl_dataset_lint.analyze import analyze
from jsonl_dataset_lint.report import render_json, render_markdown, render_table

from .conftest import chat, write_jsonl


def setup_result(tmp_path):
    row = chat(("user", "shared question"), ("assistant", "shared answer"))
    train = write_jsonl(
        tmp_path / "train.jsonl", [row, row, chat(("user", "unique"), ("assistant", "answer"))]
    )
    val = write_jsonl(tmp_path / "val.jsonl", [row])
    return analyze([str(train)], [str(val)])


def test_table_has_sections(tmp_path):
    result = setup_result(tmp_path)
    text = render_table(result, gate_checked=True)
    for heading in ["Datasets", "Length", "Issues", "Duplicates", "Leakage", "Result: FAIL"]:
        assert heading in text


def test_table_mentions_dataset_names(tmp_path):
    text = render_table(setup_result(tmp_path))
    assert "train.jsonl" in text
    assert "val.jsonl" in text


def test_table_issue_cap(tmp_path):
    rows = [chat(("user", ""), ("assistant", "a")) for _ in range(3)]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    result = analyze([str(path)])
    text = render_table(result, max_issues=1)
    assert "more issue(s)" in text


def test_table_no_duplicates_message(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", "a"), ("assistant", "b"))])
    text = render_table(analyze([str(path)]))
    assert "Duplicates\n  none" in text


def test_table_without_val_notes_leakage_not_checked(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", "a"), ("assistant", "b"))])
    text = render_table(analyze([str(path)]))
    assert "no --val file given" in text


def test_table_pass(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", "a"), ("assistant", "b"))])
    text = render_table(analyze([str(path)]), gate_checked=True)
    assert "Result: PASS" in text


def test_markdown_headings(tmp_path):
    text = render_markdown(setup_result(tmp_path), gate_checked=True)
    assert text.startswith("# jsonl-dataset-lint")
    assert "## Datasets" in text
    assert "## Issues" in text
    assert "**FAIL**" in text


def test_markdown_escapes_pipes(tmp_path):
    row = {"messages": [{"role": "a|b", "content": "c"}]}
    path = write_jsonl(tmp_path / "train.jsonl", [row])
    text = render_markdown(analyze([str(path)]))
    assert "a\\|b" in text


def test_json_is_valid_json(tmp_path):
    payload = json.loads(render_json(setup_result(tmp_path), gate_checked=True))
    assert payload["tool"] == "jsonl-dataset-lint"
    assert payload["version"] == "0.1.2"
    assert payload["gate"]["failed"] is True


def test_json_includes_issues(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", ""), ("assistant", "a"))])
    payload = json.loads(render_json(analyze([str(path)])))
    assert payload["totals"]["errors"] >= 1
    assert any(issue["code"] == "empty-turn" for issue in payload["issues"])


def test_json_no_gate_by_default(tmp_path):
    payload = json.loads(render_json(setup_result(tmp_path)))
    assert payload["gate"]["checked"] is False
    assert payload["gate"]["reasons"] == []


def test_json_length_block(tmp_path):
    payload = json.loads(render_json(setup_result(tmp_path)))
    length = payload["files"][0]["length_chars"]
    assert length["p50_chars"] > 0
    assert "est_tokens" in length


def test_markdown_no_issues(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", "a"), ("assistant", "b"))])
    text = render_markdown(analyze([str(path)]))
    assert "No issues." in text


def test_markdown_leakage_pairs_listed(tmp_path):
    text = render_markdown(setup_result(tmp_path))
    assert "vs **train.jsonl**" in text
