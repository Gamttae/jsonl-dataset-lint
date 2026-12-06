from __future__ import annotations

from jsonl_dataset_lint.analyze import AnalysisOptions, analyze, analyze_file

from .conftest import chat, write_jsonl, write_lines


def clean_rows(n: int = 2) -> list:
    return [chat(("user", f"question {i}"), ("assistant", f"answer {i}")) for i in range(n)]


def test_analyze_counts(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", clean_rows(3))
    result = analyze_file(str(path))
    assert result.total == 3
    assert result.valid == 3
    assert result.invalid == 0


def test_analyze_invalid_json_counts(tmp_path):
    path = write_lines(tmp_path / "train.jsonl", ['{"prompt":"a","completion":"b"}', "not json"])
    result = analyze_file(str(path))
    assert result.total == 2
    assert result.invalid == 1
    assert any(issue.code == "invalid-json" for issue in result.issues)


def test_analyze_schema_counts(tmp_path):
    rows = clean_rows(2) + [{"prompt": "p", "completion": "c"}]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    result = analyze_file(str(path))
    assert result.schema_counts["openai-messages"] == 2
    assert result.schema_counts["prompt-completion"] == 1


def test_issues_carry_dataset_and_line(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", "a"), ("user", "b"))])
    result = analyze_file(str(path))
    issue = next(i for i in result.issues if i.code == "role-alternation")
    assert issue.dataset == "train.jsonl"
    assert issue.line == 1
    assert issue.record == 0


def test_lengths_use_valid_records_only(tmp_path):
    rows = clean_rows(1) + [chat(("user", ""), ("assistant", "x"))]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    result = analyze_file(str(path))
    assert result.lengths.count == 1


def test_duplicates_found_within_file(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [clean_rows(1)[0], clean_rows(1)[0]])
    result = analyze_file(str(path))
    assert len(result.duplicates.exact_groups) == 1


def test_no_near_dup_keeps_exact_only(tmp_path):
    rows = [
        chat(("user", "same"), ("assistant", "same answer")),
        chat(("user", "same"), ("assistant", "same answer ")),
    ]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    result = analyze_file(str(path), AnalysisOptions(near_dup=False))
    assert len(result.duplicates.exact_groups) == 1
    assert result.duplicates.near_groups == []


def test_blank_lines_counted(tmp_path):
    path = write_lines(tmp_path / "train.jsonl", ['{"prompt":"a","completion":"b"}', ""])
    result = analyze_file(str(path))
    assert result.blank_lines == 1
    assert result.total == 1


def test_forced_schema_produces_errors(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", clean_rows(1))
    result = analyze_file(str(path), AnalysisOptions(schema="instruction-output"))
    assert result.valid == 0


def test_forced_anthropic_system_role_error(tmp_path):
    row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]}
    path = write_jsonl(tmp_path / "train.jsonl", [row])
    result = analyze_file(str(path), AnalysisOptions(schema="anthropic-messages"))
    assert result.valid == 0
    assert any(i.code == "system-in-messages" for i in result.issues)


def test_val_flag(tmp_path):
    path = write_jsonl(tmp_path / "val.jsonl", clean_rows(1))
    result = analyze_file(str(path), AnalysisOptions(val=True))
    assert result.is_val is True


def test_analyze_multiple_files(tmp_path):
    a = write_jsonl(tmp_path / "a.jsonl", clean_rows(1))
    b = write_jsonl(tmp_path / "b.jsonl", clean_rows(2))
    result = analyze([str(a), str(b)])
    assert len(result.files) == 2
    assert sum(f.total for f in result.files) == 3


def test_leakage_between_files(tmp_path):
    shared = chat(("user", "shared q"), ("assistant", "shared a"))
    train = write_jsonl(tmp_path / "train.jsonl", [shared, chat(("user", "x"), ("assistant", "y"))])
    val = write_jsonl(tmp_path / "val.jsonl", [shared])
    result = analyze([str(train)], [str(val)])
    assert result.leakage_exact == 1
    assert result.leakage[0][0] == "val.jsonl"
    assert result.leakage[0][1] == "train.jsonl"


def test_leakage_near(tmp_path):
    train = write_jsonl(
        tmp_path / "train.jsonl",
        [chat(("user", "the quick brown fox jumps over the lazy dog"), ("assistant", "yes"))],
    )
    val = write_jsonl(
        tmp_path / "val.jsonl",
        [chat(("user", "the quick brown fox jumps over the lazy cat"), ("assistant", "yes"))],
    )
    result = analyze([str(train)], [str(val)], AnalysisOptions(near_dup_threshold=0.5))
    assert result.leakage_near >= 1


def test_gate_clean(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", clean_rows(2))
    result = analyze([str(path)])
    assert result.gate_reasons() == []


def test_gate_errors(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", ""), ("assistant", "a"))])
    result = analyze([str(path)])
    assert any("error" in reason for reason in result.gate_reasons())


def test_gate_duplicates(tmp_path):
    row = clean_rows(1)[0]
    path = write_jsonl(tmp_path / "train.jsonl", [row, row])
    result = analyze([str(path)])
    assert any("duplicate group" in reason for reason in result.gate_reasons())


def test_gate_leakage(tmp_path):
    row = clean_rows(1)[0]
    train = write_jsonl(tmp_path / "train.jsonl", [row])
    val = write_jsonl(tmp_path / "val.jsonl", [row])
    result = analyze([str(train)], [str(val)])
    assert any("leaked" in reason for reason in result.gate_reasons())


def test_result_as_dict_shape(tmp_path):
    row = clean_rows(1)[0]
    train = write_jsonl(tmp_path / "train.jsonl", [row, row])
    val = write_jsonl(tmp_path / "val.jsonl", [row])
    result = analyze([str(train)], [str(val)])
    payload = result.as_dict(gate_checked=True)
    assert payload["totals"]["records"] == 3
    assert payload["gate"]["checked"] is True
    assert payload["gate"]["failed"] is True
    assert payload["leakage"][0]["val"] == "val.jsonl"
    assert payload["files"][0]["records"] == 2


def test_issue_order_is_stable(tmp_path):
    path = write_jsonl(
        tmp_path / "train.jsonl",
        [chat(("user", ""), ("assistant", "a")), chat(("user", "b"), ("assistant", ""))],
    )
    result = analyze_file(str(path))
    lines = [issue.line for issue in result.issues]
    assert lines == sorted(lines)


def test_invalid_records_not_used_for_duplicates(tmp_path):
    path = write_lines(tmp_path / "train.jsonl", ['{"a":1}', '{"a":1}'])
    result = analyze_file(str(path))
    assert result.total == 2
    assert result.duplicates.exact_groups == []


def test_text_items_skip_empty_text(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", "   "), ("assistant", "  "))])
    result = analyze_file(str(path))
    assert result.text_items() == []
