from __future__ import annotations

import json

import pytest

from jsonl_dataset_lint.cli import main

from .conftest import chat, write_jsonl, write_lines


def good_rows(n: int = 2) -> list:
    return [chat(("user", f"question {i}"), ("assistant", f"answer {i}")) for i in range(n)]


def test_default_run_exits_zero(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "jsonl-dataset-lint 0.1.0" in out


def test_check_fails_on_errors(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", ""), ("assistant", "a"))])
    assert main([str(path), "--check"]) == 1
    assert "Result: FAIL" in capsys.readouterr().out


def test_check_passes_clean(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    assert main([str(path), "--check"]) == 0


def test_check_fails_on_duplicates(tmp_path):
    row = good_rows(1)[0]
    path = write_jsonl(tmp_path / "train.jsonl", [row, row])
    assert main([str(path), "--check"]) == 1


def test_check_fails_on_leakage(tmp_path):
    row = good_rows(1)[0]
    train = write_jsonl(tmp_path / "train.jsonl", [row])
    val = write_jsonl(tmp_path / "val.jsonl", [row])
    assert main([str(train), "--val", str(val), "--check"]) == 1


def test_json_flag_outputs_json(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    main([str(path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"][0]["records"] == 2


def test_markdown_flag_outputs_markdown(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    main([str(path), "--markdown"])
    assert capsys.readouterr().out.startswith("# jsonl-dataset-lint")


def test_json_and_markdown_conflict(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    with pytest.raises(SystemExit):
        main([str(path), "--json", "--markdown"])


def test_missing_file_exits_two(tmp_path, capsys):
    assert main([str(tmp_path / "missing.jsonl")]) == 2
    assert "not found" in capsys.readouterr().err


def test_bad_threshold_exits_two(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--near-dup-threshold", "2"])
    assert exc.value.code == 2


def test_bad_shingle_size_exits_two(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--shingle-size", "0"])
    assert exc.value.code == 2


def test_bad_num_perm_exits_two(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--num-perm", "6"])
    assert exc.value.code == 2


def test_fix_out_writes_file(tmp_path, capsys):
    rows = [chat(("user", "q"), ("assistant", "a"))] * 2
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    target = tmp_path / "clean.jsonl"
    assert main([str(path), "--fix-out", str(target), "--json"]) == 0
    assert len(target.read_text(encoding="utf-8").splitlines()) == 1
    assert "fixed: wrote 1 of 2" in capsys.readouterr().err


def test_fix_out_gz(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    target = tmp_path / "clean.jsonl.gz"
    main([str(path), "--fix-out", str(target), "--quiet"])
    assert target.exists()


def test_fix_merge_requires_fix_out(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--fix-merge-roles"])
    assert exc.value.code == 2


def test_fix_out_single_dataset_only(tmp_path):
    a = write_jsonl(tmp_path / "a.jsonl", good_rows())
    b = write_jsonl(tmp_path / "b.jsonl", good_rows())
    with pytest.raises(SystemExit) as exc:
        main([str(a), str(b), "--fix-out", str(tmp_path / "c.jsonl")])
    assert exc.value.code == 2


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


def test_quiet_suppresses_table(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    assert main([str(path), "--quiet"]) == 0
    assert capsys.readouterr().out == ""


def test_no_near_dup_flag(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    assert main([str(path), "--no-near-dup", "--quiet"]) == 0


def test_forced_schema_flag(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    main([str(path), "--schema", "prompt-completion", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"][0]["valid"] == 0


def test_max_issues_zero(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", [chat(("user", ""), ("assistant", "a"))])
    main([str(path), "--max-issues", "0"])
    assert "more issue(s)" in capsys.readouterr().out


def test_blank_only_file_gate_fails(tmp_path):
    path = write_lines(tmp_path / "train.jsonl", [""])
    assert main([str(path), "--check"]) == 1


def test_gz_input(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl.gz", good_rows(), gz=True)
    assert main([str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["files"][0]["records"] == 2


def test_json_output_with_quiet_still_prints(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    main([str(path), "--json", "--quiet"])
    assert capsys.readouterr().out.startswith("{")


def test_format_flag(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", good_rows())
    main([str(path), "--format", "json"])
    json.loads(capsys.readouterr().out)
