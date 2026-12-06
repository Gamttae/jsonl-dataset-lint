from __future__ import annotations

import gc
import gzip
import json
import tracemalloc

from jsonl_dataset_lint.analyze import (
    AnalysisOptions,
    analyze,
    analyze_file,
    analyze_file_streaming,
)
from jsonl_dataset_lint.cli import main
from jsonl_dataset_lint.dedup import (
    SignatureIndex,
    jaccard_estimate,
    minhash_signature,
    pack_signature,
    packed_similarity,
    unpack_signature,
)
from jsonl_dataset_lint.stats import LengthHistogram, percentile, summarize_lengths
from jsonl_dataset_lint.textutil import text_shingles

from .conftest import chat, write_jsonl, write_lines


def mixed_rows() -> list:
    base = "The quick brown fox jumps over the lazy dog near the river bank at noon today."
    edited = "The quick brown fox jumps over the lazy dog near the river bank at noon tomorow."
    return [
        chat(("user", "hello there"), ("assistant", "hi, how can I help?")),
        chat(("user", "hello there"), ("assistant", "hi, how can I help?")),
        {"prompt": "summarise this", "completion": "a short summary"},
        {"instruction": "translate", "input": "cat", "output": "고양이"},
        {"conversations": [{"from": "human", "value": base}, {"from": "gpt", "value": "ok"}]},
        {"conversations": [{"from": "human", "value": edited}, {"from": "gpt", "value": "ok"}]},
        chat(("user", ""), ("assistant", "answer to nothing")),
        {"messages": [{"role": "user", "content": "one"}]},
    ]


def build_dataset(tmp_path):
    rows = mixed_rows()
    train = write_lines(
        tmp_path / "train.jsonl",
        [json.dumps(row, ensure_ascii=False) for row in rows]
        + ["", "not json at all", json.dumps(rows[1], ensure_ascii=False)],
    )
    val_rows = [rows[0], {"prompt": "unseen", "completion": "record"}]
    val = write_jsonl(tmp_path / "val.jsonl", val_rows)
    return train, val


def run_json(capsys, argv):
    assert main(argv) in (0, 1)
    return json.loads(capsys.readouterr().out)


def test_streaming_json_report_matches_in_memory(tmp_path, capsys):
    train, val = build_dataset(tmp_path)
    argv = [str(train), "--val", str(val), "--json"]
    in_memory = run_json(capsys, argv)
    streamed = run_json(capsys, argv + ["--streaming"])
    assert in_memory == streamed
    assert streamed["files"][0]["records"] == 10
    assert streamed["files"][0]["valid"] == 8
    assert streamed["files"][0]["blank_lines"] == 1
    assert streamed["totals"]["exact_duplicate_groups"] >= 1
    assert streamed["leakage"]


def test_streaming_table_matches_in_memory(tmp_path, capsys):
    train, val = build_dataset(tmp_path)
    main([str(train), "--val", str(val), "--max-issues", "3"])
    table = capsys.readouterr().out
    main([str(train), "--val", str(val), "--max-issues", "3", "--streaming"])
    streamed_table = capsys.readouterr().out
    assert table == streamed_table


def test_streaming_check_gate_matches(tmp_path, capsys):
    train, val = build_dataset(tmp_path)
    assert main([str(train), "--val", str(val), "--check", "--quiet"]) == 1
    capsys.readouterr()
    assert main([str(train), "--val", str(val), "--check", "--quiet", "--streaming"]) == 1


def test_streaming_clean_file_passes(tmp_path):
    path = write_jsonl(
        tmp_path / "train.jsonl",
        [chat(("user", f"question {i}"), ("assistant", f"answer {i}")) for i in range(4)],
    )
    assert main([str(path), "--streaming", "--check", "--quiet"]) == 0


def test_streaming_no_near_dup_skips_signatures(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", mixed_rows())
    analysis = analyze_file_streaming(str(path), AnalysisOptions(near_dup=False))
    assert analysis.duplicates.near_groups == []
    assert analysis.signature_index is not None
    assert analysis.signature_index.signatures == {}


def test_streaming_counts_schema_and_turns(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", mixed_rows())
    analysis = analyze_file_streaming(str(path))
    in_memory = analyze_file(str(path))
    assert analysis.total == in_memory.total == 8
    assert analysis.valid == in_memory.valid == 7
    assert analysis.turns == in_memory.turns
    assert analysis.schema_counts == in_memory.schema_counts
    assert analysis.lengths.as_dict() == in_memory.lengths.as_dict()


def test_streaming_lengths_match_for_many_lengths(tmp_path):
    rows = [
        {"prompt": "p" * (index * 7 + 1), "completion": "c" * (index % 13)} for index in range(50)
    ]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    streamed = analyze_file_streaming(str(path))
    in_memory = analyze_file(str(path))
    assert streamed.lengths.as_dict() == in_memory.lengths.as_dict()


def test_streaming_invalid_json_keeps_line_numbers(tmp_path):
    path = write_lines(
        tmp_path / "train.jsonl",
        [
            json.dumps({"prompt": "a", "completion": "b"}),
            "{oops",
            json.dumps({"prompt": "c", "completion": "d"}),
        ],
    )
    analysis = analyze_file_streaming(str(path))
    issue = next(issue for issue in analysis.issues if issue.code == "invalid-json")
    assert (issue.line, issue.record) == (2, 1)
    assert analysis.invalid == 1


def test_streaming_blank_only_file_fails_gate(tmp_path):
    path = write_lines(tmp_path / "train.jsonl", [""])
    analysis = analyze_file_streaming(str(path))
    assert analysis.total == 0
    assert any(issue.code == "empty-file" for issue in analysis.issues)
    assert main([str(path), "--streaming", "--check", "--quiet"]) == 1


def test_streaming_missing_file_exits_two(tmp_path, capsys):
    assert main([str(tmp_path / "missing.jsonl"), "--streaming"]) == 2
    assert "not found" in capsys.readouterr().err


def test_streaming_gz_input(tmp_path, capsys):
    rows = mixed_rows()
    path = write_jsonl(tmp_path / "train.jsonl.gz", rows, gz=True)
    assert main([str(path), "--streaming", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"][0]["records"] == 8


def test_streaming_fix_out_matches_in_memory(tmp_path, capsys):
    train, _ = build_dataset(tmp_path)
    plain = tmp_path / "plain.jsonl"
    streamed = tmp_path / "streamed.jsonl"
    assert main([str(train), "--fix-out", str(plain)]) == 0
    assert "fixed: wrote" in capsys.readouterr().err
    assert main([str(train), "--fix-out", str(streamed), "--streaming"]) == 0
    assert "fixed: wrote" in capsys.readouterr().err
    assert plain.read_bytes() == streamed.read_bytes()


def test_streaming_fix_out_merge_roles_matches(tmp_path):
    rows = [
        chat(("user", "first"), ("user", "second"), ("assistant", "answer")),
        chat(("user", "other"), ("assistant", "reply")),
    ]
    path = write_jsonl(tmp_path / "train.jsonl", rows)
    plain = tmp_path / "plain.jsonl"
    streamed = tmp_path / "streamed.jsonl"
    main([str(path), "--fix-out", str(plain), "--fix-merge-roles", "--quiet"])
    main(
        [
            str(path),
            "--fix-out",
            str(streamed),
            "--fix-merge-roles",
            "--streaming",
            "--quiet",
        ]
    )
    assert plain.read_bytes() == streamed.read_bytes()
    merged = json.loads(streamed.read_text(encoding="utf-8").splitlines()[0])
    assert merged["messages"][0]["content"] == "first\n\nsecond"


def test_streaming_fix_out_gz_writes_gzip(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", mixed_rows())
    target = tmp_path / "clean.jsonl.gz"
    main([str(path), "--fix-out", str(target), "--streaming", "--quiet"])
    with gzip.open(target, "rt", encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    assert len(lines) == 6
    assert not list(tmp_path.glob("*.tmp"))


def test_streaming_fix_out_drops_leaked_rows(tmp_path):
    row = chat(("user", "leak me"), ("assistant", "answer"))
    train = write_jsonl(tmp_path / "train.jsonl", [row])
    val = write_jsonl(tmp_path / "val.jsonl", [row])
    target = tmp_path / "clean.jsonl"
    main([str(train), "--val", str(val), "--fix-out", str(target), "--streaming", "--quiet"])
    assert target.read_text(encoding="utf-8") == ""


def test_streaming_leakage_near_pair(tmp_path):
    words = " ".join("word%d" % index for index in range(30))
    train = write_jsonl(
        tmp_path / "train.jsonl",
        [{"prompt": words + " ending", "completion": "a"}],
    )
    val = write_jsonl(
        tmp_path / "val.jsonl",
        [{"prompt": words + " finish", "completion": "a"}],
    )
    streamed = analyze(
        [str(train)], [str(val)], AnalysisOptions(near_dup_threshold=0.6), streaming=True
    )
    in_memory = analyze([str(train)], [str(val)], AnalysisOptions(near_dup_threshold=0.6))
    assert in_memory.leakage_near == 1
    assert streamed.leakage_near == in_memory.leakage_near
    assert streamed.leakage[0][2].as_dict() == in_memory.leakage[0][2].as_dict()


def test_streaming_peak_memory_is_much_lower(tmp_path):
    rows = [
        chat(("user", "prompt " * 400), ("assistant", ("answer " * 400) + str(index)))
        for index in range(150)
    ]
    path = write_jsonl(tmp_path / "large.jsonl", rows)
    options = AnalysisOptions(near_dup=False)

    gc.collect()
    tracemalloc.start()
    analyze_file(str(path), options)
    _, in_memory_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gc.collect()
    tracemalloc.start()
    analysis = analyze_file_streaming(str(path), options)
    _, streaming_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert analysis.valid == 150
    assert streaming_peak < in_memory_peak / 2
    assert streaming_peak < 4 * 1024 * 1024
    assert analysis.signature_index is not None
    assert analysis.signature_index.signature_bytes == 0


def test_streaming_peak_memory_with_near_dup_is_bounded(tmp_path):
    rows = [
        chat(("user", "prompt " * 300 + str(index)), ("assistant", "answer " * 300))
        for index in range(80)
    ]
    path = write_jsonl(tmp_path / "large.jsonl", rows)
    gc.collect()
    tracemalloc.start()
    analysis = analyze_file_streaming(str(path))
    _, streaming_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert analysis.valid == 80
    assert analysis.signature_index is not None
    # 80 records x 64 permutations x 8 bytes is ~40 KB of signatures.
    expected_signatures = 80 * 64 * 8
    assert abs(analysis.signature_index.signature_bytes - expected_signatures) < 1024
    assert streaming_peak < 4 * 1024 * 1024


def test_length_histogram_matches_sorted_percentiles():
    lengths = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
    histogram = LengthHistogram()
    for length in lengths:
        histogram.add(length)
    summary = histogram.summary()
    assert summary.as_dict() == summarize_lengths(["x" * length for length in lengths]).as_dict()
    for pct in (0, 1, 25, 50, 90, 95, 99, 100):
        assert histogram._percentile(pct) == percentile(sorted(lengths), pct)


def test_length_histogram_empty():
    summary = LengthHistogram().summary()
    assert summary.count == 0
    assert summary.p50_chars == 0


def test_packed_signature_roundtrip_and_similarity():
    sig_a = minhash_signature(text_shingles("the quick brown fox jumps"), num_perm=32)
    sig_b = minhash_signature(text_shingles("the quick brown fox jumps!"), num_perm=32)
    packed_a = pack_signature(sig_a)
    assert len(packed_a) == 32 * 8
    assert unpack_signature(packed_a) == sig_a
    assert packed_similarity(packed_a, pack_signature(sig_b)) == jaccard_estimate(sig_a, sig_b)


def test_signature_index_keeps_no_text():
    index = SignatureIndex()
    index.add(0, "a long record body that should not be retained " * 20)
    index.add(1, "  ")
    assert index.count == 2
    assert 1 not in index.signatures
    assert all(isinstance(value, bytes) for value in index.signatures.values())
    for value in index.__dict__.values():
        if isinstance(value, dict):
            assert not any(isinstance(item, str) for item in value.values())


def test_signature_index_exact_groups_keep_first():
    index = SignatureIndex()
    for position, text in enumerate(["dup line", "unique", "dup   LINE"]):
        index.add(position, text)
    report = index.duplicate_report()
    assert report.exact_groups[0].indices == [0, 2]
    assert report.duplicate_indices() == {2}
