from __future__ import annotations

import importlib.util
import json
import os
import sys

SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
    "bench_streaming.py",
)


def load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_streaming", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_generate_dataset_is_deterministic(tmp_path):
    bench = load_bench_module()
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    bench.generate_dataset(str(first), 120, seed=7)
    bench.generate_dataset(str(second), 120, seed=7)
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_generate_dataset_writes_messages_and_duplicates(tmp_path):
    bench = load_bench_module()
    path = tmp_path / "data.jsonl"
    bench.generate_dataset(str(path), 120, seed=7)
    rows = read_rows(path)
    assert len(rows) == 120
    assert all(row["messages"][0]["role"] == "system" for row in rows)
    assert all(row["meta"]["id"] is not None for row in rows)
    # Row 41 repeats row 1 verbatim; row 29 is a near duplicate of row 0.
    assert rows[41]["messages"] == rows[1]["messages"]
    assert rows[29]["messages"][:-1] == rows[0]["messages"][:-1]
    assert rows[29]["messages"][-1]["content"].endswith("Additionally, cite the passage.")
    assert len({json.dumps(row, sort_keys=True) for row in rows}) < len(rows)


def test_run_reports_a_streaming_measurement(tmp_path):
    bench = load_bench_module()
    path = tmp_path / "data.jsonl"
    bench.generate_dataset(str(path), 120, seed=7)
    measurements, workdir = bench.run(
        [120], keep_dir=str(tmp_path), configs=["streaming/minhash"], trace_rows=0
    )
    assert workdir == str(tmp_path)
    measurement = measurements[0]
    assert measurement.rows == 120
    assert measurement.seconds > 0
    assert measurement.rows_per_second > 0
    assert measurement.peak_rss_mib > 0
    assert measurement.tracemalloc_peak_mib is None
    assert measurement.streaming is True
    assert measurement.near_dup is True


def test_run_records_tracemalloc_when_requested(tmp_path):
    bench = load_bench_module()
    measurements, _ = bench.run(
        [40], keep_dir=str(tmp_path), configs=["streaming"], trace_rows=40
    )
    assert measurements[0].tracemalloc_peak_mib is not None
    assert measurements[0].tracemalloc_peak_mib >= 0


def test_render_markdown_lists_every_row(tmp_path):
    bench = load_bench_module()
    measurements, _ = bench.run(
        [30], keep_dir=str(tmp_path), configs=["streaming"], trace_rows=0
    )
    table = bench.render_markdown(measurements)
    assert "| rows | mode | near-dup |" in table
    assert "| 30 | streaming | no |" in table


def test_child_mode_round_trip(tmp_path):
    bench = load_bench_module()
    path = tmp_path / "small.jsonl"
    bench.generate_dataset(str(path), 30, seed=3)
    payload = bench._spawn(str(path), streaming=True, near_dup=False, trace=False)
    assert payload["records"] == 30
    assert payload["seconds"] >= 0
    assert payload["peak_rss_mib"] > 0
    assert payload["tracemalloc_peak_mib"] is None
