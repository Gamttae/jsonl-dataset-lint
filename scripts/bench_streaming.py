#!/usr/bin/env python3
"""Measure how ``--streaming`` scales on synthetic LLM chat datasets.

The script writes a deterministic JSONL corpus and runs the linter four ways:

=================  ========================================================
mode               what it does
=================  ========================================================
in-memory          keeps every record, parsed turn list and issue in memory
in-memory/minhash  same, plus MinHash near-duplicate search (64 permutations)
streaming          one pass, counters + SHA-1 digests only, near-dup disabled
streaming/minhash  one pass, counters + SHA-1 digests + 64-perm MinHash
=================  ========================================================

Every configuration runs in a fresh child process. The child reports wall time
and the process RSS high-water mark (``VmHWM``) after the analysis, so the
number covers the Python interpreter baseline (~30 MiB on CPython 3.12) plus
everything the run allocated and kept. ``--trace-rows`` additionally repeats a
configuration with ``tracemalloc`` on and records the Python allocation peak;
tracemalloc makes MinHash runs roughly ten times slower, which is why it is
limited to the smallest corpus by default.

Usage:
    python scripts/bench_streaming.py                       # 10k/50k/100k
    python scripts/bench_streaming.py --rows 10000 50000
    python scripts/bench_streaming.py --rows 100000 --configs streaming,streaming/minhash
    python scripts/bench_streaming.py --rows 10000 --trace-rows 10000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

try:
    from jsonl_dataset_lint.analyze import AnalysisOptions, analyze
except ImportError:  # running from the repository root without installing
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from jsonl_dataset_lint.analyze import AnalysisOptions, analyze

WORDS = (
    "retrieval chunk embedding corpus token budget overlap heading table fence "
    "document question answer index vector cosine recall precision passage model "
    "training evaluation dataset schema validation duplicate leakage sample prompt "
    "completion assistant user system context window attention layer weight quant "
    "server latency throughput cache pipeline storage query result ranking score"
).split()

CONFIGURATIONS = (
    ("in-memory", False, False),
    ("in-memory/minhash", False, True),
    ("streaming", True, False),
    ("streaming/minhash", True, True),
)
CONFIG_BY_NAME = {name: (streaming, near_dup) for name, streaming, near_dup in CONFIGURATIONS}


@dataclass
class Measurement:
    rows: int
    mode: str
    streaming: bool
    near_dup: bool
    seconds: float
    rows_per_second: float
    peak_rss_mib: float
    tracemalloc_peak_mib: Optional[float] = None


def _sentence(rnd: random.Random, words: int) -> str:
    return " ".join(rnd.choice(WORDS) for _ in range(words)) + "."


def generate_dataset(path: str, rows: int, seed: int = 7) -> None:
    """Write a deterministic OpenAI-messages JSONL file with some duplicates.

    Every 41st row repeats an earlier row verbatim (exact duplicate); every 29th
    row reuses an earlier answer with a small insert (near duplicate).
    """

    rnd = random.Random(seed)
    seen: List[Dict[str, object]] = []
    with open(path, "w", encoding="utf-8") as handle:
        for index in range(rows):
            messages = [{"role": "system", "content": "You answer retrieval questions."}]
            for _ in range(1 + (index % 3)):
                messages.append({"role": "user", "content": _sentence(rnd, 12 + rnd.randrange(10))})
                messages.append(
                    {"role": "assistant", "content": _sentence(rnd, 14 + rnd.randrange(12))}
                )
            record: Dict[str, object] = {"messages": messages, "meta": {"id": index}}
            if seen and index % 41 == 0:
                record = json.loads(json.dumps(seen[index % len(seen)]))
            elif seen and index % 29 == 0:
                record = json.loads(json.dumps(seen[index % len(seen)]))
                record["messages"][-1]["content"] += " Additionally, cite the passage."
            else:
                seen.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _options(near_dup: bool) -> AnalysisOptions:
    return AnalysisOptions(
        schema="auto",
        near_dup=near_dup,
        near_dup_threshold=0.9,
        shingle_size=3,
        num_perm=64,
    )


def peak_rss_mib() -> float:
    """Process RSS high-water mark in MiB (Linux VmHWM, macOS/BSD ru_maxrss)."""

    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def run_child(args: argparse.Namespace) -> int:
    near_dup = args.near_dup
    options = _options(near_dup)
    if args.trace:
        tracemalloc.start()
    started = time.perf_counter()
    result = analyze([args.child], None, options, streaming=args.streaming)
    seconds = time.perf_counter() - started
    traced = tracemalloc.get_traced_memory()[1] / (1024 * 1024) if args.trace else None
    if args.trace:
        tracemalloc.stop()
    file_result = result.files[0]
    payload = {
        "rows": file_result.total,
        "seconds": seconds,
        "peak_rss_mib": peak_rss_mib(),
        "tracemalloc_peak_mib": traced,
        "exact_groups": len(file_result.duplicates.exact_groups),
        "near_groups": len(file_result.duplicates.near_groups),
        "records": file_result.total,
    }
    print(json.dumps(payload))
    return 0


def _spawn(path: str, streaming: bool, near_dup: bool, trace: bool) -> Dict[str, float]:
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "--child",
        path,
        "--streaming" if streaming else "--no-streaming",
        "--near-dup" if near_dup else "--no-near-dup",
    ]
    if trace:
        command.append("--trace")
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def render_markdown(measurements: List[Measurement]) -> str:
    lines = [
        "| rows | mode | near-dup | seconds | rows/s | peak RSS MiB |",
        "| ---: | --- | :---: | ---: | ---: | ---: |",
    ]
    for item in measurements:
        lines.append(
            f"| {item.rows:,} | {item.mode} | {'yes' if item.near_dup else 'no'} | "
            f"{item.seconds:.2f} | {item.rows_per_second:,.0f} | {item.peak_rss_mib:.1f} |"
        )
    traced = [item for item in measurements if item.tracemalloc_peak_mib is not None]
    if traced:
        lines.append("")
        lines.append("tracemalloc peak (Python heap, same run):")
        lines.append("")
        lines.append("| rows | mode | tracemalloc peak MiB |")
        lines.append("| ---: | --- | ---: |")
        for item in traced:
            lines.append(
                f"| {item.rows:,} | {item.mode} | {item.tracemalloc_peak_mib:.1f} |"
            )
    return "\n".join(lines)


def run(
    rows_list: List[int],
    seed: int = 7,
    keep_dir: Optional[str] = None,
    configs: Optional[List[str]] = None,
    trace_rows: int = 10_000,
):
    workdir = keep_dir or tempfile.mkdtemp(prefix="jsonl-bench-")
    os.makedirs(workdir, exist_ok=True)
    selected = [
        (name, streaming, near_dup)
        for name, streaming, near_dup in CONFIGURATIONS
        if configs is None or name in configs
    ]
    measurements: List[Measurement] = []
    for rows in rows_list:
        path = os.path.join(workdir, f"synthetic-{rows}.jsonl")
        if not os.path.exists(path):
            generate_dataset(path, rows, seed=seed)
        size_mib = os.path.getsize(path) / (1024 * 1024)
        print(f"# {rows:,} rows ({size_mib:.1f} MiB): {path}", file=sys.stderr)
        for label, streaming, near_dup in selected:
            data = _spawn(path, streaming, near_dup, trace=False)
            seconds = data["seconds"]
            measurement = Measurement(
                rows=rows,
                mode=label,
                streaming=streaming,
                near_dup=near_dup,
                seconds=round(seconds, 3),
                rows_per_second=round(rows / seconds, 1) if seconds else 0.0,
                peak_rss_mib=round(data["peak_rss_mib"], 1),
            )
            if rows == trace_rows:
                traced = _spawn(path, streaming, near_dup, trace=True)
                measurement.tracemalloc_peak_mib = round(traced["tracemalloc_peak_mib"], 1)
            measurements.append(measurement)
            suffix = (
                f" trace {measurement.tracemalloc_peak_mib:.1f} MiB"
                if measurement.tracemalloc_peak_mib is not None
                else ""
            )
            print(
                f"  {label:<18} {measurement.seconds:8.2f}s "
                f"{measurement.rows_per_second:10,.0f} rows/s "
                f"{measurement.peak_rss_mib:7.1f} MiB RSS{suffix}",
                file=sys.stderr,
            )
    return measurements, workdir


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rows", type=int, nargs="+", default=[10_000, 50_000, 100_000])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep-dir", help="write the synthetic corpora here instead of a temp dir")
    parser.add_argument("--out", help="also write the raw measurements as JSON")
    parser.add_argument(
        "--configs",
        help="comma-separated subset of: " + ", ".join(CONFIG_BY_NAME),
    )
    parser.add_argument(
        "--trace-rows",
        type=int,
        default=10_000,
        help="also record a tracemalloc peak at this row count (0 disables)",
    )
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument(
        "--streaming", action=argparse.BooleanOptionalAction, default=False, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--near-dup", action=argparse.BooleanOptionalAction, default=False, help=argparse.SUPPRESS
    )
    parser.add_argument("--trace", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child:
        return run_child(args)

    configs = None
    if args.configs:
        configs = [part.strip() for part in args.configs.split(",") if part.strip()]
        unknown = [name for name in configs if name not in CONFIG_BY_NAME]
        if unknown:
            parser.error(f"unknown --configs value(s): {', '.join(unknown)}")

    measurements, workdir = run(
        args.rows,
        seed=args.seed,
        keep_dir=args.keep_dir,
        configs=configs,
        trace_rows=args.trace_rows,
    )
    print(render_markdown(measurements))
    print(f"\ncorpora: {workdir}", file=sys.stderr)

    if args.out:
        payload = {
            "environment": {
                "python": sys.version.split()[0],
                "platform": sys.platform,
                "rows": args.rows,
                "seed": args.seed,
            },
            "measurements": [asdict(item) for item in measurements],
        }
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
