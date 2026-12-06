"""Command-line interface for jsonl-dataset-lint."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .analyze import AnalysisOptions, analyze
from .fix import build_fixed_records, write_fixed_streaming, write_jsonl
from .reader import DatasetReadError
from .report import render_json, render_markdown, render_table
from .schemas import SCHEMAS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jsonl-dataset-lint",
        description=(
            "Lint LLM fine-tuning and eval .jsonl/.jsonl.gz datasets: schema, empty turns, "
            "role alternation, duplicates, train/val leakage and length percentiles."
        ),
        epilog=(
            "examples:\n"
            "  jsonl-dataset-lint train.jsonl\n"
            "  jsonl-dataset-lint train.jsonl --val val.jsonl --check\n"
            "  jsonl-dataset-lint data.jsonl.gz --format json > report.json\n"
            "  jsonl-dataset-lint data.jsonl --fix-out clean.jsonl --fix-merge-roles\n"
            "  jsonl-dataset-lint huge.jsonl.gz --streaming --check\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("datasets", nargs="+", metavar="DATASET", help=".jsonl or .jsonl.gz file")
    parser.add_argument(
        "--val",
        action="append",
        default=[],
        metavar="PATH",
        help="validation split to check for train leakage (repeatable)",
    )
    parser.add_argument(
        "--schema",
        choices=("auto",) + SCHEMAS,
        default="auto",
        help="force a record schema instead of auto-detecting (default: auto)",
    )
    parser.add_argument(
        "--format",
        choices=("table", "markdown", "json"),
        default="table",
        help="report format (default: table)",
    )
    parser.add_argument("--json", action="store_true", help="shorthand for --format json")
    parser.add_argument("--markdown", action="store_true", help="shorthand for --format markdown")
    parser.add_argument(
        "--no-near-dup",
        action="store_true",
        help="only report exact duplicates (skips MinHash near-duplicate search)",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=0.9,
        metavar="0..1",
        help="Jaccard similarity at or above which records are near-duplicates (default: 0.9)",
    )
    parser.add_argument(
        "--shingle-size",
        type=int,
        default=3,
        metavar="N",
        help=(
            "n-gram size for near-duplicate detection: words, "
            "characters for unspaced text (default: 3)"
        ),
    )
    parser.add_argument(
        "--num-perm",
        type=int,
        default=64,
        metavar="N",
        help="MinHash permutations; more is more accurate and slower (default: 64)",
    )
    parser.add_argument(
        "--max-issues",
        type=int,
        default=50,
        metavar="N",
        help="maximum issues shown in table/markdown output (default: 50)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help=(
            "single-pass mode for multi-GB files: validate and hash one line at a time "
            "without keeping the records in memory"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="CI gate: exit 1 when errors, duplicates or train/val leakage are found",
    )
    parser.add_argument(
        "--fix-out",
        metavar="PATH",
        help="write a cleaned copy (drops invalid, duplicate and leaked rows; .gz supported)",
    )
    parser.add_argument(
        "--fix-merge-roles",
        action="store_true",
        help="with --fix-out: merge consecutive same-role messages instead of keeping them",
    )
    parser.add_argument("--quiet", action="store_true", help="print nothing on success")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _resolve_format(args: argparse.Namespace) -> str:
    if args.json and args.markdown:
        raise SystemExit("error: use only one of --json / --markdown")
    if args.json:
        return "json"
    if args.markdown:
        return "markdown"
    return args.format


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not (0.0 < args.near_dup_threshold <= 1.0):
        parser.error("--near-dup-threshold must be in (0, 1]")
    if args.shingle_size < 1:
        parser.error("--shingle-size must be at least 1")
    if args.num_perm < 4 or args.num_perm % 4 != 0:
        parser.error("--num-perm must be a multiple of 4 and at least 4")
    if args.max_issues < 0:
        parser.error("--max-issues cannot be negative")
    if args.fix_out and len(args.datasets) != 1:
        parser.error("--fix-out works on exactly one dataset at a time")
    if args.fix_merge_roles and not args.fix_out:
        parser.error("--fix-merge-roles requires --fix-out")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    fmt = _resolve_format(args)

    options = AnalysisOptions(
        schema=args.schema,
        near_dup=not args.no_near_dup,
        near_dup_threshold=args.near_dup_threshold,
        shingle_size=args.shingle_size,
        num_perm=args.num_perm,
    )
    try:
        result = analyze(args.datasets, args.val, options, streaming=args.streaming)
    except DatasetReadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.fix_out:
        target = result.files[0]
        drop: set[int] = set()
        for val_label, train_label, leak in result.leakage:
            if target.label == val_label:
                drop.update(pair.val_index for pair in leak.pairs)
            if target.label == train_label:
                drop.update(pair.train_index for pair in leak.pairs)
        try:
            if args.streaming:
                summary = write_fixed_streaming(
                    target,
                    args.fix_out,
                    merge_roles=args.fix_merge_roles,
                    drop_indices=drop,
                    schema=args.schema,
                )
            else:
                fixed, summary = build_fixed_records(
                    target, merge_roles=args.fix_merge_roles, drop_indices=drop
                )
                write_jsonl(fixed, args.fix_out)
        except (OSError, DatasetReadError) as exc:
            print(f"error: cannot write {args.fix_out}: {exc}", file=sys.stderr)
            return 2
        if not args.quiet:
            print(
                f"fixed: wrote {summary.written:,} of {target.total:,} records to {args.fix_out} "
                f"(dropped {summary.dropped}: invalid {summary.dropped_invalid}, "
                f"duplicates {summary.dropped_duplicates}, leaked {summary.dropped_leakage})",
                file=sys.stderr,
            )

    if fmt == "json":
        print(render_json(result, gate_checked=args.check), end="")
    elif fmt == "markdown":
        print(render_markdown(result, gate_checked=args.check, max_issues=args.max_issues), end="")
    elif not args.quiet:
        print(render_table(result, gate_checked=args.check, max_issues=args.max_issues), end="")

    if args.check and result.gate_reasons():
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
