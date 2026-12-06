"""Streaming-friendly readers for .jsonl and .jsonl.gz files."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

from .issues import Issue


class DatasetReadError(Exception):
    """Raised when a dataset file cannot be opened or decoded."""


@dataclass
class RawRecord:
    """A non-blank input line that parsed as JSON (or failed to)."""

    index: int
    line: int
    data: object = None
    error: Issue | None = None


@dataclass
class LoadedFile:
    path: str
    records: list[RawRecord] = field(default_factory=list)
    blank_lines: int = 0
    issues: list[Issue] = field(default_factory=list)


def open_text(path: Path):
    """Open a .jsonl or .jsonl.gz file as UTF-8 text (BOM tolerated)."""
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def label_for(path: Path) -> str:
    return path.name


def check_dataset_path(path: Path) -> None:
    if not path.exists():
        raise DatasetReadError(f"dataset not found: {path}")
    if path.is_dir():
        raise DatasetReadError(f"dataset path is a directory: {path}")


def make_record(line: str, lineno: int, index: int, label: str) -> RawRecord:
    """Turn one stripped input line into a :class:`RawRecord`.

    Shared by the in-memory loader and the streaming pass so both report byte-identical
    issues for the same line.
    """
    record = RawRecord(index=index, line=lineno)
    try:
        record.data = json.loads(line)
    except json.JSONDecodeError as exc:
        record.error = Issue(
            code="invalid-json",
            level="error",
            message=f"line is not valid JSON: {exc.msg} (column {exc.colno})",
            dataset=label,
            line=lineno,
            record=index,
        )
    return record


def read_dataset(path: str | Path) -> LoadedFile:
    """Read a JSONL file, keeping line numbers and per-line JSON errors."""
    p = Path(path)
    check_dataset_path(p)

    loaded = LoadedFile(path=str(p))
    label = label_for(p)
    try:
        with open_text(p) as fh:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.rstrip("\r\n")
                if not line.strip():
                    loaded.blank_lines += 1
                    continue
                index = len(loaded.records)
                loaded.records.append(make_record(line, lineno, index, label))
    except UnicodeDecodeError as exc:
        raise DatasetReadError(f"{p}: not valid UTF-8 ({exc.reason} at byte {exc.start})") from exc
    except OSError as exc:
        raise DatasetReadError(f"{p}: {exc.strerror or exc}") from exc

    if loaded.blank_lines:
        loaded.issues.append(
            Issue(
                code="blank-line",
                level="warning",
                message=(
                    f"{loaded.blank_lines} blank line(s) skipped; "
                    "some loaders count them as bad rows"
                ),
                dataset=label,
            )
        )
    if not loaded.records:
        loaded.issues.append(
            Issue(
                code="empty-file",
                level="error",
                message="dataset contains no records",
                dataset=label,
            )
        )
    return loaded
