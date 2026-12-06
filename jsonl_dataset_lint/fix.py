"""Write a cleaned dataset with --fix-out."""

from __future__ import annotations

import gzip
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .analyze import FileAnalysis
from .reader import open_text
from .schemas import ParsedRecord, merge_consecutive_turns, parse_record


@dataclass
class FixSummary:
    written: int = 0
    dropped_invalid: int = 0
    dropped_duplicates: int = 0
    dropped_leakage: int = 0

    @property
    def dropped(self) -> int:
        return self.dropped_invalid + self.dropped_duplicates + self.dropped_leakage

    def as_dict(self) -> dict:
        return {
            "written": self.written,
            "dropped_invalid": self.dropped_invalid,
            "dropped_duplicates": self.dropped_duplicates,
            "dropped_leakage": self.dropped_leakage,
            "dropped_total": self.dropped,
        }


def _rewrite_messages(original: dict, parsed: ParsedRecord) -> dict:
    rewritten = dict(original)
    turns = merge_consecutive_turns(parsed.turns)
    rewritten["messages"] = [{"role": turn.role, "content": turn.text} for turn in turns]
    if parsed.schema == "anthropic-messages" and parsed.system is not None:
        rewritten["system"] = parsed.system
    return rewritten


def _needs_rewrite(merge_roles: bool, parsed: ParsedRecord, record: object) -> bool:
    return (
        merge_roles
        and parsed.schema in ("openai-messages", "anthropic-messages")
        and isinstance(record, dict)
    )


def build_fixed_records(
    analysis: FileAnalysis,
    *,
    merge_roles: bool = False,
    drop_indices: set[int] | None = None,
) -> tuple[list[dict], FixSummary]:
    drop_indices = set(drop_indices or ())
    duplicate_indices = analysis.duplicates.duplicate_indices()
    summary = FixSummary()
    fixed: list[dict] = []

    for raw, parsed in zip(analysis.records, analysis.parsed):
        if raw.error is not None or parsed is None or parsed.has_error:
            summary.dropped_invalid += 1
            continue
        if raw.index in duplicate_indices:
            summary.dropped_duplicates += 1
            continue
        if raw.index in drop_indices:
            summary.dropped_leakage += 1
            continue
        record = raw.data
        if _needs_rewrite(merge_roles, parsed, record):
            record = _rewrite_messages(record, parsed)
        fixed.append(record)

    summary.written = len(fixed)
    return fixed, summary


def _open_output(path: Path, *, gz: bool):
    if gz:
        return gzip.open(path, "wt", encoding="utf-8", newline="\n")
    return path.open("w", encoding="utf-8", newline="\n")


def write_fixed_streaming(
    analysis: FileAnalysis,
    path: str,
    *,
    merge_roles: bool = False,
    drop_indices: set[int] | None = None,
    schema: str = "auto",
) -> FixSummary:
    """Second streaming pass: rewrite the input line by line instead of in memory.

    The analysis pass already decided which record indices to drop (invalid, duplicate,
    leaked); this pass re-reads the source, re-parses each surviving line and writes it
    straight to the output, so a multi-GB file never has to exist as one big string.
    """
    drop_indices = set(drop_indices or ())
    duplicate_indices = analysis.duplicates.duplicate_indices()
    summary = FixSummary()
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    gz_output = target.suffix.lower() == ".gz"

    handle_fd, temp_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent or ".")
    )
    os.close(handle_fd)
    temp_path = Path(temp_name)
    try:
        with open_text(Path(analysis.path)) as source, _open_output(temp_path, gz=gz_output) as out:
            index = 0
            for raw_line in source:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                record_index = index
                index += 1
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    summary.dropped_invalid += 1
                    continue
                parsed = parse_record(data, schema)
                if parsed.has_error:
                    summary.dropped_invalid += 1
                    continue
                if record_index in duplicate_indices:
                    summary.dropped_duplicates += 1
                    continue
                if record_index in drop_indices:
                    summary.dropped_leakage += 1
                    continue
                record = data
                if _needs_rewrite(merge_roles, parsed, record):
                    record = _rewrite_messages(record, parsed)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                summary.written += 1
        os.replace(temp_path, target)
    except BaseException:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise
    return summary


def write_jsonl(records: list[dict], path: str) -> None:
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    if target.suffix.lower() == ".gz":
        with gzip.open(target, "wt", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
    else:
        target.write_text(payload, encoding="utf-8")
