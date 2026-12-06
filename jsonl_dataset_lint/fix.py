"""Write a cleaned dataset with --fix-out."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from .analyze import FileAnalysis
from .schemas import ParsedRecord, merge_consecutive_turns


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
    rewritten["messages"] = [
        {"role": turn.role, "content": turn.text} for turn in turns
    ]
    if parsed.schema == "anthropic-messages" and parsed.system is not None:
        rewritten["system"] = parsed.system
    return rewritten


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
        if (
            merge_roles
            and parsed.schema in ("openai-messages", "anthropic-messages")
            and isinstance(record, dict)
        ):
            record = _rewrite_messages(record, parsed)
        fixed.append(record)

    summary.written = len(fixed)
    return fixed, summary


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
