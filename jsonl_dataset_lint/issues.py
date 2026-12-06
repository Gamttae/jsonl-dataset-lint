"""Issue records shared by the loader, validator, deduplicator and reporters."""

from __future__ import annotations

from dataclasses import dataclass

LEVEL_ORDER = {"error": 0, "warning": 1, "info": 2}


@dataclass(frozen=True)
class Issue:
    code: str
    level: str
    message: str
    dataset: str = ""
    line: int | None = None
    record: int | None = None
    field: str = ""

    def sort_key(self) -> tuple:
        return (
            self.dataset,
            -1 if self.line is None else self.line,
            -1 if self.record is None else self.record,
            LEVEL_ORDER.get(self.level, 9),
            self.code,
            self.message,
        )

    def location(self) -> str:
        parts = []
        if self.dataset:
            parts.append(self.dataset)
        if self.line is not None:
            parts.append(f"line {self.line}")
        if self.record is not None:
            parts.append(f"record {self.record}")
        if self.field:
            parts.append(self.field)
        return ", ".join(parts)

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "level": self.level,
            "message": self.message,
            "dataset": self.dataset,
            "line": self.line,
            "record": self.record,
            "field": self.field,
        }


def count_by_level(issues: list[Issue]) -> dict:
    counts = {"error": 0, "warning": 0, "info": 0}
    for issue in issues:
        counts[issue.level] = counts.get(issue.level, 0) + 1
    return counts
