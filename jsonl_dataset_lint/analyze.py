"""Orchestration: read, validate, deduplicate and summarise dataset files."""

from __future__ import annotations

from dataclasses import dataclass, field

from .dedup import (
    DupReport,
    LeakageReport,
    find_duplicates,
    find_exact_duplicates,
    find_leakage,
)
from .issues import Issue
from .reader import RawRecord, read_dataset
from .schemas import ParsedRecord, parse_record
from .stats import LengthSummary, summarize_lengths


@dataclass
class AnalysisOptions:
    schema: str = "auto"
    near_dup: bool = True
    near_dup_threshold: float = 0.9
    shingle_size: int = 3
    num_perm: int = 64
    val: bool = False


@dataclass
class FileAnalysis:
    path: str
    label: str
    total: int = 0
    blank_lines: int = 0
    records: list[RawRecord] = field(default_factory=list)
    parsed: list[ParsedRecord] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    schema_counts: dict[str, int] = field(default_factory=dict)
    duplicates: DupReport = field(default_factory=DupReport)
    lengths: LengthSummary = field(default_factory=LengthSummary)
    is_val: bool = False

    @property
    def valid(self) -> int:
        return sum(1 for parsed in self.parsed if parsed is not None and not parsed.has_error)

    @property
    def invalid(self) -> int:
        return self.total - self.valid

    @property
    def errors(self) -> int:
        return sum(1 for issue in self.issues if issue.level == "error")

    @property
    def warnings(self) -> int:
        return sum(1 for issue in self.issues if issue.level == "warning")

    @property
    def turns(self) -> int:
        return sum(len(parsed.turns) for parsed in self.parsed if parsed is not None)

    def text_items(self, *, valid_only: bool = True) -> list[tuple[int, str]]:
        items = []
        for raw, parsed in zip(self.records, self.parsed):
            if raw.error is not None or parsed is None:
                continue
            if valid_only and parsed.has_error:
                continue
            text = parsed.text
            if text.strip():
                items.append((raw.index, text))
        return items

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "records": self.total,
            "valid": self.valid,
            "invalid": self.invalid,
            "blank_lines": self.blank_lines,
            "turns": self.turns,
            "schemas": dict(sorted(self.schema_counts.items())),
            "length_chars": self.lengths.as_dict(),
            "issues": {"errors": self.errors, "warnings": self.warnings},
            "duplicates": self.duplicates.as_dict(),
        }


def analyze_file(path: str, options: AnalysisOptions | None = None) -> FileAnalysis:
    options = options or AnalysisOptions()
    loaded = read_dataset(path)
    label = loaded.path.rsplit("/", 1)[-1]
    analysis = FileAnalysis(
        path=loaded.path,
        label=label,
        total=len(loaded.records),
        blank_lines=loaded.blank_lines,
        records=loaded.records,
        issues=list(loaded.issues),
        is_val=options.val,
    )

    for raw in loaded.records:
        if raw.error is not None:
            analysis.parsed.append(None)
            issue = raw.error
            analysis.issues.append(
                Issue(
                    issue.code,
                    issue.level,
                    issue.message,
                    dataset=label,
                    line=raw.line,
                    record=raw.index,
                )
            )
            continue
        parsed = parse_record(raw.data, options.schema)
        analysis.parsed.append(parsed)
        name = parsed.schema or "unknown"
        analysis.schema_counts[name] = analysis.schema_counts.get(name, 0) + 1
        for problem in parsed.problems:
            analysis.issues.append(
                Issue(
                    code=problem.code,
                    level=problem.level,
                    message=problem.message,
                    dataset=label,
                    line=raw.line,
                    record=raw.index,
                    field=problem.field,
                )
            )

    analyses_sorted = sorted(analysis.issues, key=lambda issue: issue.sort_key())
    analysis.issues = analyses_sorted

    items = analysis.text_items()
    if options.near_dup:
        analysis.duplicates = find_duplicates(
            items,
            threshold=options.near_dup_threshold,
            shingle_size=options.shingle_size,
            num_perm=options.num_perm,
        )
    else:
        analysis.duplicates = find_exact_duplicates(items)

    analysis.lengths = summarize_lengths([text for _, text in items])
    return analysis


@dataclass
class AnalysisResult:
    files: list[FileAnalysis] = field(default_factory=list)
    val_files: list[FileAnalysis] = field(default_factory=list)
    leakage: list[tuple[str, str, LeakageReport]] = field(default_factory=list)
    options: AnalysisOptions = field(default_factory=AnalysisOptions)

    @property
    def all_files(self) -> list[FileAnalysis]:
        return self.files + self.val_files

    @property
    def errors(self) -> int:
        return sum(f.errors for f in self.all_files)

    @property
    def warnings(self) -> int:
        return sum(f.warnings for f in self.all_files)

    @property
    def issues(self) -> list[Issue]:
        merged = [issue for f in self.all_files for issue in f.issues]
        return sorted(merged, key=lambda issue: issue.sort_key())

    @property
    def exact_groups(self) -> int:
        return sum(len(f.duplicates.exact_groups) for f in self.all_files)

    @property
    def near_groups(self) -> int:
        return sum(len(f.duplicates.near_groups) for f in self.all_files)

    @property
    def leakage_exact(self) -> int:
        return sum(report.exact_pairs for _, _, report in self.leakage)

    @property
    def leakage_near(self) -> int:
        return sum(report.near_pairs for _, _, report in self.leakage)

    @property
    def leakage_val_records(self) -> int:
        return sum(len(report.val_indices) for _, _, report in self.leakage)

    def gate_reasons(self) -> list[str]:
        reasons = []
        if self.errors:
            reasons.append(f"{self.errors} error(s)")
        if self.exact_groups:
            reasons.append(f"{self.exact_groups} exact duplicate group(s)")
        if self.near_groups:
            reasons.append(f"{self.near_groups} near-duplicate group(s)")
        if self.leakage_exact or self.leakage_near:
            reasons.append(
                f"{self.leakage_val_records} val record(s) leaked into train"
            )
        return reasons

    def as_dict(self, gate_checked: bool = False) -> dict:
        reasons = self.gate_reasons() if gate_checked else []
        return {
            "files": [f.as_dict() for f in self.files],
            "val_files": [f.as_dict() for f in self.val_files],
            "totals": {
                "records": sum(f.total for f in self.all_files),
                "valid": sum(f.valid for f in self.all_files),
                "invalid": sum(f.invalid for f in self.all_files),
                "errors": self.errors,
                "warnings": self.warnings,
                "exact_duplicate_groups": self.exact_groups,
                "near_duplicate_groups": self.near_groups,
                "leakage_exact_pairs": self.leakage_exact,
                "leakage_near_pairs": self.leakage_near,
                "leakage_val_records": self.leakage_val_records,
            },
            "issues": [issue.as_dict() for issue in self.issues],
            "leakage": [
                {"val": val_label, "train": train_label, **report.as_dict()}
                for val_label, train_label, report in self.leakage
            ],
            "gate": {
                "checked": gate_checked,
                "failed": bool(reasons),
                "reasons": reasons,
            },
        }


def analyze(
    files: list[str],
    val_files: list[str] | None = None,
    options: AnalysisOptions | None = None,
) -> AnalysisResult:
    options = options or AnalysisOptions()
    result = AnalysisResult(options=options)
    result.files = [analyze_file(path, options) for path in files]
    val_options = AnalysisOptions(**{**options.__dict__, "val": True})
    result.val_files = [analyze_file(path, val_options) for path in (val_files or [])]

    for val_file in result.val_files:
        val_items = val_file.text_items()
        for train_file in result.files:
            report = find_leakage(
                train_file.text_items(),
                val_items,
                threshold=options.near_dup_threshold,
                shingle_size=options.shingle_size,
                num_perm=options.num_perm,
            )
            if report.pairs:
                result.leakage.append((val_file.label, train_file.label, report))
    return result
