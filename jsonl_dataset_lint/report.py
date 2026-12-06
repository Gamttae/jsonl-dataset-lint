"""Rendering of analysis results: aligned table, Markdown, JSON."""

from __future__ import annotations

import json

from . import __version__
from .analyze import AnalysisResult

UP = "↑"


def _int(value: int) -> str:
    return f"{value:,}"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [len(header) for header in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = [
        "  " + "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)).rstrip()
    ]
    for row in rows:
        lines.append(
            "  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        )
    return lines


def _issue_line(issue, max_message: int = 120) -> str:
    message = issue.message
    if len(message) > max_message:
        message = message[: max_message - 1] + "…"
    location = issue.dataset
    if issue.line is not None:
        location += f":{issue.line}"
    extras = []
    if issue.record is not None:
        extras.append(f"record {issue.record}")
    if issue.field:
        extras.append(issue.field)
    if extras:
        location += " (" + ", ".join(extras) + ")"
    return f"  {issue.level.upper():<8} {location:<32} {issue.code:<20} {message}"


def render_table(
    result: AnalysisResult, *, gate_checked: bool = False, max_issues: int = 50
) -> str:
    lines = [f"jsonl-dataset-lint {__version__}"]
    lines.append("")

    lines.append("Datasets")
    rows = []
    for file in result.all_files:
        schemas = ", ".join(f"{name} {_int(count)}" for name, count in file.schema_counts.items())
        suffix = " (val)" if file.is_val else ""
        rows.append(
            [
                f"{file.label}{suffix}",
                _int(file.total),
                _int(file.valid),
                _int(file.invalid),
                schemas or "-",
            ]
        )
    lines.extend(_table(["dataset", "records", "valid", "invalid", "schemas"], rows))
    lines.append("")

    lines.append("Length (chars; est. tokens = chars / 4)")
    rows = []
    for file in result.all_files:
        length = file.lengths
        rows.append(
            [
                file.label,
                _int(file.turns),
                _int(length.p50_chars),
                _int(length.p95_chars),
                _int(length.max_chars),
                _int(length.est_p50_tokens),
                _int(length.est_p95_tokens),
                _int(length.est_max_tokens),
            ]
        )
    lines.extend(
        _table(
            ["dataset", "turns", "p50", "p95", "max", "est p50", "est p95", "est max"],
            rows,
        )
    )
    lines.append("")

    by_level = {"error": 0, "warning": 0}
    for issue in result.issues:
        if issue.level in by_level:
            by_level[issue.level] += 1
    lines.append(f"Issues ({_int(by_level['error'])} errors, {_int(by_level['warning'])} warnings)")
    shown = result.issues[:max_issues]
    for issue in shown:
        lines.append(_issue_line(issue))
    if len(result.issues) > len(shown):
        lines.append(
            f"  ... {len(result.issues) - len(shown)} more issue(s); use --format json for all"
        )
    if not result.issues:
        lines.append("  none")
    lines.append("")

    lines.append("Duplicates")
    any_dups = False
    for file in result.all_files:
        dup = file.duplicates
        if not dup.exact_groups and not dup.near_groups:
            continue
        any_dups = True
        near_note = ""
        if dup.near_groups:
            near_note = (
                f"; near: {len(dup.near_groups)} group(s) / "
                f"{_int(dup.near_redundant)} redundant record(s) at Jaccard >= "
                f"{result.options.near_dup_threshold:.2f}"
            )
        lines.append(
            f"  {file.label}  exact: {len(dup.exact_groups)} group(s) / "
            f"{_int(dup.exact_redundant)} redundant record(s){near_note}"
        )
        for group in (dup.exact_groups + dup.near_groups)[:3]:
            kind = "exact" if group in dup.exact_groups else "near"
            lines.append(
                f"    {kind} records: "
                + ", ".join(f"{file.label}:{i}" for i in group.indices[:8])
                + (" ..." if len(group.indices) > 8 else "")
            )
    if not any_dups:
        lines.append("  none")
    lines.append("")

    lines.append("Leakage")
    if not result.leakage:
        lines.append("  none" if result.val_files else "  no --val file given, leakage not checked")
    for val_label, train_label, report in result.leakage:
        lines.append(
            f"  {val_label} <- {train_label}  exact {_int(report.exact_pairs)} pair(s), "
            f"near {_int(report.near_pairs)} pair(s), {_int(len(report.val_indices))} val record(s)"
        )
        for pair in report.pairs[:3]:
            lines.append(
                f"    {val_label}:{pair.val_index} ~ {train_label}:{pair.train_index}  "
                f"similarity {pair.similarity:.2f} ({pair.kind})"
            )
    lines.append("")

    if gate_checked:
        reasons = result.gate_reasons()
        if reasons:
            lines.append("Result: FAIL - " + ", ".join(reasons))
        else:
            lines.append("Result: PASS (no errors, duplicates or leakage)")
    return "\n".join(lines).rstrip() + "\n"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def render_json(result: AnalysisResult, *, gate_checked: bool = False) -> str:
    payload = {"tool": "jsonl-dataset-lint", "version": __version__}
    payload.update(result.as_dict(gate_checked=gate_checked))
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def render_markdown(
    result: AnalysisResult, *, gate_checked: bool = False, max_issues: int = 50
) -> str:
    lines = [f"# jsonl-dataset-lint {__version__}", ""]

    lines.append("## Datasets")
    lines.append("")
    lines.append("| dataset | records | valid | invalid | schemas |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    for file in result.all_files:
        schemas = ", ".join(f"{name} {_int(count)}" for name, count in file.schema_counts.items())
        suffix = " (val)" if file.is_val else ""
        lines.append(
            f"| {_md_escape(file.label + suffix)} | {_int(file.total)} | {_int(file.valid)} | "
            f"{_int(file.invalid)} | {_md_escape(schemas or '-')} |"
        )
    lines.append("")

    lines.append("## Length")
    lines.append("")
    lines.append(
        "| dataset | turns | p50 chars | p95 chars | max chars | est p50 | est p95 | est max |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for file in result.all_files:
        length = file.lengths
        lines.append(
            f"| {_md_escape(file.label)} | {_int(file.turns)} | {_int(length.p50_chars)} | "
            f"{_int(length.p95_chars)} | {_int(length.max_chars)} | "
            f"{_int(length.est_p50_tokens)} | {_int(length.est_p95_tokens)} | "
            f"{_int(length.est_max_tokens)} |"
        )
    lines.append("")

    lines.append("## Issues")
    lines.append("")
    if result.issues:
        lines.append("| level | location | code | message |")
        lines.append("| --- | --- | --- | --- |")
        for issue in result.issues[:max_issues]:
            location = issue.dataset + (f":{issue.line}" if issue.line is not None else "")
            if issue.field:
                location += f" ({issue.field})"
            lines.append(
                f"| {issue.level.upper()} | {_md_escape(location)} | `{issue.code}` | "
                f"{_md_escape(issue.message)} |"
            )
        remaining = len(result.issues) - len(result.issues[:max_issues])
        if remaining:
            lines.append("")
            lines.append(f"_{remaining} more issue(s); use `--format json` for all._")
    else:
        lines.append("No issues.")
    lines.append("")

    lines.append("## Duplicates")
    lines.append("")
    found = False
    for file in result.all_files:
        dup = file.duplicates
        if not dup.exact_groups and not dup.near_groups:
            continue
        found = True
        lines.append(
            f"- **{file.label}**: exact {len(dup.exact_groups)} group(s) / "
            f"{_int(dup.exact_redundant)} redundant; near {len(dup.near_groups)} group(s) / "
            f"{_int(dup.near_redundant)} redundant (Jaccard >= "
            f"{result.options.near_dup_threshold:.2f})"
        )
    if not found:
        lines.append("No duplicates.")
    lines.append("")

    lines.append("## Leakage")
    lines.append("")
    if not result.leakage:
        lines.append("No leakage detected." if result.val_files else "No `--val` file given.")
    for val_label, train_label, report in result.leakage:
        lines.append(
            f"- **{val_label}** vs **{train_label}**: {_int(report.exact_pairs)} exact pair(s), "
            f"{_int(report.near_pairs)} near pair(s), "
            f"{_int(len(report.val_indices))} val record(s) affected"
        )
    lines.append("")

    if gate_checked:
        reasons = result.gate_reasons()
        lines.append("## Gate")
        lines.append("")
        if reasons:
            lines.append("**FAIL** - " + ", ".join(reasons))
        else:
            lines.append("**PASS** - no errors, duplicates or leakage")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
