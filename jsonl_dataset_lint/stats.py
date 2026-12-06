"""Character-length and approximate-token statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .textutil import estimate_tokens


def percentile(sorted_values: list[int], pct: float) -> int:
    """Nearest-rank percentile (no interpolation), deterministic across versions."""
    if not sorted_values:
        return 0
    if pct <= 0:
        return sorted_values[0]
    if pct >= 100:
        return sorted_values[-1]
    rank = math.ceil(pct / 100 * len(sorted_values)) - 1
    rank = max(0, min(rank, len(sorted_values) - 1))
    return sorted_values[rank]


@dataclass
class LengthSummary:
    count: int = 0
    total_chars: int = 0
    mean_chars: float = 0.0
    min_chars: int = 0
    p50_chars: int = 0
    p95_chars: int = 0
    p99_chars: int = 0
    max_chars: int = 0

    @property
    def est_total_tokens(self) -> int:
        return estimate_tokens(self.total_chars)

    @property
    def est_p50_tokens(self) -> int:
        return estimate_tokens(self.p50_chars)

    @property
    def est_p95_tokens(self) -> int:
        return estimate_tokens(self.p95_chars)

    @property
    def est_max_tokens(self) -> int:
        return estimate_tokens(self.max_chars)

    def as_dict(self) -> dict:
        return {
            "count": self.count,
            "total_chars": self.total_chars,
            "mean_chars": round(self.mean_chars, 1),
            "min_chars": self.min_chars,
            "p50_chars": self.p50_chars,
            "p95_chars": self.p95_chars,
            "p99_chars": self.p99_chars,
            "max_chars": self.max_chars,
            "est_tokens": {
                "p50": self.est_p50_tokens,
                "p95": self.est_p95_tokens,
                "max": self.est_max_tokens,
                "total": self.est_total_tokens,
            },
        }


def summarize_lengths(texts: list[str]) -> LengthSummary:
    values = sorted(len(text) for text in texts)
    summary = LengthSummary(count=len(values))
    if not values:
        return summary
    summary.total_chars = sum(values)
    summary.mean_chars = summary.total_chars / len(values)
    summary.min_chars = values[0]
    summary.p50_chars = percentile(values, 50)
    summary.p95_chars = percentile(values, 95)
    summary.p99_chars = percentile(values, 99)
    summary.max_chars = values[-1]
    return summary
