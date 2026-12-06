from __future__ import annotations

import pytest

from jsonl_dataset_lint.stats import LengthSummary, percentile, summarize_lengths
from jsonl_dataset_lint.textutil import estimate_tokens


def test_percentile_empty():
    assert percentile([], 50) == 0


def test_percentile_median_odd():
    assert percentile([1, 2, 3, 4, 5], 50) == 3


def test_percentile_median_even_uses_nearest_rank():
    assert percentile([1, 2, 3, 4], 50) == 2


def test_percentile_95():
    values = list(range(1, 101))
    assert percentile(values, 95) == 95


def test_percentile_bounds():
    assert percentile([7], 0) == 7
    assert percentile([7], 100) == 7


def test_summarize_lengths():
    summary = summarize_lengths(["a", "bbb", "cc", "dddd"])
    assert summary.count == 4
    assert summary.total_chars == 10
    assert summary.mean_chars == 2.5
    assert summary.min_chars == 1
    assert summary.max_chars == 4
    assert summary.p50_chars == 2
    assert summary.p95_chars == 4


def test_summarize_lengths_empty():
    summary = summarize_lengths([])
    assert summary == LengthSummary()


def test_unicode_length_counts_characters():
    summary = summarize_lengths(["고양이", "🐈"])
    assert summary.max_chars == 3


def test_estimate_tokens_rounds_up():
    assert estimate_tokens(0) == 0
    assert estimate_tokens(1) == 1
    assert estimate_tokens(4) == 1
    assert estimate_tokens(5) == 2
    assert estimate_tokens(400) == 100


def test_length_summary_est_tokens():
    summary = summarize_lengths(["a" * 100, "b" * 400])
    assert summary.est_p50_tokens == 25
    assert summary.est_p95_tokens == 100
    assert summary.est_max_tokens == 100
    assert summary.est_total_tokens == 125


def test_summary_as_dict_shape():
    payload = summarize_lengths(["abcd"]).as_dict()
    assert payload["p50_chars"] == 4
    assert payload["est_tokens"]["max"] == 1
    assert set(payload) >= {"count", "mean_chars", "p95_chars"}


def test_percentile_p99():
    values = list(range(1, 201))
    assert percentile(values, 99) == 198


def test_percentile_with_ties():
    assert percentile([5, 5, 5, 5], 95) == 5


def test_negative_percentile_clamped():
    assert percentile([1], -5) == 1


def test_estimate_tokens_negative():
    assert estimate_tokens(-3) == 0


def test_pytest_parametrized_estimate():
    for chars, tokens in [(8, 2), (9, 3), (1000, 250), (1001, 251)]:
        assert estimate_tokens(chars) == tokens


def test_summarize_single_value():
    summary = summarize_lengths(["hello"])
    assert summary.p50_chars == summary.p95_chars == summary.max_chars == 5


def test_percentile_raises_nothing_for_two_values():
    assert percentile([10, 20], 50) == 10
    assert percentile([10, 20], 95) == 20


def test_pytest_raises_not_needed_here():
    with pytest.raises(TypeError):
        percentile([1, 2], None)  # type: ignore[arg-type]
