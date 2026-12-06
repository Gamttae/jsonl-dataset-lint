from __future__ import annotations

import pytest

from jsonl_dataset_lint.dedup import (
    DupGroup,
    Signatures,
    band_keys,
    find_duplicates,
    find_exact_duplicates,
    find_leakage,
    jaccard_estimate,
    minhash_signature,
)
from jsonl_dataset_lint.textutil import char_shingles, normalize_text, text_digest


def test_normalize_text_collapses_space_and_case():
    assert normalize_text("  Hello\n\tWORLD  ") == "hello world"


def test_text_digest_ignores_case_and_whitespace():
    assert text_digest("Hello  World") == text_digest("hello world")


def test_text_digest_changes_with_content():
    assert text_digest("a") != text_digest("b")


def test_char_shingles_size():
    assert len(char_shingles("abcdef", 5)) == 2


def test_char_shingles_short_text():
    assert len(char_shingles("abc", 5)) == 1


def test_char_shingles_empty_text():
    assert char_shingles("   ", 5) == set()


def test_char_shingles_invalid_size():
    with pytest.raises(ValueError):
        char_shingles("abc", 0)


def test_char_shingles_are_stable():
    assert char_shingles("한국어 텍스트", 3) == char_shingles("한국어 텍스트", 3)


def test_minhash_empty_set():
    assert minhash_signature(set()) is None


def test_minhash_deterministic():
    shingles = char_shingles("hello world")
    assert minhash_signature(shingles) == minhash_signature(shingles)


def test_minhash_length():
    assert len(minhash_signature(char_shingles("hello world"), num_perm=32)) == 32


def test_jaccard_identical():
    sig = minhash_signature(char_shingles("hello"))
    assert jaccard_estimate(sig, sig) == 1.0


def test_jaccard_mismatched_lengths():
    assert jaccard_estimate((1, 2), (1, 2, 3)) == 0.0


def test_jaccard_empty():
    assert jaccard_estimate((), ()) == 0.0


def test_band_keys_count():
    sig = minhash_signature(char_shingles("hello world"), num_perm=16)
    keys = list(band_keys(sig, bands=4, rows=4))
    assert len(keys) == 4
    assert all(len(chunk) == 4 for _, chunk in keys)


def test_dup_group_redundant():
    group = DupGroup([1, 2, 3])
    assert group.size == 3
    assert group.redundant == 2


def test_exact_duplicates_grouped():
    items = [(0, "hello world"), (1, "hello world"), (2, "different")]
    report = find_duplicates(items)
    assert len(report.exact_groups) == 1
    assert report.exact_groups[0].indices == [0, 1]
    assert report.exact_redundant == 1


def test_exact_duplicates_ignore_case_and_spacing():
    items = [(0, "Hello   World"), (1, "hello world\n")]
    report = find_duplicates(items)
    assert len(report.exact_groups) == 1


def test_near_duplicates_grouped():
    base = "The quick brown fox jumps over the lazy dog near the river bank at noon."
    edited = "The quick brown fox jumps over the lazy dog near the river bank at midnight."
    items = [(0, base), (1, edited), (2, "Completely unrelated content about Rust lifetimes.")]
    report = find_duplicates(items, threshold=0.7)
    assert any(set(group.indices) >= {0, 1} for group in report.near_groups)


def test_near_duplicates_below_threshold_not_grouped():
    items = [
        (0, "alpha beta gamma delta epsilon zeta"),
        (1, "totally different words that share nothing at all here"),
    ]
    report = find_duplicates(items, threshold=0.99)
    assert report.near_groups == []


def test_exact_and_near_do_not_double_report_same_group():
    items = [(0, "same text"), (1, "same text")]
    report = find_duplicates(items, threshold=0.5)
    assert len(report.exact_groups) == 1
    assert report.near_groups == []


def test_duplicate_indices_keeps_first():
    items = [(0, "dup line"), (1, "dup line"), (2, "unique")]
    report = find_duplicates(items)
    assert report.duplicate_indices() == {1}


def test_duplicate_indices_empty():
    report = find_duplicates([(0, "a"), (1, "b")])
    assert report.duplicate_indices() == set()


def test_duplicates_skip_blank_text():
    report = find_duplicates([(0, "   "), (1, "")])
    assert report.exact_groups == []


def test_duplicates_single_item():
    assert find_duplicates([(0, "only one")]).exact_groups == []


def test_find_exact_duplicates_only():
    report = find_exact_duplicates([(0, "same"), (1, "same"), (2, "other")])
    assert len(report.exact_groups) == 1
    assert report.near_groups == []


def test_find_exact_duplicates_skips_blank():
    assert find_exact_duplicates([(0, " "), (1, "")]).exact_groups == []


def test_invalid_threshold():
    with pytest.raises(ValueError):
        find_duplicates([(0, "a")], threshold=0)


def test_signatures_skip_empty_text():
    sigs = Signatures([(0, "a"), (1, "  ")])
    assert 1 not in sigs.signatures


def test_signatures_candidate_pairs_include_similar():
    items = [
        (0, "the quick brown fox jumps over the lazy dog"),
        (1, "the quick brown fox jumps over the lazy dog!"),
        (2, "zzz qqq xxx"),
    ]
    sigs = Signatures(items)
    assert (0, 1) in sigs.candidate_pairs()


def test_leakage_exact_pairs():
    train = [(0, "shared example"), (1, "other")]
    val = [(0, "shared example")]
    report = find_leakage(train, val)
    assert report.exact_pairs == 1
    assert report.pairs[0].kind == "exact"
    assert report.val_indices == {0}


def test_leakage_counts_multiple_train_copies():
    train = [(0, "dup"), (1, "dup")]
    val = [(0, "dup")]
    report = find_leakage(train, val)
    assert report.exact_pairs == 2


def test_leakage_near_pair():
    train = [(0, "one two three four five six seven eight nine ten")]
    val = [(0, "one two three four five six seven eight nine eleven")]
    report = find_leakage(train, val, threshold=0.6)
    assert report.near_pairs == 1
    assert report.pairs[0].kind == "near"


def test_leakage_none():
    report = find_leakage([(0, "alpha beta")], [(0, "gamma delta")])
    assert report.pairs == []


def test_leakage_empty_val():
    assert find_leakage([(0, "a")], []).pairs == []


def test_leakage_empty_train():
    assert find_leakage([], [(0, "a")]).pairs == []


def test_leakage_as_dict():
    report = find_leakage([(0, "x")], [(3, "x")])
    payload = report.as_dict()
    assert payload["exact_pairs"] == 1
    assert payload["pairs"][0]["val_index"] == 3
    assert payload["pairs"][0]["similarity"] == 1.0


def test_dup_report_as_dict():
    report = find_duplicates([(0, "a"), (1, "a")])
    payload = report.as_dict()
    assert payload["exact_groups"][0]["size"] == 2
    assert payload["exact_redundant"] == 1


def test_invalid_leakage_threshold():
    with pytest.raises(ValueError):
        find_leakage([(0, "a")], [(0, "b")], threshold=1.5)
