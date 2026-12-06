"""Exact and near-duplicate detection (MinHash + banded LSH)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache

from .textutil import normalize_text, text_digest, text_shingles

_MERSENNE = (1 << 61) - 1


@lru_cache(maxsize=16)
def _permutations(num_perm: int, seed: int) -> tuple:
    rnd = random.Random(seed)
    return tuple(
        (rnd.randrange(1, _MERSENNE), rnd.randrange(_MERSENNE)) for _ in range(num_perm)
    )


def minhash_signature(shingles: set[int], num_perm: int = 64, seed: int = 0) -> tuple | None:
    """MinHash signature for a set of 64-bit shingle hashes."""
    if not shingles:
        return None
    perms = _permutations(num_perm, seed)
    return tuple(min((a * (h % _MERSENNE) + b) % _MERSENNE for h in shingles) for a, b in perms)


def jaccard_estimate(sig_a: tuple, sig_b: tuple) -> float:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)


def band_keys(signature: tuple, bands: int, rows: int):
    for band in range(bands):
        chunk = signature[band * rows : (band + 1) * rows]
        yield band, chunk


@dataclass
class DupGroup:
    indices: list[int]
    similarity: float | None = None

    @property
    def size(self) -> int:
        return len(self.indices)

    @property
    def redundant(self) -> int:
        return max(0, len(self.indices) - 1)

    def as_dict(self) -> dict:
        return {"indices": list(self.indices), "size": self.size, "similarity": self.similarity}


@dataclass
class DupReport:
    exact_groups: list[DupGroup] = field(default_factory=list)
    near_groups: list[DupGroup] = field(default_factory=list)

    @property
    def exact_redundant(self) -> int:
        return sum(group.redundant for group in self.exact_groups)

    @property
    def near_redundant(self) -> int:
        return sum(group.redundant for group in self.near_groups)

    def duplicate_indices(self) -> set[int]:
        """Indices that can be dropped, keeping the first record of each group."""
        drop: set[int] = set()
        for group in self.exact_groups + self.near_groups:
            if group.indices:
                drop.update(group.indices[1:])
        return drop

    def as_dict(self) -> dict:
        return {
            "exact_groups": [g.as_dict() for g in self.exact_groups],
            "near_groups": [g.as_dict() for g in self.near_groups],
            "exact_redundant": self.exact_redundant,
            "near_redundant": self.near_redundant,
        }


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class Signatures:
    """Reusable MinHash index for one collection of records."""

    def __init__(
        self,
        items: list[tuple[int, str]],
        *,
        shingle_size: int = 3,
        num_perm: int = 64,
        seed: int = 0,
        bands: int | None = None,
    ) -> None:
        self.num_perm = num_perm
        self.items = items
        self.signatures: dict[int, tuple] = {}
        self.hashes: dict[int, str] = {}
        for index, text in items:
            if not normalize_text(text):
                continue
            self.hashes[index] = text_digest(text)
            sig = minhash_signature(
                text_shingles(text, shingle_size), num_perm=num_perm, seed=seed
            )
            if sig is not None:
                self.signatures[index] = sig
        self.bands = bands if bands is not None else max(1, min(32, num_perm // 4))
        self.rows = max(1, num_perm // self.bands)

    def buckets(self) -> dict[tuple, list[int]]:
        buckets: dict[tuple, list[int]] = {}
        for index, sig in self.signatures.items():
            for band, chunk in band_keys(sig, self.bands, self.rows):
                buckets.setdefault((band, chunk), []).append(index)
        return buckets

    def candidate_pairs(self) -> set[tuple[int, int]]:
        pairs: set[tuple[int, int]] = set()
        for members in self.buckets().values():
            if len(members) < 2:
                continue
            members = sorted(members)
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add((members[i], members[j]))
        return pairs


def find_exact_duplicates(items: list[tuple[int, str]]) -> DupReport:
    """Exact duplicates only; no MinHash signatures are built."""
    by_hash: dict[str, list[int]] = {}
    for index, text in items:
        if not normalize_text(text):
            continue
        by_hash.setdefault(text_digest(text), []).append(index)
    exact_groups = [
        DupGroup(sorted(indices), similarity=1.0)
        for indices in by_hash.values()
        if len(indices) > 1
    ]
    exact_groups.sort(key=lambda group: group.indices[0])
    return DupReport(exact_groups=exact_groups)


def find_duplicates(
    items: list[tuple[int, str]],
    *,
    threshold: float = 0.9,
    shingle_size: int = 3,
    num_perm: int = 64,
    seed: int = 0,
) -> DupReport:
    """Find exact duplicates and near-duplicate groups among (index, text) items."""
    if not (0.0 < threshold <= 1.0):
        raise ValueError("near-duplicate threshold must be in (0, 1]")

    report = find_exact_duplicates(items)
    if len(items) < 2:
        return report

    by_hash: dict[str, list[int]] = {}
    for index, text in items:
        if normalize_text(text):
            by_hash.setdefault(text_digest(text), []).append(index)

    signatures = Signatures(items, shingle_size=shingle_size, num_perm=num_perm, seed=seed)
    same_exact = {index: root for root in by_hash.values() for index in root}
    uf = _UnionFind()
    pair_sims: dict[tuple[int, int], float] = {}
    for a, b in sorted(signatures.candidate_pairs()):
        if same_exact.get(a) is not None and same_exact.get(a) == same_exact.get(b):
            continue
        sim = jaccard_estimate(signatures.signatures[a], signatures.signatures[b])
        if sim >= threshold:
            uf.union(a, b)
            pair_sims[(a, b)] = sim

    groups: dict[int, list[int]] = {}
    for index in uf.parent:
        groups.setdefault(uf.find(index), []).append(index)
    near_groups = []
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort()
        sims = [
            pair_sims[(a, b)]
            for a in members
            for b in members
            if (a, b) in pair_sims
        ]
        near_groups.append(DupGroup(members, similarity=min(sims) if sims else None))
    near_groups.sort(key=lambda g: g.indices[0])
    report.near_groups = near_groups
    return report


@dataclass
class LeakagePair:
    val_index: int
    train_index: int
    similarity: float
    kind: str  # "exact" | "near"


@dataclass
class LeakageReport:
    pairs: list[LeakagePair] = field(default_factory=list)

    @property
    def exact_pairs(self) -> int:
        return sum(1 for pair in self.pairs if pair.kind == "exact")

    @property
    def near_pairs(self) -> int:
        return sum(1 for pair in self.pairs if pair.kind == "near")

    @property
    def val_indices(self) -> set[int]:
        return {pair.val_index for pair in self.pairs}

    def as_dict(self) -> dict:
        return {
            "exact_pairs": self.exact_pairs,
            "near_pairs": self.near_pairs,
            "leaked_val_records": len(self.val_indices),
            "pairs": [
                {
                    "val_index": p.val_index,
                    "train_index": p.train_index,
                    "similarity": round(p.similarity, 4),
                    "kind": p.kind,
                }
                for p in self.pairs
            ],
        }


def find_leakage(
    train_items: list[tuple[int, str]],
    val_items: list[tuple[int, str]],
    *,
    threshold: float = 0.9,
    shingle_size: int = 3,
    num_perm: int = 64,
    seed: int = 0,
) -> LeakageReport:
    """Find val records that also occur (exactly or nearly) in train."""
    if not (0.0 < threshold <= 1.0):
        raise ValueError("near-duplicate threshold must be in (0, 1]")
    report = LeakageReport()
    if not train_items or not val_items:
        return report

    train_hashes: dict[str, list[int]] = {}
    for index, text in train_items:
        if not normalize_text(text):
            continue
        train_hashes.setdefault(text_digest(text), []).append(index)

    seen: set[tuple[int, str]] = set()
    for index, text in val_items:
        if not normalize_text(text):
            continue
        digest = text_digest(text)
        for train_index in train_hashes.get(digest, []):
            key = (index, f"exact:{train_index}")
            if key in seen:
                continue
            seen.add(key)
            report.pairs.append(LeakagePair(index, train_index, 1.0, "exact"))

    train_sigs = Signatures(train_items, shingle_size=shingle_size, num_perm=num_perm, seed=seed)
    val_sigs = Signatures(val_items, shingle_size=shingle_size, num_perm=num_perm, seed=seed)
    train_buckets: dict[tuple, list[int]] = {}
    for index, sig in train_sigs.signatures.items():
        for band, chunk in band_keys(sig, train_sigs.bands, train_sigs.rows):
            train_buckets.setdefault((band, chunk), []).append(index)

    for val_index, val_sig in val_sigs.signatures.items():
        candidates: set[int] = set()
        for band, chunk in band_keys(val_sig, val_sigs.bands, val_sigs.rows):
            candidates.update(train_buckets.get((band, chunk), ()))
        for train_index in sorted(candidates):
            train_digest = train_sigs.hashes.get(train_index)
            val_digest = val_sigs.hashes.get(val_index)
            key = (val_index, f"near:{train_index}")
            if train_digest is not None and train_digest == val_digest:
                continue
            if key in seen:
                continue
            sim = jaccard_estimate(val_sig, train_sigs.signatures[train_index])
            if sim >= threshold:
                seen.add(key)
                report.pairs.append(LeakagePair(val_index, train_index, sim, "near"))
    report.pairs.sort(key=lambda p: (p.val_index, -p.similarity, p.train_index))
    return report
