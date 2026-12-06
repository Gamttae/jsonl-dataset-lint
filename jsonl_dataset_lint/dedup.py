"""Exact and near-duplicate detection (MinHash + banded LSH).

The :class:`SignatureIndex` at the bottom of this module is the incremental form used by
``--streaming``: records can be added one at a time, the source text is dropped immediately,
and only a 64-bit-packed MinHash signature plus the SHA-1 digest stay in memory.
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass, field
from functools import lru_cache

from .textutil import normalize_text, text_digest_bytes, text_shingles

_MERSENNE = (1 << 61) - 1


@lru_cache(maxsize=16)
def _permutations(num_perm: int, seed: int) -> tuple:
    rnd = random.Random(seed)
    return tuple((rnd.randrange(1, _MERSENNE), rnd.randrange(_MERSENNE)) for _ in range(num_perm))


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


def pack_signature(signature: tuple) -> bytes:
    """Pack a MinHash signature as little-endian uint64s (8 bytes per permutation)."""
    return struct.pack("<%dQ" % len(signature), *signature)


def unpack_signature(packed: bytes) -> tuple:
    return struct.unpack("<%dQ" % (len(packed) // 8), packed)


def packed_similarity(sig_a: bytes, sig_b: bytes) -> float:
    """Jaccard estimate between two packed signatures, without unpacking to Python ints."""
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    view_a = memoryview(sig_a).cast("Q")
    view_b = memoryview(sig_b).cast("Q")
    matches = sum(1 for left, right in zip(view_a, view_b) if left == right)
    return matches / len(view_a)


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


class SignatureIndex:
    """Incremental exact-hash and MinHash index that never stores record text.

    ``add()`` computes the normalised digest and MinHash signature for one record and throws
    the text away.  Memory grows with the number of records (a 20-byte digest and, when
    enabled, a ``num_perm * 8`` byte signature per non-empty record), not with the size of
    the records themselves, which is what makes multi-GB ``--streaming`` runs possible.
    """

    def __init__(
        self,
        *,
        shingle_size: int = 3,
        num_perm: int = 64,
        seed: int = 0,
        bands: int | None = None,
        with_signatures: bool = True,
    ) -> None:
        self.shingle_size = shingle_size
        self.num_perm = num_perm
        self.seed = seed
        self.with_signatures = with_signatures
        self.bands = bands if bands is not None else max(1, min(32, num_perm // 4))
        self.rows = max(1, num_perm // self.bands)
        self.count = 0
        self.digests: dict[bytes, list[int]] = {}
        self.digest_of: dict[int, bytes] = {}
        self.signatures: dict[int, bytes] = {}
        self._buckets: dict[tuple, list[int]] | None = None

    def add(self, index: int, text: str) -> None:
        self.count += 1
        if not normalize_text(text):
            return
        digest = text_digest_bytes(text)
        self.digests.setdefault(digest, []).append(index)
        self.digest_of[index] = digest
        if not self.with_signatures:
            return
        signature = minhash_signature(
            text_shingles(text, self.shingle_size), num_perm=self.num_perm, seed=self.seed
        )
        if signature is not None:
            self.signatures[index] = pack_signature(signature)
            self._buckets = None

    @property
    def signature_bytes(self) -> int:
        return sum(len(signature) for signature in self.signatures.values())

    def exact_groups(self) -> list[DupGroup]:
        groups = [
            DupGroup(sorted(indices), similarity=1.0)
            for indices in self.digests.values()
            if len(indices) > 1
        ]
        groups.sort(key=lambda group: group.indices[0])
        return groups

    def buckets(self) -> dict[tuple, list[int]]:
        if self._buckets is None:
            buckets: dict[tuple, list[int]] = {}
            width = self.rows * 8
            for index, signature in self.signatures.items():
                for band in range(self.bands):
                    key = (band, signature[band * width : (band + 1) * width])
                    buckets.setdefault(key, []).append(index)
            self._buckets = buckets
        return self._buckets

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

    def similarity(self, left: int, right: int) -> float:
        return packed_similarity(self.signatures[left], self.signatures[right])

    def _same_exact_bucket(self, same: dict[int, int], a: int, b: int) -> bool:
        return same.get(a) is not None and same.get(a) == same.get(b)

    def duplicate_report(self, threshold: float = 0.9) -> DupReport:
        """Exact groups plus near-duplicate groups above ``threshold``."""
        report = DupReport(exact_groups=self.exact_groups())
        if self.count < 2 or not self.signatures:
            return report

        same: dict[int, int] = {}
        for bucket_id, indices in enumerate(self.digests.values()):
            for index in indices:
                same[index] = bucket_id

        union_find = _UnionFind()
        pair_sims: dict[tuple[int, int], float] = {}
        for a, b in sorted(self.candidate_pairs()):
            if self._same_exact_bucket(same, a, b):
                continue
            similarity = self.similarity(a, b)
            if similarity >= threshold:
                union_find.union(a, b)
                pair_sims[(a, b)] = similarity

        groups: dict[int, list[int]] = {}
        for index in union_find.parent:
            groups.setdefault(union_find.find(index), []).append(index)
        near_groups = []
        for members in groups.values():
            if len(members) < 2:
                continue
            members.sort()
            sims = [pair_sims[(a, b)] for a in members for b in members if (a, b) in pair_sims]
            near_groups.append(DupGroup(members, similarity=min(sims) if sims else None))
        near_groups.sort(key=lambda group: group.indices[0])
        report.near_groups = near_groups
        return report


class Signatures:
    """Reusable MinHash index for one collection of records (in-memory API)."""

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
        self._index = SignatureIndex(
            shingle_size=shingle_size, num_perm=num_perm, seed=seed, bands=bands
        )
        for index, text in items:
            self._index.add(index, text)
        self.bands = self._index.bands
        self.rows = self._index.rows
        self.signatures: dict[int, tuple] = {
            index: unpack_signature(packed) for index, packed in self._index.signatures.items()
        }
        self.hashes: dict[int, str] = {
            index: digest.hex() for index, digest in self._index.digest_of.items()
        }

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


def _digest_groups(items: list[tuple[int, str]]) -> list[DupGroup]:
    by_hash: dict[bytes, list[int]] = {}
    for index, text in items:
        if not normalize_text(text):
            continue
        by_hash.setdefault(text_digest_bytes(text), []).append(index)
    groups = [
        DupGroup(sorted(indices), similarity=1.0)
        for indices in by_hash.values()
        if len(indices) > 1
    ]
    groups.sort(key=lambda group: group.indices[0])
    return groups


def find_exact_duplicates(items: list[tuple[int, str]]) -> DupReport:
    """Exact duplicates only; no MinHash signatures are built."""
    return DupReport(exact_groups=_digest_groups(items))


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

    index = SignatureIndex(shingle_size=shingle_size, num_perm=num_perm, seed=seed)
    for item_index, text in items:
        index.add(item_index, text)
    return index.duplicate_report(threshold)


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


def leakage_between(
    train: SignatureIndex,
    val: SignatureIndex,
    *,
    threshold: float = 0.9,
) -> LeakageReport:
    """Find val records that also occur (exactly or nearly) in train.

    Works on the incremental indexes, so the caller never has to keep the records.
    """
    if not (0.0 < threshold <= 1.0):
        raise ValueError("near-duplicate threshold must be in (0, 1]")
    report = LeakageReport()
    if train.count == 0 or val.count == 0:
        return report

    seen: set[tuple[int, str]] = set()
    for val_index, digest in val.digest_of.items():
        for train_index in train.digests.get(digest, []):
            key = (val_index, f"exact:{train_index}")
            if key in seen:
                continue
            seen.add(key)
            report.pairs.append(LeakagePair(val_index, train_index, 1.0, "exact"))

    train_buckets = train.buckets()
    for val_index, signature in val.signatures.items():
        candidates: set[int] = set()
        width = val.rows * 8
        for band in range(val.bands):
            candidates.update(
                train_buckets.get((band, signature[band * width : (band + 1) * width]), ())
            )
        val_digest = val.digest_of.get(val_index)
        for train_index in sorted(candidates):
            key = (val_index, f"near:{train_index}")
            if train.digest_of.get(train_index) == val_digest:
                continue
            if key in seen:
                continue
            similarity = packed_similarity(signature, train.signatures[train_index])
            if similarity >= threshold:
                seen.add(key)
                report.pairs.append(LeakagePair(val_index, train_index, similarity, "near"))
    report.pairs.sort(key=lambda p: (p.val_index, -p.similarity, p.train_index))
    return report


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
    train = SignatureIndex(shingle_size=shingle_size, num_perm=num_perm, seed=seed)
    val = SignatureIndex(shingle_size=shingle_size, num_perm=num_perm, seed=seed)
    for index, text in train_items:
        train.add(index, text)
    for index, text in val_items:
        val.add(index, text)
    return leakage_between(train, val, threshold=threshold)
