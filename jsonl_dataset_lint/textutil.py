"""Text normalisation, hashing and shingling shared by dedup and leakage checks."""

from __future__ import annotations

import hashlib


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace so cosmetic edits do not hide duplicates."""
    return " ".join(text.lower().split())


def text_digest_bytes(text: str) -> bytes:
    """Raw SHA-1 of the normalised text (20 bytes, half the size of the hex form)."""
    return hashlib.sha1(normalize_text(text).encode("utf-8")).digest()


def text_digest(text: str) -> str:
    return text_digest_bytes(text).hex()


def char_shingles(text: str, size: int = 5) -> set[int]:
    """Return hashed character n-grams of the normalised text.

    Character n-grams work for whitespace-free languages (Korean, Chinese,
    Japanese) where word n-grams would produce one giant shingle per line.
    """
    if size < 1:
        raise ValueError("shingle size must be >= 1")
    normal = normalize_text(text)
    if not normal:
        return set()
    compact = normal.replace(" ", "")
    if not compact:
        return set()
    if len(compact) <= size:
        payloads = [compact]
    else:
        payloads = [compact[i : i + size] for i in range(len(compact) - size + 1)]
    return {
        int.from_bytes(hashlib.blake2b(p.encode("utf-8"), digest_size=8).digest(), "big")
        for p in payloads
    }


def text_shingles(text: str, size: int = 3) -> set[int]:
    """Hashed n-grams over whitespace tokens, falling back to characters.

    Word n-grams keep their similarity when a word is inserted or replaced;
    character n-grams would shift every following shingle. For text without
    whitespace (or with fewer tokens than the shingle size) character
    n-grams are used instead.
    """
    if size < 1:
        raise ValueError("shingle size must be >= 1")
    normal = normalize_text(text)
    if not normal:
        return set()
    tokens = normal.split()
    if len(tokens) > size:
        payloads = [" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)]
    else:
        return char_shingles(text, max(3, size))
    return {
        int.from_bytes(hashlib.blake2b(p.encode("utf-8"), digest_size=8).digest(), "big")
        for p in payloads
    }


def estimate_tokens(chars: int) -> int:
    """Character-based token estimate: ~4 characters per token.

    This is deliberately crude; see the README caveats.
    """
    if chars <= 0:
        return 0
    return (chars + 3) // 4
