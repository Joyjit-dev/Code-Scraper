"""Normalisation + similarity so consecutive identical frames are not repeated."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_WHITESPACE = re.compile(r"\s+")
_NOISE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    """Collapse whitespace and strip the ends."""
    return _WHITESPACE.sub(" ", (text or "").replace("\u00a0", " ")).strip()


def compare_key(text: str) -> str:
    """Case/punctuation-insensitive key used for duplicate detection."""
    return _WHITESPACE.sub(" ", _NOISE.sub("", normalize(text).casefold())).strip()


def same_text(a: str, b: str, threshold: float = 0.85) -> bool:
    """True when ``a`` and ``b`` should be treated as the same on-screen text.

    ``threshold`` must be in (0, 1]: 1.0 skips only exact repeats, lower values
    also skip near-identical OCR noise (one garbled character in a caption).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("similarity threshold must be in (0, 1]")
    ka, kb = compare_key(a), compare_key(b)
    if not ka or not kb:
        return ka == kb
    if ka == kb:
        return True
    return SequenceMatcher(None, ka, kb, autojunk=False).ratio() >= threshold


def clean_lines(lines) -> str:
    """Join OCR lines, dropping blanks and repeats within the same frame."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in lines:
        text = normalize(raw)
        key = compare_key(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return " ".join(out)
