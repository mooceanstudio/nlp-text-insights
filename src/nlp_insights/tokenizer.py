"""Tokenization, normalization, and sentence segmentation.

The functions here are deliberately dependency-free and deterministic so the
rest of the toolkit rests on a predictable, well-tested foundation.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

from .stopwords import STOP_WORDS

# A word is a run of letters/digits, allowing internal apostrophes and hyphens
# (e.g. "don't", "state-of-the-art"). Leading/trailing punctuation is excluded.
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")

# Sentence terminators followed by whitespace and a capital/quote/digit.
# A small abbreviation guard prevents splitting on common honorifics.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc",
    "ltd", "co", "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
}
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


def normalize(text: str) -> str:
    """Normalize Unicode and collapse whitespace.

    Applies NFKC normalization (folding compatibility characters such as
    fancy quotes and ligatures) and squeezes runs of whitespace into a single
    space, preserving overall content.
    """
    text = unicodedata.normalize("NFKC", text)
    # Normalize the assorted Unicode quote/dash characters to ASCII so
    # downstream regexes behave predictably.
    replacements = {
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "–": "-", "—": "-", "…": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return re.sub(r"[ \t ]+", " ", text).strip()


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    """Split *text* into word tokens.

    Parameters
    ----------
    text:
        Input string.
    lowercase:
        When ``True`` (default) tokens are lower-cased for consistent counting.
    """
    tokens = _WORD_RE.findall(text)
    if lowercase:
        return [t.lower() for t in tokens]
    return tokens


def remove_stop_words(tokens: List[str]) -> List[str]:
    """Return *tokens* with stop words removed (case-insensitive)."""
    return [t for t in tokens if t.lower() not in STOP_WORDS]


def sentences(text: str) -> List[str]:
    """Segment *text* into sentences.

    Uses a terminator-based splitter with an abbreviation guard. This is a
    pragmatic, dependency-free segmenter that handles the common cases in
    reviews, articles, and business prose well.
    """
    text = normalize(text)
    if not text:
        return []

    # Provisional split on sentence boundaries.
    raw_parts = _SENTENCE_BOUNDARY_RE.split(text)

    merged: List[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if merged:
            # Re-attach fragments that were split after a known abbreviation
            # (e.g. "Dr." should not end a sentence).
            prev = merged[-1]
            last_word = _last_word(prev)
            if last_word in _ABBREVIATIONS:
                merged[-1] = f"{prev} {part}"
                continue
        merged.append(part)
    return merged


def _last_word(sentence: str) -> str:
    match = None
    for match in _WORD_RE.finditer(sentence):
        pass
    return match.group(0).lower() if match else ""
