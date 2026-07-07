"""Curated English stop-word list.

Kept intentionally compact and hand-picked for text-analysis tasks:
high-frequency function words that carry little topical signal. Sentiment
negators (``not``, ``no``, ``never``) are deliberately *excluded* so the
sentiment model can still see them.
"""

from __future__ import annotations

from typing import FrozenSet

STOP_WORDS: FrozenSet[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "being", "below",
        "between", "both", "but", "by", "can", "could", "did", "do", "does",
        "doing", "down", "during", "each", "few", "for", "from", "further",
        "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
        "its", "itself", "just", "me", "more", "most", "my", "myself", "of",
        "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
        "out", "over", "own", "same", "she", "should", "so", "some", "such",
        "than", "that", "the", "their", "theirs", "them", "themselves", "then",
        "there", "these", "they", "this", "those", "through", "to", "too",
        "under", "until", "up", "very", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with",
        "would", "you", "your", "yours", "yourself", "yourselves",
    }
)


def is_stop_word(token: str) -> bool:
    """Return ``True`` when *token* is a stop word (case-insensitive)."""
    return token.lower() in STOP_WORDS
