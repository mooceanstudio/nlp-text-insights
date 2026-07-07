"""Regex-based entity extraction.

A pragmatic, dependency-free entity recognizer for the structured artifacts
that appear in real-world text: emails, URLs, phone numbers, money amounts,
dates, hashtags, mentions, and capitalized proper-noun phrases. Each match is
returned with its type, surface form, and character offsets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Pattern

# Ordered so that more specific patterns win when spans overlap.
_PATTERNS: List[tuple[str, Pattern[str]]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("url", re.compile(r"\bhttps?://[^\s<>()]+|\bwww\.[^\s<>()]+", re.IGNORECASE)),
    (
        "phone",
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?"
            r"\d{3}[\s.-]?\d{3,4}(?:[\s.-]?\d{2,4})?(?!\w)"
        ),
    ),
    ("money", re.compile(r"[$£€]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|bn|billion|million))?", re.IGNORECASE)),
    (
        "date",
        re.compile(
            r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
            r"|\d{4}-\d{2}-\d{2}"
            r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{0,4})\b",
            re.IGNORECASE,
        ),
    ),
    ("percent", re.compile(r"\b\d+(?:\.\d+)?\s?%")),
    ("hashtag", re.compile(r"(?<!\w)#[A-Za-z]\w+")),
    ("mention", re.compile(r"(?<!\w)@[A-Za-z]\w+")),
    (
        "proper_noun",
        re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b"),
    ),
]


@dataclass(frozen=True)
class Entity:
    """A single extracted entity."""

    type: str
    text: str
    start: int
    end: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "type": self.type,
            "text": self.text,
            "start": self.start,
            "end": self.end,
        }


def extract_entities(text: str) -> List[Entity]:
    """Extract entities from *text*, resolving overlaps by pattern priority.

    Earlier patterns in ``_PATTERNS`` take precedence: when two matches overlap,
    the higher-priority (more specific) one is kept. Results are returned sorted
    by start offset.
    """
    claimed: List[tuple[int, int]] = []
    found: List[Entity] = []

    for etype, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.start(), m.end()
            surface = m.group(0).strip()
            if not surface:
                continue
            # Trim trailing punctuation that regexes may greedily capture.
            while surface and surface[-1] in ".,;:!?)":
                surface = surface[:-1]
                end -= 1
            if not surface:
                continue
            if any(not (end <= s or start >= e) for s, e in claimed):
                continue
            claimed.append((start, end))
            found.append(Entity(type=etype, text=surface, start=start, end=end))

    return sorted(found, key=lambda e: e.start)


def group_by_type(entities: List[Entity]) -> Dict[str, List[str]]:
    """Group entity surface forms by type, preserving order and de-duplicating."""
    grouped: Dict[str, List[str]] = {}
    for ent in entities:
        bucket = grouped.setdefault(ent.type, [])
        if ent.text not in bucket:
            bucket.append(ent.text)
    return grouped
