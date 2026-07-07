"""Readability metrics.

Implements syllable estimation plus the two classic Flesch formulas:

* **Flesch Reading Ease** — higher is easier (0-100+ scale).
* **Flesch-Kincaid Grade Level** — approximate U.S. school grade.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict

from .tokenizer import sentences, tokenize

_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")


def count_syllables(word: str) -> int:
    """Estimate the number of syllables in an English *word*.

    A heuristic vowel-group counter with common corrections (silent trailing
    ``e``, ``le`` endings). Not perfect, but stable and good enough for
    aggregate readability scoring.
    """
    word = word.lower().strip()
    word = re.sub(r"[^a-z]", "", word)
    if not word:
        return 0

    groups = _VOWEL_GROUP_RE.findall(word)
    count = len(groups)

    # Silent trailing "e" (but keep words like "the" and "-le" endings).
    if word.endswith("e") and not word.endswith("le") and count > 1:
        count -= 1
    # Ensure a floor of one syllable per pronounceable word.
    return max(count, 1)


@dataclass(frozen=True)
class ReadabilityScores:
    """Container for computed readability statistics."""

    flesch_reading_ease: float
    flesch_kincaid_grade: float
    words: int
    sentences: int
    syllables: int
    avg_words_per_sentence: float
    avg_syllables_per_word: float
    grade_description: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "flesch_reading_ease": round(self.flesch_reading_ease, 2),
            "flesch_kincaid_grade": round(self.flesch_kincaid_grade, 2),
            "words": self.words,
            "sentences": self.sentences,
            "syllables": self.syllables,
            "avg_words_per_sentence": round(self.avg_words_per_sentence, 2),
            "avg_syllables_per_word": round(self.avg_syllables_per_word, 2),
            "grade_description": self.grade_description,
        }


def _describe(ease: float) -> str:
    thresholds = [
        (90, "Very easy (5th grade)"),
        (80, "Easy (6th grade)"),
        (70, "Fairly easy (7th grade)"),
        (60, "Standard (8th-9th grade)"),
        (50, "Fairly difficult (10th-12th grade)"),
        (30, "Difficult (college)"),
        (float("-inf"), "Very difficult (college graduate)"),
    ]
    for floor, label in thresholds:
        if ease >= floor:
            return label
    return "Unknown"


def analyze_readability(text: str) -> ReadabilityScores:
    """Compute readability metrics for *text*.

    Empty or word-less input yields a well-defined zero result rather than a
    division error.
    """
    sents = sentences(text)
    words = tokenize(text)
    n_sentences = max(len(sents), 1) if sents else 0
    n_words = len(words)

    if n_words == 0 or n_sentences == 0:
        return ReadabilityScores(
            flesch_reading_ease=0.0,
            flesch_kincaid_grade=0.0,
            words=0,
            sentences=0,
            syllables=0,
            avg_words_per_sentence=0.0,
            avg_syllables_per_word=0.0,
            grade_description="No measurable text",
        )

    n_syllables = sum(count_syllables(w) for w in words)
    wps = n_words / n_sentences
    spw = n_syllables / n_words

    ease = 206.835 - (1.015 * wps) - (84.6 * spw)
    grade = (0.39 * wps) + (11.8 * spw) - 15.59

    return ReadabilityScores(
        flesch_reading_ease=ease,
        flesch_kincaid_grade=grade,
        words=n_words,
        sentences=n_sentences,
        syllables=n_syllables,
        avg_words_per_sentence=wps,
        avg_syllables_per_word=spw,
        grade_description=_describe(ease),
    )
