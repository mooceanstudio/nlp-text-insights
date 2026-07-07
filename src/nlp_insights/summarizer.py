"""Extractive summarization via sentence scoring.

Each sentence is scored by the summed TF-IDF weight of its content words,
normalized by sentence length so long sentences are not unfairly favoured. A
small positional bonus rewards the opening sentences, which in most prose carry
the thesis. The top-ranked sentences are returned in their original order to
preserve narrative flow.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

from .tokenizer import remove_stop_words, sentences, tokenize


@dataclass(frozen=True)
class ScoredSentence:
    """A sentence with its computed salience score and original position."""

    index: int
    text: str
    score: float


def _score_sentences(sents: List[str]) -> List[ScoredSentence]:
    tokenized = [remove_stop_words(tokenize(s)) for s in sents]
    n_docs = len(sents)

    doc_freq: Counter = Counter()
    for toks in tokenized:
        for term in set(toks):
            doc_freq[term] += 1

    idf: Dict[str, float] = {
        term: math.log((1 + n_docs) / (1 + df)) + 1.0
        for term, df in doc_freq.items()
    }

    scored: List[ScoredSentence] = []
    for idx, (sent, toks) in enumerate(zip(sents, tokenized)):
        if not toks:
            scored.append(ScoredSentence(idx, sent, 0.0))
            continue
        counts = Counter(toks)
        weight = sum((c / len(toks)) * idf[t] for t, c in counts.items())
        # Positional bonus: gently decays over the first several sentences.
        position_bonus = 1.0 + (0.15 if idx == 0 else 0.05 if idx < 3 else 0.0)
        scored.append(ScoredSentence(idx, sent, weight * position_bonus))
    return scored


def summarize(text: str, max_sentences: int = 3, ratio: float | None = None) -> List[str]:
    """Return an extractive summary of *text*.

    Parameters
    ----------
    text:
        Input document.
    max_sentences:
        Hard cap on the number of summary sentences.
    ratio:
        Optional fraction (0-1) of the source sentences to keep. When given, the
        summary length is ``min(max_sentences, ceil(ratio * n_sentences))``.
    """
    sents = sentences(text)
    if not sents:
        return []
    if len(sents) <= max_sentences and ratio is None:
        return sents

    target = max_sentences
    if ratio is not None:
        target = min(max_sentences, max(1, math.ceil(ratio * len(sents))))
    target = min(target, len(sents))

    scored = _score_sentences(sents)
    top = sorted(scored, key=lambda s: (-s.score, s.index))[:target]
    # Restore original document order for readability.
    top_sorted = sorted(top, key=lambda s: s.index)
    return [s.text for s in top_sorted]


def summarize_scored(text: str, max_sentences: int = 3) -> List[ScoredSentence]:
    """Like :func:`summarize` but return the scored sentence objects."""
    sents = sentences(text)
    if not sents:
        return []
    scored = _score_sentences(sents)
    top = sorted(scored, key=lambda s: (-s.score, s.index))[: min(max_sentences, len(sents))]
    return sorted(top, key=lambda s: s.index)
