"""TF-IDF keyword extraction.

A self-contained TF-IDF implementation that treats each *sentence* as a
document within the input text. Terms that are frequent in a few sentences but
rare across the whole document rise to the top, which surfaces topical
keywords rather than generic filler.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

from .tokenizer import remove_stop_words, sentences, tokenize


@dataclass(frozen=True)
class Keyword:
    """A ranked keyword and its aggregate TF-IDF weight."""

    term: str
    score: float
    count: int

    def as_dict(self) -> Dict[str, object]:
        return {"term": self.term, "score": round(self.score, 4), "count": self.count}


def _document_tokens(text: str, min_length: int) -> List[List[str]]:
    """Tokenize *text* into a list of per-sentence token lists."""
    docs: List[List[str]] = []
    for sent in sentences(text):
        toks = remove_stop_words(tokenize(sent))
        toks = [t for t in toks if len(t) >= min_length and not t.isdigit()]
        if toks:
            docs.append(toks)
    return docs


def extract_keywords(
    text: str, top_k: int = 10, min_length: int = 3
) -> List[Keyword]:
    """Return the *top_k* keywords ranked by summed TF-IDF weight.

    Parameters
    ----------
    text:
        Input document.
    top_k:
        Maximum number of keywords to return.
    min_length:
        Minimum token length to consider (filters out short noise tokens).
    """
    docs = _document_tokens(text, min_length)
    if not docs:
        return []

    n_docs = len(docs)

    # Document frequency: number of sentences each term appears in.
    doc_freq: Counter = Counter()
    for doc in docs:
        for term in set(doc):
            doc_freq[term] += 1

    # Smoothed inverse document frequency.
    idf: Dict[str, float] = {
        term: math.log((1 + n_docs) / (1 + df)) + 1.0
        for term, df in doc_freq.items()
    }

    # Aggregate TF-IDF across the document, plus a global raw count.
    tfidf: Counter = Counter()
    raw_count: Counter = Counter()
    for doc in docs:
        length = len(doc)
        counts = Counter(doc)
        for term, count in counts.items():
            tf = count / length
            tfidf[term] += tf * idf[term]
            raw_count[term] += count

    ranked = sorted(
        tfidf.items(),
        key=lambda kv: (-kv[1], -raw_count[kv[0]], kv[0]),
    )
    return [
        Keyword(term=term, score=score, count=raw_count[term])
        for term, score in ranked[:top_k]
    ]
