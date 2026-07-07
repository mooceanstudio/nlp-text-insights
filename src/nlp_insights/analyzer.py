"""High-level orchestration: run every analyzer and assemble one report."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

from .entities import Entity, extract_entities, group_by_type
from .keywords import Keyword, extract_keywords
from .readability import ReadabilityScores, analyze_readability
from .sentiment import SentimentResult, analyze_sentiment
from .summarizer import summarize
from .tokenizer import sentences, tokenize


@dataclass
class TextStatistics:
    """Basic descriptive statistics for a document."""

    characters: int
    words: int
    unique_words: int
    sentences: int
    lexical_diversity: float

    def as_dict(self) -> Dict[str, object]:
        return {
            "characters": self.characters,
            "words": self.words,
            "unique_words": self.unique_words,
            "sentences": self.sentences,
            "lexical_diversity": round(self.lexical_diversity, 4),
        }


@dataclass
class AnalysisReport:
    """Aggregated results of a full document analysis."""

    statistics: TextStatistics
    sentiment: SentimentResult
    keywords: List[Keyword]
    summary: List[str]
    readability: ReadabilityScores
    entities: List[Entity]
    entities_by_type: Dict[str, List[str]] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "statistics": self.statistics.as_dict(),
            "sentiment": self.sentiment.as_dict(),
            "keywords": [k.as_dict() for k in self.keywords],
            "summary": list(self.summary),
            "readability": self.readability.as_dict(),
            "entities": [e.as_dict() for e in self.entities],
            "entities_by_type": self.entities_by_type,
        }


def _statistics(text: str) -> TextStatistics:
    words = tokenize(text)
    counts = Counter(words)
    n_words = len(words)
    n_unique = len(counts)
    diversity = (n_unique / n_words) if n_words else 0.0
    return TextStatistics(
        characters=len(text),
        words=n_words,
        unique_words=n_unique,
        sentences=len(sentences(text)),
        lexical_diversity=diversity,
    )


def analyze_text(
    text: str,
    *,
    top_keywords: int = 10,
    summary_sentences: int = 3,
) -> AnalysisReport:
    """Run the full analysis pipeline on *text* and return an
    :class:`AnalysisReport`.
    """
    entities = extract_entities(text)
    return AnalysisReport(
        statistics=_statistics(text),
        sentiment=analyze_sentiment(text),
        keywords=extract_keywords(text, top_k=top_keywords),
        summary=summarize(text, max_sentences=summary_sentences),
        readability=analyze_readability(text),
        entities=entities,
        entities_by_type=group_by_type(entities),
    )
