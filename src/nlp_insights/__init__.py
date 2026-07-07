"""nlp-text-insights: a self-contained NLP text-analysis toolkit.

Public API
----------
The most common entry points are re-exported here for convenience::

    from nlp_insights import analyze_text, render_text

    report = analyze_text(open("article.txt").read())
    print(render_text(report))

Individual analyzers live in their own focused modules
(:mod:`~nlp_insights.sentiment`, :mod:`~nlp_insights.keywords`,
:mod:`~nlp_insights.summarizer`, :mod:`~nlp_insights.readability`,
:mod:`~nlp_insights.entities`) and can be used independently.
"""

from __future__ import annotations

from .analyzer import AnalysisReport, TextStatistics, analyze_text
from .entities import Entity, extract_entities
from .keywords import Keyword, extract_keywords
from .readability import ReadabilityScores, analyze_readability
from .report import render_json, render_text
from .sentiment import (
    NaiveBayesSentiment,
    SentimentResult,
    analyze_sentiment,
    default_model,
)
from .summarizer import summarize
from .tokenizer import normalize, sentences, tokenize

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AnalysisReport",
    "TextStatistics",
    "analyze_text",
    "Entity",
    "extract_entities",
    "Keyword",
    "extract_keywords",
    "ReadabilityScores",
    "analyze_readability",
    "render_json",
    "render_text",
    "NaiveBayesSentiment",
    "SentimentResult",
    "analyze_sentiment",
    "default_model",
    "summarize",
    "normalize",
    "sentences",
    "tokenize",
]
