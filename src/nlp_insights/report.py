"""Render an :class:`~nlp_insights.analyzer.AnalysisReport` as text or JSON."""

from __future__ import annotations

import json
from typing import List

from .analyzer import AnalysisReport

_BAR_WIDTH = 24


def _bar(fraction: float, width: int = _BAR_WIDTH) -> str:
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(fraction * width))
    return "#" * filled + "-" * (width - filled)


def _rule(char: str = "-", width: int = 60) -> str:
    return char * width


def render_text(report: AnalysisReport, title: str = "TEXT ANALYSIS REPORT") -> str:
    """Render a human-friendly, structured plain-text report."""
    lines: List[str] = []
    lines.append(_rule("="))
    lines.append(title.center(60))
    lines.append(_rule("="))

    # --- Statistics -----------------------------------------------------
    stats = report.statistics
    lines.append("")
    lines.append("STATISTICS")
    lines.append(_rule())
    lines.append(f"  Characters        : {stats.characters}")
    lines.append(f"  Words             : {stats.words}")
    lines.append(f"  Unique words      : {stats.unique_words}")
    lines.append(f"  Sentences         : {stats.sentences}")
    lines.append(f"  Lexical diversity : {stats.lexical_diversity:.2%}")

    # --- Sentiment ------------------------------------------------------
    sent = report.sentiment
    lines.append("")
    lines.append("SENTIMENT")
    lines.append(_rule())
    lines.append(f"  Label       : {sent.label.upper()}")
    lines.append(f"  Confidence  : {sent.confidence:.1%}")
    # Map polarity from [-1, 1] to a [0, 1] bar.
    lines.append(f"  Polarity    : {sent.polarity:+.3f}  [{_bar((sent.polarity + 1) / 2)}]")

    # --- Readability ----------------------------------------------------
    read = report.readability
    lines.append("")
    lines.append("READABILITY")
    lines.append(_rule())
    lines.append(f"  Flesch Reading Ease   : {read.flesch_reading_ease:.1f}")
    lines.append(f"  Flesch-Kincaid Grade  : {read.flesch_kincaid_grade:.1f}")
    lines.append(f"  Interpretation        : {read.grade_description}")
    lines.append(f"  Avg words/sentence    : {read.avg_words_per_sentence:.1f}")
    lines.append(f"  Avg syllables/word    : {read.avg_syllables_per_word:.2f}")

    # --- Keywords -------------------------------------------------------
    lines.append("")
    lines.append("TOP KEYWORDS")
    lines.append(_rule())
    if report.keywords:
        max_score = report.keywords[0].score or 1.0
        for i, kw in enumerate(report.keywords, 1):
            bar = _bar(kw.score / max_score, width=16)
            lines.append(
                f"  {i:>2}. {kw.term:<20} {kw.score:6.3f} [{bar}] (x{kw.count})"
            )
    else:
        lines.append("  (none)")

    # --- Entities -------------------------------------------------------
    lines.append("")
    lines.append("ENTITIES")
    lines.append(_rule())
    if report.entities_by_type:
        for etype, values in report.entities_by_type.items():
            joined = ", ".join(values[:8])
            if len(values) > 8:
                joined += f", ... (+{len(values) - 8} more)"
            lines.append(f"  {etype:<12}: {joined}")
    else:
        lines.append("  (none)")

    # --- Summary --------------------------------------------------------
    lines.append("")
    lines.append("EXTRACTIVE SUMMARY")
    lines.append(_rule())
    if report.summary:
        for sentence in report.summary:
            lines.append(f"  * {sentence}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append(_rule("="))
    return "\n".join(lines)


def render_json(report: AnalysisReport, indent: int = 2) -> str:
    """Render the report as a JSON string."""
    return json.dumps(report.as_dict(), indent=indent, ensure_ascii=False)
