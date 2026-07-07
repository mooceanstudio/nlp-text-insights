import json

from nlp_insights.analyzer import analyze_text
from nlp_insights.report import render_json, render_text


def test_full_report_shape(article):
    report = analyze_text(article, top_keywords=5, summary_sentences=2)
    assert report.statistics.words > 0
    assert report.statistics.sentences == 5
    assert len(report.keywords) <= 5
    assert len(report.summary) == 2
    assert report.sentiment.label in {"positive", "negative"}


def test_lexical_diversity_bounds(article):
    d = analyze_text(article).statistics.lexical_diversity
    assert 0.0 < d <= 1.0


def test_as_dict_is_json_serializable(article):
    report = analyze_text(article)
    payload = report.as_dict()
    text = json.dumps(payload)  # must not raise
    assert "sentiment" in json.loads(text)


def test_render_text_contains_sections(positive_review):
    out = render_text(analyze_text(positive_review))
    for section in (
        "STATISTICS",
        "SENTIMENT",
        "READABILITY",
        "TOP KEYWORDS",
        "ENTITIES",
        "EXTRACTIVE SUMMARY",
    ):
        assert section in out


def test_render_json_roundtrip(article):
    out = render_json(analyze_text(article))
    parsed = json.loads(out)
    assert "readability" in parsed
    assert "keywords" in parsed


def test_positive_review_detected(positive_review):
    assert analyze_text(positive_review).sentiment.label == "positive"


def test_entities_surface_in_report():
    text = "Contact sales@acme.com about the Acme Rocket priced at $500."
    report = analyze_text(text)
    assert "email" in report.entities_by_type
    assert "money" in report.entities_by_type
