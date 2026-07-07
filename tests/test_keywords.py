from nlp_insights.keywords import Keyword, extract_keywords


def test_extract_returns_keyword_objects(article):
    kws = extract_keywords(article, top_k=5)
    assert kws
    assert all(isinstance(k, Keyword) for k in kws)
    assert len(kws) <= 5


def test_keywords_exclude_stop_words(article):
    terms = {k.term for k in extract_keywords(article, top_k=10)}
    assert "the" not in terms
    assert "and" not in terms


def test_topical_terms_rank_highly(article):
    terms = [k.term for k in extract_keywords(article, top_k=8)]
    # Domain terms from the article should surface.
    assert any(t in terms for t in ("solar", "wind", "energy", "power"))


def test_scores_are_descending(article):
    scores = [k.score for k in extract_keywords(article, top_k=10)]
    assert scores == sorted(scores, reverse=True)


def test_min_length_filter():
    text = "AI is a big topic. AI models learn from data and data is king."
    terms = {k.term for k in extract_keywords(text, top_k=10, min_length=3)}
    assert "ai" not in terms  # too short
    assert "data" in terms


def test_empty_text_returns_empty():
    assert extract_keywords("   ") == []


def test_counts_are_positive(article):
    for kw in extract_keywords(article, top_k=5):
        assert kw.count >= 1
