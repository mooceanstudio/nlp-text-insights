from nlp_insights.summarizer import summarize, summarize_scored


def test_summary_length_capped(article):
    summary = summarize(article, max_sentences=2)
    assert len(summary) == 2


def test_summary_preserves_source_order(article):
    from nlp_insights.tokenizer import sentences

    all_sents = sentences(article)
    summary = summarize(article, max_sentences=3)
    positions = [all_sents.index(s) for s in summary]
    assert positions == sorted(positions)


def test_short_text_returned_whole():
    text = "One sentence only."
    assert summarize(text, max_sentences=3) == ["One sentence only."]


def test_summary_sentences_are_from_source(article):
    from nlp_insights.tokenizer import sentences

    source = set(sentences(article))
    for s in summarize(article, max_sentences=3):
        assert s in source


def test_ratio_controls_length(article):
    # 5 source sentences; ratio 0.4 -> ceil(2) = 2 sentences.
    summary = summarize(article, max_sentences=5, ratio=0.4)
    assert len(summary) == 2


def test_empty_text():
    assert summarize("   ") == []


def test_summarize_scored_returns_scores(article):
    scored = summarize_scored(article, max_sentences=2)
    assert len(scored) == 2
    assert all(s.score >= 0 for s in scored)
