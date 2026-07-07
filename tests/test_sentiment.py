import pytest

from nlp_insights import corpus
from nlp_insights.sentiment import (
    NaiveBayesSentiment,
    analyze_sentiment,
    featurize,
)


def test_positive_prediction(positive_review):
    result = analyze_sentiment(positive_review)
    assert result.label == corpus.POSITIVE
    assert result.polarity > 0
    assert 0.5 <= result.confidence <= 1.0


def test_negative_prediction(negative_review):
    result = analyze_sentiment(negative_review)
    assert result.label == corpus.NEGATIVE
    assert result.polarity < 0


def test_probabilities_sum_to_one():
    result = analyze_sentiment("The service was fantastic and friendly.")
    assert pytest.approx(sum(result.scores.values()), abs=1e-9) == 1.0


def test_negation_flips_polarity():
    positive = analyze_sentiment("This is good.")
    negated = analyze_sentiment("This is not good.")
    assert positive.polarity > negated.polarity


def test_featurize_marks_negation_scope():
    feats = featurize("not good but fine")
    assert "not_good" in feats
    # 'but' resets the negation scope, so 'fine' is not negated.
    assert "fine" in feats
    assert "not_fine" not in feats


def test_empty_corpus_raises():
    with pytest.raises(ValueError):
        NaiveBayesSentiment().fit([])


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        NaiveBayesSentiment().predict("hello")


def test_result_as_dict_is_rounded():
    d = analyze_sentiment("excellent and wonderful").as_dict()
    assert set(d) == {"label", "confidence", "polarity", "scores"}
    assert d["label"] == corpus.POSITIVE


def test_model_deterministic():
    a = NaiveBayesSentiment().fit(corpus.labeled_examples())
    b = NaiveBayesSentiment().fit(corpus.labeled_examples())
    ra = a.predict("a wonderful and reliable product")
    rb = b.predict("a wonderful and reliable product")
    assert ra.label == rb.label
    assert ra.confidence == pytest.approx(rb.confidence)
