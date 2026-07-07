"""Sentiment analysis via a from-scratch Multinomial Naive Bayes classifier.

No third-party ML dependencies: the model is a compact, well-understood
Multinomial Naive Bayes with Laplace smoothing, trained on the bundled
synthetic corpus (:mod:`nlp_insights.corpus`). A light negation transform
(``not good`` -> ``not_good``) lets the bag-of-words model capture simple
polarity flips.

The default model is trained lazily and cached, so importing the package is
cheap and the first prediction pays a small one-time cost.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import corpus
from .tokenizer import tokenize

_NEGATIONS = {"not", "no", "never", "nor", "cannot", "n't", "without"}
# Words that end the scope of a negation (clause boundaries).
_NEGATION_STOPPERS = {"but", "however", "although", "though", "yet"}


def _apply_negation(tokens: List[str]) -> List[str]:
    """Prefix tokens following a negator with ``not_`` until a clause break.

    Example: ``["not", "good"]`` -> ``["not", "not_good"]``.
    """
    out: List[str] = []
    negating = False
    for tok in tokens:
        if tok in _NEGATIONS or tok.endswith("n't"):
            negating = True
            out.append(tok)
            continue
        if tok in _NEGATION_STOPPERS:
            negating = False
            out.append(tok)
            continue
        out.append(f"not_{tok}" if negating else tok)
    return out


def featurize(text: str) -> List[str]:
    """Convert raw *text* into the token features used by the model."""
    return _apply_negation(tokenize(text))


@dataclass
class SentimentResult:
    """Outcome of a single sentiment prediction."""

    label: str
    #: Probability assigned to the winning label, in ``[0.5, 1.0]``.
    confidence: float
    #: Signed polarity score in ``[-1.0, 1.0]`` (positive minus negative prob).
    polarity: float
    scores: Dict[str, float]

    def as_dict(self) -> Dict[str, object]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "polarity": round(self.polarity, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
        }


@dataclass
class NaiveBayesSentiment:
    """Multinomial Naive Bayes sentiment classifier.

    Attributes are populated by :meth:`fit`. The model stores log-priors and
    smoothed log-likelihoods so :meth:`predict` is a simple, fast summation.
    """

    alpha: float = 1.0  # Laplace smoothing strength.
    classes: List[str] = field(default_factory=list)
    _log_prior: Dict[str, float] = field(default_factory=dict)
    _log_likelihood: Dict[str, Dict[str, float]] = field(default_factory=dict)
    _vocab: set = field(default_factory=set)
    _default_ll: Dict[str, float] = field(default_factory=dict)

    def fit(self, examples: List[Tuple[str, str]]) -> "NaiveBayesSentiment":
        """Train the model on ``(text, label)`` pairs."""
        if not examples:
            raise ValueError("Cannot train on an empty corpus")

        class_docs: Dict[str, int] = defaultdict(int)
        class_tokens: Dict[str, int] = defaultdict(int)
        word_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        vocab: set = set()

        for text, label in examples:
            class_docs[label] += 1
            for feat in featurize(text):
                vocab.add(feat)
                word_counts[label][feat] += 1
                class_tokens[label] += 1

        self.classes = sorted(class_docs)
        self._vocab = vocab
        total_docs = sum(class_docs.values())
        vocab_size = len(vocab)

        for label in self.classes:
            self._log_prior[label] = math.log(class_docs[label] / total_docs)
            denom = class_tokens[label] + self.alpha * vocab_size
            ll: Dict[str, float] = {}
            for word in vocab:
                count = word_counts[label].get(word, 0)
                ll[word] = math.log((count + self.alpha) / denom)
            self._log_likelihood[label] = ll
            # Log-likelihood for an unseen word under this class.
            self._default_ll[label] = math.log(self.alpha / denom)
        return self

    def predict(self, text: str) -> SentimentResult:
        """Predict sentiment for *text*.

        Returns a :class:`SentimentResult`. If the text contains no known
        vocabulary the classifier falls back to a neutral-leaning result driven
        purely by the class priors.
        """
        if not self.classes:
            raise RuntimeError("Model is not trained; call fit() first")

        feats = featurize(text)
        log_scores: Dict[str, float] = {}
        for label in self.classes:
            score = self._log_prior[label]
            ll = self._log_likelihood[label]
            default = self._default_ll[label]
            for feat in feats:
                if feat in self._vocab:
                    score += ll[feat]
                else:
                    score += default
            log_scores[label] = score

        probs = _softmax(log_scores)
        label = max(probs, key=probs.get)
        confidence = probs[label]
        pos = probs.get(corpus.POSITIVE, 0.0)
        neg = probs.get(corpus.NEGATIVE, 0.0)
        polarity = pos - neg
        return SentimentResult(
            label=label, confidence=confidence, polarity=polarity, scores=probs
        )


def _softmax(log_scores: Dict[str, float]) -> Dict[str, float]:
    """Numerically stable softmax over a mapping of log-scores."""
    max_log = max(log_scores.values())
    exps = {k: math.exp(v - max_log) for k, v in log_scores.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


_DEFAULT_MODEL: Optional[NaiveBayesSentiment] = None


def default_model() -> NaiveBayesSentiment:
    """Return the lazily-trained, cached default model."""
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = NaiveBayesSentiment().fit(corpus.labeled_examples())
    return _DEFAULT_MODEL


def analyze_sentiment(text: str) -> SentimentResult:
    """Convenience wrapper: predict sentiment using the default model."""
    return default_model().predict(text)
