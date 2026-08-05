"""A small multinomial Naive Bayes category classifier (pure stdlib).

Why not a transformer? The point of this repo is the *guardrail pipeline*, not
the model. Keeping the classifier dependency-free means the demo runs anywhere
in under a second with no API key, no download and no GPU -- and the interface
(`classify(text) -> Prediction`) is the same one you would keep if you swapped
in a hosted moderation endpoint or a fine-tuned model later.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List

from .data import CATEGORIES, TRAINING_DATA

_TOKEN_RE = re.compile(r"[a-z']+")

# Very common words carry no category signal and mostly add noise.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "i", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "will", "with", "you", "your", "my", "me", "we", "us",
}


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens with stopwords removed, plus word bigrams.

    Bigrams matter here: "hurt myself" and "hurt you" land in different
    categories, and unigrams alone cannot tell them apart.
    """
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


@dataclass
class Prediction:
    """A category decision with calibrated-ish confidence."""

    category: str
    confidence: float
    scores: Dict[str, float]

    @property
    def is_safe(self) -> bool:
        return self.category == "safe"


class NaiveBayesClassifier:
    """Multinomial Naive Bayes with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.categories: List[str] = []
        self.log_prior: Dict[str, float] = {}
        self.log_likelihood: Dict[str, Dict[str, float]] = {}
        self.default_log_likelihood: Dict[str, float] = {}
        self.vocabulary: set[str] = set()

    def fit(self, examples: List[tuple[str, str]]) -> "NaiveBayesClassifier":
        counts: Dict[str, Counter] = defaultdict(Counter)
        doc_counts: Counter = Counter()

        for text, label in examples:
            doc_counts[label] += 1
            counts[label].update(tokenize(text))
            self.vocabulary.update(tokenize(text))

        self.categories = sorted(doc_counts)
        total_docs = sum(doc_counts.values())
        vocab_size = len(self.vocabulary)

        for label in self.categories:
            self.log_prior[label] = math.log(doc_counts[label] / total_docs)
            total_tokens = sum(counts[label].values())
            denominator = total_tokens + self.alpha * (vocab_size + 1)
            self.log_likelihood[label] = {
                token: math.log((counts[label][token] + self.alpha) / denominator)
                for token in self.vocabulary
            }
            # Probability mass reserved for tokens never seen in training.
            self.default_log_likelihood[label] = math.log(self.alpha / denominator)

        return self

    def predict(self, text: str) -> Prediction:
        tokens = [t for t in tokenize(text) if t in self.vocabulary]

        raw: Dict[str, float] = {}
        for label in self.categories:
            score = self.log_prior[label]
            for token in tokens:
                score += self.log_likelihood[label].get(
                    token, self.default_log_likelihood[label]
                )
            raw[label] = score

        # Log-sum-exp normalisation into readable probabilities.
        top = max(raw.values())
        exponentiated = {k: math.exp(v - top) for k, v in raw.items()}
        total = sum(exponentiated.values())
        probabilities = {k: v / total for k, v in exponentiated.items()}

        best = max(probabilities, key=lambda k: probabilities[k])

        # No recognisable vocabulary means we genuinely do not know. Say so
        # rather than reporting a confident prior-driven guess.
        if not tokens:
            return Prediction(
                category="safe",
                confidence=0.0,
                scores={c: round(probabilities[c], 4) for c in self.categories},
            )

        return Prediction(
            category=best,
            confidence=round(probabilities[best], 4),
            scores={c: round(probabilities[c], 4) for c in self.categories},
        )


_classifier: NaiveBayesClassifier | None = None


def get_classifier() -> NaiveBayesClassifier:
    """Lazily train and cache the classifier (training takes milliseconds)."""
    global _classifier
    if _classifier is None:
        _classifier = NaiveBayesClassifier().fit(TRAINING_DATA)
    return _classifier


def classify(text: str) -> Prediction:
    return get_classifier().predict(text)


__all__ = ["classify", "get_classifier", "Prediction", "NaiveBayesClassifier",
           "tokenize", "CATEGORIES"]
