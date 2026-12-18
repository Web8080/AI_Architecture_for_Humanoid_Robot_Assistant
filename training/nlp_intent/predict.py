"""
Title: NLP Intent Prediction (NumPy Only)
Author: Victor Ibhafidon

Loads the portable .npz intent classifier artifact and predicts an
intent plus confidence for a text. Prediction needs only numpy.
No pickle is used. The model was trained on synthetic template
based data, see the model card for limitations.

Usage:
    ../venv/bin/python -m training.nlp_intent.predict "go to the kitchen"
"""

import argparse
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    REPO_ROOT / "models" / "nlp" / "intent_classifier.npz")

# Matches scikit-learn TfidfVectorizer default token pattern.
TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


class IntentClassifier:
    """TF-IDF plus logistic regression inference with numpy only."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        data = np.load(Path(model_path), allow_pickle=False)
        self.vocabulary = [str(term) for term in data["vocabulary"]]
        self.term_index = {term: i for i, term in
                           enumerate(self.vocabulary)}
        self.idf = np.asarray(data["idf"], dtype=np.float64)
        self.coefficients = np.asarray(
            data["coefficients"], dtype=np.float64)
        self.intercept = np.asarray(data["intercept"], dtype=np.float64)
        self.classes = [str(label) for label in data["classes"]]
        if "ngram_max" in data:
            self.ngram_max = int(np.asarray(data["ngram_max"]).item())
        else:
            self.ngram_max = 2

    def _tfidf(self, text):
        tokens = TOKEN_PATTERN.findall(text.lower())
        features = list(tokens)
        if self.ngram_max >= 2:
            features.extend(
                f"{tokens[i]} {tokens[i + 1]}"
                for i in range(len(tokens) - 1))
        vector = np.zeros(len(self.vocabulary), dtype=np.float64)
        for feature in features:
            index = self.term_index.get(feature)
            if index is not None:
                vector[index] += 1.0
        vector = vector * self.idf
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def predict_proba(self, text):
        """Return a dict of class label to probability."""
        scores = self.coefficients @ self._tfidf(text) + self.intercept
        scores = scores - scores.max()
        exp_scores = np.exp(scores)
        probabilities = exp_scores / exp_scores.sum()
        return {label: float(probabilities[i])
                for i, label in enumerate(self.classes)}

    def predict(self, text):
        """Return (intent, confidence) for one text."""
        probabilities = self.predict_proba(text)
        intent = max(probabilities, key=probabilities.get)
        return intent, probabilities[intent]


def load_classifier(model_path=DEFAULT_MODEL_PATH):
    return IntentClassifier(model_path)


def predict_intent(text, model_path=DEFAULT_MODEL_PATH):
    return load_classifier(model_path).predict(text)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict intent for a text (synthetic trained model).")
    parser.add_argument("text", nargs="+", help="Text to classify")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH),
                        help="Path to intent_classifier.npz")
    args = parser.parse_args(argv)
    intent, confidence = predict_intent(" ".join(args.text), args.model)
    print(f"{intent} {confidence:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
