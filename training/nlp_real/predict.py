"""
Title: Real Data NLP Intent Prediction With Rejection
Author: Victor Ibhafidon

Loads the portable .npz CLINC150 intent classifier artifact and
predicts an intent plus confidence for a text, with a confidence
threshold for out-of-scope and low-confidence rejection.
Prediction needs only numpy. No pickle is used.

The model was trained on real crowdsourced CLINC150 data
(Larson et al., 2019, CC BY 3.0), separate from the synthetic
template based model in training/nlp_intent/ and its artifact
models/nlp/intent_classifier.npz, which is unchanged.

Safety relation: CLINC150 has no robot safety intents. The
safety intents emergency_stop, danger_alert and check_safety
are not classes of this model and must keep working through
the existing deterministic path: the safety rules in
src/nlp/intent/classifier.py, the intent router in
src/intent_router/router.py (which latches the mobility
safety gate on emergency_stop), and the mobility safety gate
itself. Run that safety check first. This real data model is
a general assistant intent and rejection layer only. It must
never override a safety decision, and a rejected or
low-confidence result must lead to a clarification question or
no action, never to robot motion.

Usage:
    ../venv/bin/python -m training.nlp_real.predict "what is my balance"
"""

import argparse
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    REPO_ROOT / "models" / "nlp" /
    "clinc150_intent_classifier.npz")

# Matches scikit-learn TfidfVectorizer default token pattern.
TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")

OUT_OF_SCOPE_LABEL = "out_of_scope"

# Robot safety intents handled outside this model. Listed here
# only so callers and tests can assert they are not CLINC150
# classes and are never produced by this classifier.
SAFETY_INTENTS_NOT_IN_THIS_MODEL = (
    "emergency_stop", "danger_alert", "check_safety")


class RealIntentClassifier:
    """TF-IDF plus logistic regression inference, numpy only."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        data = np.load(Path(model_path), allow_pickle=False)
        self.vocabulary = [str(term) for term in data["vocabulary"]]
        self.term_index = {term: i for i, term in
                           enumerate(self.vocabulary)}
        self.idf = np.asarray(data["idf"], dtype=np.float64)
        self.coefficients = np.asarray(
            data["coefficients"], dtype=np.float64)
        self.intercept = np.asarray(data["intercept"],
                                    dtype=np.float64)
        self.classes = [str(label) for label in data["classes"]]
        self.ngram_max = int(np.asarray(data["ngram_max"]).item())
        self.sublinear_tf = bool(
            np.asarray(data["sublinear_tf"]).item())
        # Threshold chosen on the validation split only, stored
        # in the artifact by the training run.
        self.threshold = float(np.asarray(data["threshold"]).item())

    def _tfidf_sparse(self, text):
        """Return (indices, values) of the normalised TF-IDF row.

        Sparse form keeps prediction fast: a short utterance
        touches only a few of the vocabulary columns.
        """
        tokens = TOKEN_PATTERN.findall(text.lower())
        features = list(tokens)
        if self.ngram_max >= 2:
            features.extend(
                f"{tokens[i]} {tokens[i + 1]}"
                for i in range(len(tokens) - 1))
        counts = {}
        for feature in features:
            index = self.term_index.get(feature)
            if index is not None:
                counts[index] = counts.get(index, 0.0) + 1.0
        if not counts:
            return (np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.float64))
        indices = np.array(sorted(counts), dtype=np.int64)
        values = np.array([counts[int(i)] for i in indices],
                          dtype=np.float64)
        if self.sublinear_tf:
            values = 1.0 + np.log(values)
        values = values * self.idf[indices]
        norm = np.linalg.norm(values)
        if norm > 0:
            values = values / norm
        return indices, values

    def predict_proba_array(self, text):
        """Return class probabilities as a numpy array."""
        indices, values = self._tfidf_sparse(text)
        if len(indices):
            scores = (self.coefficients[:, indices] @ values
                      + self.intercept)
        else:
            scores = self.intercept.copy()
        scores = scores - scores.max()
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum()

    def predict_proba(self, text):
        """Return a dict of class label to probability."""
        probabilities = self.predict_proba_array(text)
        return {label: float(probabilities[i])
                for i, label in enumerate(self.classes)}

    def predict(self, text):
        """Return (intent, confidence), forced choice, no rejection."""
        probabilities = self.predict_proba_array(text)
        index = int(np.argmax(probabilities))
        return self.classes[index], float(probabilities[index])

    def predict_with_rejection(self, text, threshold=None):
        """Predict with out-of-scope and low-confidence rejection.

        Returns a dict with keys: intent (the accepted intent,
        or "out_of_scope" when rejected), predicted_intent (the
        forced choice top class), confidence, accepted,
        rejected, threshold, and top_k (three best classes).
        A result is rejected when confidence is below the
        threshold stored in the artifact, unless a threshold
        override is passed.
        """
        if threshold is None:
            threshold = self.threshold
        probabilities = self.predict_proba_array(text)
        order = np.argsort(-probabilities)
        best = int(order[0])
        confidence = float(probabilities[best])
        accepted = confidence >= threshold
        return {
            "intent": (self.classes[best] if accepted
                       else OUT_OF_SCOPE_LABEL),
            "predicted_intent": self.classes[best],
            "confidence": confidence,
            "accepted": bool(accepted),
            "rejected": bool(not accepted),
            "threshold": float(threshold),
            "top_k": [(self.classes[int(i)],
                       float(probabilities[int(i)]))
                      for i in order[:3]],
        }


def load_classifier(model_path=DEFAULT_MODEL_PATH):
    return RealIntentClassifier(model_path)


def predict_intent(text, model_path=DEFAULT_MODEL_PATH):
    return load_classifier(model_path).predict_with_rejection(text)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict intent for a text (real CLINC150 "
                    "trained model, with rejection).")
    parser.add_argument("text", nargs="+", help="Text to classify")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH),
                        help="Path to clinc150_intent_classifier.npz")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the artifact threshold")
    args = parser.parse_args(argv)
    result = load_classifier(args.model).predict_with_rejection(
        " ".join(args.text), threshold=args.threshold)
    print(f"{result['intent']} {result['confidence']:.4f} "
          f"accepted={result['accepted']} "
          f"threshold={result['threshold']:.4f} "
          f"top={result['predicted_intent']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
