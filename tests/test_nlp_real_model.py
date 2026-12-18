"""
Title: Real Data NLP Intent Model Tests
Author: Victor Ibhafidon

Tests for the saved CLINC150 real data intent classifier
artifact, including out-of-scope and low-confidence rejection.
The model was trained on real crowdsourced CLINC150 data
(Larson et al., 2019, CC BY 3.0), separate from the synthetic
template based model. See
models/nlp/clinc150_intent_classifier_model_card.md.

Safety note: emergency_stop, danger_alert and check_safety
are robot safety intents handled by the deterministic router
and safety path. They are not classes of this model, and a
test below asserts that.
"""

from pathlib import Path

import pytest

from training.nlp_real.predict import (
    OUT_OF_SCOPE_LABEL, SAFETY_INTENTS_NOT_IN_THIS_MODEL,
    RealIntentClassifier)

MODEL_PATH = (Path(__file__).resolve().parents[1] / "models" / "nlp" /
              "clinc150_intent_classifier.npz")


@pytest.fixture(scope="module")
def classifier():
    assert MODEL_PATH.exists(), (
        "Model artifact missing. Run: "
        "../venv/bin/python -m training.nlp_real.download then "
        "../venv/bin/python -m training.nlp_real.train")
    return RealIntentClassifier(MODEL_PATH)


@pytest.mark.parametrize("text,expected", [
    ("what is my account balance", "balance"),
    ("set an alarm for seven in the morning", "alarm"),
    ("what is the weather like today", "weather"),
    ("how do you say hello in spanish", "translate"),
    ("book a flight to denver", "book_flight"),
    ("play some jazz music", "play_music"),
    ("tell me a joke", "tell_joke"),
])
def test_predict_known_phrases(classifier, text, expected):
    result = classifier.predict_with_rejection(text)
    assert result["predicted_intent"] == expected, (
        f"{text!r} predicted {result['predicted_intent']} with "
        f"confidence {result['confidence']:.4f}, expected "
        f"{expected}")
    assert result["accepted"], (
        f"{text!r} was rejected at confidence "
        f"{result['confidence']:.4f}, threshold "
        f"{result['threshold']:.4f}")
    assert result["intent"] == expected
    assert 0.0 < result["confidence"] <= 1.0


def test_probabilities_sum_to_one(classifier):
    probabilities = classifier.predict_proba(
        "what is my account balance")
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert len(probabilities) == len(classifier.classes)
    assert len(classifier.classes) == 150


def test_out_of_scope_rejection(classifier):
    result = classifier.predict_with_rejection(
        "zqxjkv blorp fnord wibble quux")
    assert result["rejected"]
    assert not result["accepted"]
    assert result["intent"] == OUT_OF_SCOPE_LABEL
    assert result["confidence"] < result["threshold"]


def test_threshold_override(classifier):
    result = classifier.predict_with_rejection(
        "what is my account balance", threshold=0.999)
    assert result["rejected"]
    assert result["intent"] == OUT_OF_SCOPE_LABEL
    assert result["predicted_intent"] == "balance"


def test_safety_intents_are_not_classes(classifier):
    for intent in SAFETY_INTENTS_NOT_IN_THIS_MODEL:
        assert intent not in classifier.classes


def test_threshold_stored_in_artifact(classifier):
    assert 0.0 < classifier.threshold < 1.0
