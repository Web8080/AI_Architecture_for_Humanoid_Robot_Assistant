"""
Title: NLP Intent Model Tests
Author: Victor Ibhafidon

Tests for the saved synthetic trained intent classifier artifact.
The model was trained on synthetic template based data, see
models/nlp/intent_classifier_model_card.md for limitations.
"""

from pathlib import Path

import pytest

from training.nlp_intent.predict import IntentClassifier

MODEL_PATH = (Path(__file__).resolve().parents[1] / "models" / "nlp" /
              "intent_classifier.npz")


@pytest.fixture(scope="module")
def classifier():
    assert MODEL_PATH.exists(), (
        "Model artifact missing. Run: "
        "../venv/bin/python -m training.nlp_intent.train")
    return IntentClassifier(MODEL_PATH)


@pytest.mark.parametrize("text,expected", [
    ("emergency stop now", "emergency_stop"),
    ("stop immediately this is an emergency", "emergency_stop"),
    ("danger there is smoke in the kitchen", "danger_alert"),
    ("watch out there is broken glass", "danger_alert"),
    ("check if the kitchen is safe", "check_safety"),
    ("please check safety in the hallway", "check_safety"),
    ("be careful in the kitchen", "caution_warning"),
    ("hello robot good morning", "greeting"),
    ("goodbye robot see you later", "farewell"),
    ("go to the kitchen", "navigate_to"),
    ("walk to the bedroom please", "navigate_to"),
    ("turn on the lights in the bedroom", "control_lights"),
    ("turn off the lights please", "control_lights"),
    ("pick up the cup from the table", "object_grasp"),
    ("bring me the book", "object_transfer"),
    ("fetch the keys from the hallway", "object_fetch_from_location"),
    ("tell me a joke", "tell_joke"),
    ("set a reminder for 7 am", "set_reminder"),
    ("play some jazz music", "control_music"),
    ("how many chairs are there", "visual_count_objects"),
    ("where is my phone", "visual_locate_object"),
    ("what can you do", "ask_capabilities"),
    ("follow me", "follow_person"),
    ("come here please", "navigate_to_user"),
])
def test_predict_known_phrases(classifier, text, expected):
    intent, confidence = classifier.predict(text)
    assert intent == expected, (
        f"{text!r} predicted {intent} with confidence "
        f"{confidence:.4f}, expected {expected}")
    assert 0.0 < confidence <= 1.0


def test_probabilities_sum_to_one(classifier):
    probabilities = classifier.predict_proba("go to the kitchen")
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert len(probabilities) == len(classifier.classes)


def test_safety_intents_are_classes(classifier):
    for intent in ("emergency_stop", "danger_alert", "check_safety"):
        assert intent in classifier.classes
