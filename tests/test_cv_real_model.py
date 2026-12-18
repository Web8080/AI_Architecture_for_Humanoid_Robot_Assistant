"""
Title: Test CV Real-Data Person Window Model
Author: Victor Ibhafidon

Tests for the real-data person-window classifier artifact
(models/vision/person_window_real_classifier.npz), trained on an
Open Images subset by training/cv_real/train.py.

Probe images are generated locally (blank, noise, gradient and a
drawn person-like silhouette), so the tests need no dataset download
and commit no dataset images. They check that the artifact loads,
that probabilities are valid, that the stored threshold drives the
label, and that the artifact matches its SHA256 checksum manifest.
They do not measure accuracy on real photographs; that is the
held-out test evaluation in evaluation/results/cv_real_metrics.md.
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.cv_real.predict import (
    CLASSES,
    DEFAULT_MODEL_PATH,
    PersonPresenceClassifier,
    predict_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = (
    REPO_ROOT / "models" / "vision" / "person_window_real_classifier_manifest.json"
)


@pytest.fixture(scope="module")
def classifier() -> PersonPresenceClassifier:
    assert DEFAULT_MODEL_PATH.is_file(), (
        "Model artifact missing. Train it first with: "
        "../venv/bin/python -m training.cv_real.download_dataset then "
        "../venv/bin/python -m training.cv_real.train"
    )
    return PersonPresenceClassifier(DEFAULT_MODEL_PATH)


def probe_images() -> dict:
    """Small generated probe images, no dataset images involved."""
    rng = np.random.RandomState(7)
    blank = np.full((128, 128, 3), 128, dtype=np.uint8)
    noise = rng.randint(0, 256, size=(128, 128, 3)).astype(np.uint8)
    gradient = np.tile(
        np.linspace(0, 255, 128, dtype=np.uint8)[None, :, None], (128, 1, 3)
    ).copy()
    silhouette = np.full((160, 120, 3), 200, dtype=np.uint8)
    cv2.circle(silhouette, (60, 35), 16, (40, 40, 40), -1)
    cv2.rectangle(silhouette, (45, 52), (75, 110), (40, 40, 40), -1)
    cv2.line(silhouette, (52, 110), (46, 150), (40, 40, 40), 8)
    cv2.line(silhouette, (68, 110), (74, 150), (40, 40, 40), 8)
    return {
        "blank": blank,
        "noise": noise,
        "gradient": gradient,
        "silhouette": silhouette,
    }


def test_artifact_checksum_manifest_matches() -> None:
    assert MANIFEST_PATH.is_file(), "Artifact checksum manifest missing."
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual = hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()
    assert actual == manifest["sha256"]
    assert DEFAULT_MODEL_PATH.stat().st_size == manifest["bytes"]
    assert manifest["classes"] == list(CLASSES)


def test_classes_and_threshold(classifier: PersonPresenceClassifier) -> None:
    assert tuple(classifier.classes) == CLASSES
    assert 0.0 < classifier.threshold < 1.0


@pytest.mark.parametrize("name", ["blank", "noise", "gradient", "silhouette"])
def test_probe_probabilities_are_valid(
    classifier: PersonPresenceClassifier, name: str
) -> None:
    image = probe_images()[name]
    probabilities = classifier.predict_proba(image)
    assert set(probabilities) == set(CLASSES)
    assert all(0.0 <= value <= 1.0 for value in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    label, person_probability = classifier.predict(image)
    assert label in CLASSES
    assert person_probability == pytest.approx(probabilities["person"])
    expected = "person" if person_probability >= classifier.threshold else "no_person"
    assert label == expected


def test_predict_is_deterministic(classifier: PersonPresenceClassifier) -> None:
    image = probe_images()["silhouette"]
    first = classifier.predict(image)
    second = classifier.predict(image)
    assert first == second


def test_predict_image_helper_on_written_png(tmp_path: Path) -> None:
    image = probe_images()["gradient"]
    path = tmp_path / "probe.png"
    assert cv2.imwrite(str(path), image)
    loaded = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert loaded is not None
    label, person_probability = predict_image(loaded, DEFAULT_MODEL_PATH)
    assert label in CLASSES
    assert 0.0 <= person_probability <= 1.0


def test_greyscale_and_odd_size_inputs(classifier: PersonPresenceClassifier) -> None:
    grey = np.full((64, 48), 90, dtype=np.uint8)
    label, person_probability = classifier.predict(grey)
    assert label in CLASSES
    assert 0.0 <= person_probability <= 1.0
