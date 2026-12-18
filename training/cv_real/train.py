"""
Title: Train Real-Data Person Window Classifier
Author: Victor Ibhafidon

Trains and evaluates a binary person-window classifier (person
versus no_person window, 64x128) on real images: a deterministic
subset of the Open Images Dataset validation split, one cropped
window per image (see dataset.py). See download_dataset.py for the
source, licence and selection rule, and dataset_manifest.json for the
exact images, authors and checksums.

This is the real-data counterpart to training/cv_safety, which uses
synthetic procedural images only. The artifacts are separate:
models/vision/person_window_real_classifier.npz here, versus
models/vision/safety_scene_classifier.npz for the synthetic baseline.
Neither overwrites the other, and their metrics are not comparable
because the data are different.

Pipeline:
    1. Stratified 60/20/20 train, validation and held-out test split,
       seed 42. The test split is never trained on.
    2. Augmentation on the training split only: horizontal flip,
       shifts of 4 pixels horizontally and 6 vertically, and
       brightness scaled by 0.8 and 1.2. Eight rows per window.
    3. HOG (pooled over block-row bands) plus spatial colour
       histogram features, following the phase 1 approach.
    4. Logistic regression (scikit-learn). Regularisation strength
       (alpha, the inverse of the older C parameter) is chosen on the
       validation split only, by validation log loss, a proper
       scoring rule that rewards calibrated probabilities as well as
       ranking. Weak regularisation overfits badly at this feature
       count and sample size, which validation log loss exposes.
    5. Decision threshold chosen on the validation split only: among
       thresholds from 0.05 to 0.95 in steps of 0.01 that reach
       validation person recall of at least 0.85, pick the one with
       the highest validation balanced accuracy. If none reaches 0.85
       recall, pick the threshold with the highest validation person
       recall, breaking ties by balanced accuracy. This favours not
       missing a person, which is the safety-relevant error.
    6. Evaluate once on the held-out test split at the chosen
       threshold, and also report threshold 0.5 for reference:
       accuracy, balanced accuracy, macro and weighted precision,
       recall and F1, per-class metrics, confusion matrix, ROC AUC,
       calibration (expected calibration error and reliability bins),
       person recall, false negative rate, false alarm rate, failure
       analysis, and single-image inference latency and FPS measured
       through the saved portable artifact.
    7. Save the portable .npz artifact (numpy plus OpenCV needed at
       prediction time, no pickle), an artifact checksum manifest,
       the model card, and the metrics report as JSON and Markdown.

Acceptance thresholds were set before the first test evaluation and
are recorded in ACCEPTANCE_THRESHOLDS below. They are reported as
pass or fail against the held-out test metrics, whatever the outcome.

Honest limitations: window classification on a few hundred diverse web
photographs with hand-crafted features is a baseline. On its own it
does not localise people in a frame, does not judge whether a person
is in the robot path, and Open Images photographs are not robot
camera imagery. It must not be the sole basis for movement
decisions. An earlier whole-image formulation of this task was
abandoned after validation balanced accuracy stayed near chance,
because the median person box covers only a small fraction of an
Open Images frame; the window formulation is the learnable,
detector-relevant version.

Reproduce, from the repository root:
    ../venv/bin/python -m training.cv_real.download_dataset
    ../venv/bin/python -m training.cv_real.train
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from .dataset import DEFAULT_SEED, class_counts, load_splits
    from .predict import (
        CLASSES,
        PersonPresenceClassifier,
        extract_feature_matrix,
        feature_config,
    )
except ImportError:  # Running as a plain script rather than a module.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from training.cv_real.dataset import (  # type: ignore[no-redef]
        DEFAULT_SEED,
        class_counts,
        load_splits,
    )
    from training.cv_real.predict import (  # type: ignore[no-redef]
        CLASSES,
        PersonPresenceClassifier,
        extract_feature_matrix,
        feature_config,
    )

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "models" / "vision" / "person_window_real_classifier.npz"
MODEL_MANIFEST_PATH = (
    REPO_ROOT / "models" / "vision" / "person_window_real_classifier_manifest.json"
)
MODEL_CARD_PATH = (
    REPO_ROOT / "models" / "vision" / "person_window_real_classifier_model_card.md"
)
METRICS_JSON_PATH = REPO_ROOT / "evaluation" / "results" / "cv_real_metrics.json"
METRICS_MD_PATH = REPO_ROOT / "evaluation" / "results" / "cv_real_metrics.md"
REPRODUCE_COMMANDS = [
    "../venv/bin/python -m training.cv_real.download_dataset",
    "../venv/bin/python -m training.cv_real.train",
]
ALPHA_CANDIDATES = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
PERSON_INDEX = CLASSES.index("person")
# Set before the first held-out test evaluation. Reported pass or fail.
ACCEPTANCE_THRESHOLDS = {
    "balanced_accuracy_min": 0.65,
    "person_recall_min": 0.75,
    "roc_auc_min": 0.70,
    "expected_calibration_error_max": 0.15,
    "mean_latency_ms_max": 50.0,
}
VAL_RECALL_TARGET = 0.85


def person_probabilities(model: LogisticRegression, features: np.ndarray) -> np.ndarray:
    """Person-class probability column from a fitted logistic regression."""
    probabilities = model.predict_proba(features)
    column = list(model.classes_).index(PERSON_INDEX)
    return probabilities[:, column]


def evaluate(
    y_true: np.ndarray, person_prob: np.ndarray, threshold: float
) -> Dict[str, object]:
    """Full metric set at one decision threshold."""
    y_pred = np.where(person_prob >= threshold, PERSON_INDEX, 1 - PERSON_INDEX)
    labels = list(range(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {
        CLASSES[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in labels
    }
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    # Rows are true class in CLASSES order: no_person first, person second.
    tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
    fn, tp = int(matrix[1, 0]), int(matrix[1, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": list(CLASSES),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "person_recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "false_negative_rate": float(fn / (tp + fn)) if (tp + fn) else 0.0,
        "false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
    }


def calibration(y_true: np.ndarray, person_prob: np.ndarray) -> Dict[str, object]:
    """Expected calibration error and reliability bins for person prob."""
    bins: List[Dict[str, object]] = []
    ece = 0.0
    n = len(y_true)
    for index in range(10):
        low, high = index / 10.0, (index + 1) / 10.0
        if index == 9:
            mask = (person_prob >= low) & (person_prob <= high)
        else:
            mask = (person_prob >= low) & (person_prob < high)
        count = int(mask.sum())
        if count:
            mean_prob = float(person_prob[mask].mean())
            fraction_person = float((y_true[mask] == PERSON_INDEX).mean())
            ece += (count / n) * abs(mean_prob - fraction_person)
        else:
            mean_prob = None
            fraction_person = None
        bins.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "mean_predicted_person_probability": mean_prob,
                "observed_person_fraction": fraction_person,
            }
        )
    return {"expected_calibration_error": float(ece), "reliability_bins": bins}


def choose_threshold(
    y_val: np.ndarray, val_person_prob: np.ndarray
) -> Tuple[float, Dict[str, object]]:
    """Validation-only threshold choice favouring person recall.

    Among thresholds reaching validation person recall of at least
    VAL_RECALL_TARGET, pick highest balanced accuracy. If none reach
    it, pick highest recall, ties broken by balanced accuracy.
    """
    candidates = []
    for step in range(5, 96):
        threshold = step / 100.0
        metrics = evaluate(y_val, val_person_prob, threshold)
        candidates.append(
            {
                "threshold": threshold,
                "person_recall": metrics["person_recall"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "false_alarm_rate": metrics["false_alarm_rate"],
            }
        )
    reaching = [c for c in candidates if c["person_recall"] >= VAL_RECALL_TARGET]
    if reaching:
        best = max(reaching, key=lambda c: (c["balanced_accuracy"], -c["threshold"]))
        rule = (
            f"Highest validation balanced accuracy among thresholds with "
            f"validation person recall at least {VAL_RECALL_TARGET}."
        )
    else:
        best = max(
            candidates, key=lambda c: (c["person_recall"], c["balanced_accuracy"])
        )
        rule = (
            f"No threshold reached validation person recall {VAL_RECALL_TARGET}; "
            "picked highest validation person recall, ties by balanced accuracy."
        )
    return float(best["threshold"]), {"rule": rule, "chosen": best}


def failure_analysis(
    entries: List[Dict[str, object]],
    images: np.ndarray,
    y_true: np.ndarray,
    person_prob: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    """Counts and characteristics of test errors. No images are saved."""
    y_pred = np.where(person_prob >= threshold, PERSON_INDEX, 1 - PERSON_INDEX)
    groups = {
        "false_negatives": (y_true == PERSON_INDEX) & (y_pred != PERSON_INDEX),
        "false_positives": (y_true != PERSON_INDEX) & (y_pred == PERSON_INDEX),
        "correct": y_true == y_pred,
    }
    brightness = images.astype(np.float64).mean(axis=(1, 2, 3))
    aspect = np.array(
        [float(e["width"]) / float(e["height"]) for e in entries], dtype=np.float64
    )
    megapixels = np.array(
        [float(e["width"]) * float(e["height"]) / 1e6 for e in entries],
        dtype=np.float64,
    )
    analysis: Dict[str, object] = {}
    for name, mask in groups.items():
        count = int(mask.sum())
        entry: Dict[str, object] = {"count": count}
        if count:
            entry["mean_person_probability"] = float(person_prob[mask].mean())
            entry["median_person_probability"] = float(np.median(person_prob[mask]))
            entry["mean_brightness_0_255"] = float(brightness[mask].mean())
            entry["mean_aspect_ratio_width_over_height"] = float(aspect[mask].mean())
            entry["mean_megapixels"] = float(megapixels[mask].mean())
            entry["image_ids"] = [
                str(entries[i]["image_id"]) for i in np.where(mask)[0]
            ] if name != "correct" else []
        analysis[name] = entry
    return analysis


def measure_latency(
    classifier: PersonPresenceClassifier, images: np.ndarray
) -> Dict[str, float]:
    """Single-image latency through the saved artifact, warm-up excluded."""
    for image in images[:5]:
        classifier.predict(image)
    times_ms = []
    for image in images:
        start = time.perf_counter()
        classifier.predict(image)
        times_ms.append((time.perf_counter() - start) * 1000.0)
    times = np.array(times_ms)
    mean_ms = float(times.mean())
    return {
        "mean_ms_per_image": mean_ms,
        "median_ms_per_image": float(np.median(times)),
        "p95_ms_per_image": float(np.percentile(times, 95)),
        "fps_at_mean_latency": float(1000.0 / mean_ms) if mean_ms else 0.0,
        "images_measured": int(len(images)),
    }


def acceptance(metrics: Dict[str, object], latency: Dict[str, float]) -> Dict[str, object]:
    """Pass or fail against the pre-registered acceptance thresholds."""
    checks = {
        "balanced_accuracy": (
            float(metrics["balanced_accuracy"]),
            ACCEPTANCE_THRESHOLDS["balanced_accuracy_min"],
            ">=",
        ),
        "person_recall": (
            float(metrics["person_recall"]),
            ACCEPTANCE_THRESHOLDS["person_recall_min"],
            ">=",
        ),
        "roc_auc": (
            float(metrics["roc_auc"]),
            ACCEPTANCE_THRESHOLDS["roc_auc_min"],
            ">=",
        ),
        "expected_calibration_error": (
            float(metrics["calibration"]["expected_calibration_error"]),  # type: ignore[index]
            ACCEPTANCE_THRESHOLDS["expected_calibration_error_max"],
            "<=",
        ),
        "mean_latency_ms": (
            float(latency["mean_ms_per_image"]),
            ACCEPTANCE_THRESHOLDS["mean_latency_ms_max"],
            "<=",
        ),
    }
    result: Dict[str, object] = {}
    for name, (value, limit, operator) in checks.items():
        passed = value >= limit if operator == ">=" else value <= limit
        result[name] = {
            "value": value,
            "threshold": f"{operator} {limit}",
            "pass": bool(passed),
        }
    result["all_pass"] = all(bool(v["pass"]) for v in result.values())  # type: ignore[union-attr]
    return result


def fmt(value: float) -> str:
    """Four decimal places for report tables."""
    return f"{value:.4f}"


def write_reports(report: Dict[str, object]) -> None:
    """Write metrics JSON and Markdown plus the model card."""
    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    test = report["test_metrics_at_chosen_threshold"]  # type: ignore[assignment]
    test_half = report["test_metrics_at_threshold_0_5"]  # type: ignore[assignment]
    latency = report["latency"]  # type: ignore[assignment]
    accept = report["acceptance"]  # type: ignore[assignment]
    failures = report["failure_analysis"]  # type: ignore[assignment]
    splits = report["splits"]  # type: ignore[assignment]

    lines = [
        "# CV Real-Data Person Window Metrics",
        "",
        "Real images only: Open Images Dataset validation split subset,",
        "person window versus no_person window (64x128, one crop per",
        "image). Separate from the synthetic baseline in",
        "`evaluation/results/cv_safety_metrics.md`; the numbers are not",
        "comparable because the data are different.",
        "",
        "## Data",
        "",
        f"- Source: {report['dataset']['source']}",  # type: ignore[index]
        f"- Licence: {report['dataset']['licence']}",  # type: ignore[index]
        f"- Images: {report['dataset']['total_images']} "  # type: ignore[index]
        f"({report['dataset']['images_per_class']} per class), seed {report['seed']}.",  # type: ignore[index]
        f"- Split (stratified 60/20/20): train {splits['train']['total']} "  # type: ignore[index]
        f"{splits['train']['class_counts']}, validation {splits['val']['total']} "  # type: ignore[index]
        f"{splits['val']['class_counts']}, held-out test {splits['test']['total']} "  # type: ignore[index]
        f"{splits['test']['class_counts']}.",  # type: ignore[index]
        "- Held-out test was never trained on. Regularisation and the",
        "  decision threshold were chosen on validation only.",
        f"- Chosen alpha: {report['chosen_alpha']} (C equivalent "
        f"{report['chosen_c_equivalent']:.4f}). Chosen threshold: "  # type: ignore[index]
        f"{report['chosen_threshold']} (validation rule in train.py).",  # type: ignore[index]
        "",
        "## Held-out test metrics at the chosen threshold",
        "",
        f"- Accuracy: {fmt(test['accuracy'])}",
        f"- Balanced accuracy: {fmt(test['balanced_accuracy'])}",
        f"- Macro precision / recall / F1: {fmt(test['macro_precision'])} / "
        f"{fmt(test['macro_recall'])} / {fmt(test['macro_f1'])}",
        f"- Weighted precision / recall / F1: {fmt(test['weighted_precision'])} / "
        f"{fmt(test['weighted_recall'])} / {fmt(test['weighted_f1'])}",
        f"- ROC AUC: {fmt(test['roc_auc'])}",
        f"- Person recall: {fmt(test['person_recall'])}",
        f"- False negative rate (missed person): {fmt(test['false_negative_rate'])}",
        f"- False alarm rate (no_person called person): {fmt(test['false_alarm_rate'])}",
        f"- Expected calibration error: "
        f"{fmt(test['calibration']['expected_calibration_error'])}",
        f"- Latency: mean {latency['mean_ms_per_image']:.3f} ms per image "
        f"({latency['fps_at_mean_latency']:.1f} FPS), median "
        f"{latency['median_ms_per_image']:.3f} ms, p95 "
        f"{latency['p95_ms_per_image']:.3f} ms, measured through the saved "
        f"artifact on {latency['images_measured']} test images.",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for label in CLASSES:
        row = test["per_class"][label]
        lines.append(
            f"| {label} | {fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"{fmt(row['f1'])} | {row['support']} |"
        )
    matrix = test["confusion_matrix"]
    lines += [
        "",
        "Confusion matrix, rows true, columns predicted, order "
        f"{list(CLASSES)}:",
        "",
        f"- no_person: {matrix[0]}",
        f"- person: {matrix[1]}",
        "",
        "## Held-out test metrics at threshold 0.5 (reference)",
        "",
        f"- Accuracy: {fmt(test_half['accuracy'])}, balanced accuracy: "
        f"{fmt(test_half['balanced_accuracy'])}, person recall: "
        f"{fmt(test_half['person_recall'])}, false alarm rate: "
        f"{fmt(test_half['false_alarm_rate'])}.",
        "",
        "## Acceptance thresholds (set before first test evaluation)",
        "",
        "| Check | Value | Threshold | Result |",
        "|---|---|---|---|",
    ]
    for name, check in accept.items():
        if name == "all_pass":
            continue
        lines.append(
            f"| {name} | {fmt(check['value'])} | {check['threshold']} | "
            f"{'PASS' if check['pass'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"All acceptance checks pass: {accept['all_pass']}.",
        "",
        "## Failure analysis (held-out test, chosen threshold)",
        "",
        f"- False negatives (person missed): {failures['false_negatives']['count']}.",
        f"- False positives (false alarm): {failures['false_positives']['count']}.",
        f"- Correct: {failures['correct']['count']}.",
    ]
    for name in ("false_negatives", "false_positives", "correct"):
        group = failures[name]
        if group["count"]:
            lines.append(
                f"- {name}: mean person probability "
                f"{fmt(group['mean_person_probability'])}, mean brightness "
                f"{group['mean_brightness_0_255']:.1f} of 255, mean aspect "
                f"ratio {group['mean_aspect_ratio_width_over_height']:.2f}, "
                f"mean size {group['mean_megapixels']:.2f} megapixels."
            )
    lines += [
        "- Failure image IDs are listed in cv_real_metrics.json. No dataset",
        "  images are committed; see dataset_manifest.json for source URLs,",
        "  authors and licences.",
        "",
        "## Reproduce",
        "",
        "From the repository root:",
        "",
        "```",
        *REPRODUCE_COMMANDS,
        "```",
        "",
    ]
    METRICS_MD_PATH.write_text("\n".join(lines), encoding="utf-8")

    card = [
        "# Person Window Real-Data Classifier Model Card",
        "",
        "## Model",
        "",
        "- Artifact: `models/vision/person_window_real_classifier.npz`",
        f"- Artifact SHA256: `{report['artifact']['sha256']}`",  # type: ignore[index]
        "- Type: logistic regression over HOG plus spatial colour histogram",
        f"  features ({report['feature_count']} features), saved as a portable",  # type: ignore[index]
        "  .npz file. Prediction needs only numpy and OpenCV, no pickle.",
        "- Classes: no_person, person. Input: one three channel BGR",
        "  window (resized to 64 wide by 128 high). Output: label plus",
        "  person probability,",
        "  with per-class probabilities from `training/cv_real/predict.py`.",
        f"- Decision threshold: {report['chosen_threshold']}, chosen on the",  # type: ignore[index]
        "  validation split to favour person recall. Callers can apply",
        "  their own threshold to the person probability instead.",
        "- Author: Victor Ibhafidon.",
        "",
        "## Intended use",
        "",
        "A real-data perception baseline for the humanoid robot mobility",
        "pipeline: does this candidate window contain a person. It is",
        "the window classifier a sliding-window or proposal-based",
        "detector would call. It is",
        "the real-image counterpart to the synthetic safety scene",
        "classifier in `training/cv_safety`, and the two artifacts and",
        "metric reports are kept separate.",
        "",
        "It is intended for development and simulation only. On its own",
        "it does not localise the person in a frame or judge whether",
        "they are in the robot path,",
        "and its output must not be the sole basis for movement decisions.",
        "",
        "## Training data",
        "",
        "- Real photographs from the Open Images Dataset validation split,",
        "  subset selected deterministically (seed 42) by",
        "  `training/cv_real/download_dataset.py`. Exact images, authors,",
        "  licences and checksums are in",
        "  `training/cv_real/dataset_manifest.json`. Images are not",
        "  committed to the repository.",
        "- Annotations: CC BY 4.0, Google LLC. Images: listed as CC BY 2.0",
        "  in the official metadata, kept only when the licence field is",
        "  exactly that licence, with author attribution in the manifest.",
        f"- {report['dataset']['total_images']} images, "  # type: ignore[index]
        f"{report['dataset']['images_per_class']} per class. Stratified",  # type: ignore[index]
        f"  60/20/20 split by image: train {splits['train']['total']}, validation",  # type: ignore[index]
        f"  {splits['val']['total']}, held-out test {splits['test']['total']}.",  # type: ignore[index]
        "  Augmentation (flip, shifts, brightness) on training only.",
        "- Labels are human-verified. Person windows crop the largest",
        "  usable Person box (height at least 0.30 of image height, area",
        "  at least 0.03, not a group box, not a depiction). No_person",
        "  windows crop deterministically from images where Person was",
        "  verified absent and no person-related label (Man, Woman, Boy,",
        "  Girl, Human face, Human body, other Human parts) is present.",
        "",
        "## Metrics",
        "",
        "Held-out test split, from the training run that produced this",
        "card. Full detail in `evaluation/results/cv_real_metrics.md` and",
        "`evaluation/results/cv_real_metrics.json`.",
        "",
        f"- Accuracy: {fmt(test['accuracy'])}",
        f"- Balanced accuracy: {fmt(test['balanced_accuracy'])}",
        f"- Macro F1: {fmt(test['macro_f1'])}",
        f"- ROC AUC: {fmt(test['roc_auc'])}",
        f"- Person recall: {fmt(test['person_recall'])} "
        f"(false negative rate {fmt(test['false_negative_rate'])})",
        f"- False alarm rate: {fmt(test['false_alarm_rate'])}",
        f"- Expected calibration error: "
        f"{fmt(test['calibration']['expected_calibration_error'])}",
        f"- Mean single-image latency on the training machine: "
        f"{latency['mean_ms_per_image']:.3f} ms per image "
        f"({latency['fps_at_mean_latency']:.1f} FPS), feature extraction",
        "  included, measured through the saved artifact.",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for label in CLASSES:
        row = test["per_class"][label]
        card.append(
            f"| {label} | {fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"{fmt(row['f1'])} | {row['support']} |"
        )
    card += [
        "",
        "## Limitations",
        "",
        f"- Window classification with hand-crafted features on "
        f"{report['dataset']['total_images']} ",
        "  diverse web photographs, one window per image. Small people,",
        "  occluded people, people at the frame edge and unusual",
        "  viewpoints will be missed, and scanning a full frame needs a",
        "  proposal or sliding-window stage that is not built here.",
        "- Open Images photographs are not robot camera imagery. Indoor",
        "  robot viewpoints, motion blur, low light and the robot own",
        "  camera geometry are not represented.",
        "- No frame-level localisation or path judgement yet. A detector",
        "  with non-maximum suppression and path geometry is the right",
        "  next step, with this classifier as its window baseline.",
        "- Acceptance thresholds and pass or fail are in the metrics",
        "  report. A pass is a baseline bar, not a safety certification.",
        "",
    ]
    MODEL_CARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CARD_PATH.write_text("\n".join(card), encoding="utf-8")


def main() -> None:
    """Train, evaluate on held-out test, save artifact and reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    loaded = load_splits(seed=args.seed)
    manifest = loaded["manifest"]["manifest"]  # type: ignore[index]
    train, val, test = loaded["train"], loaded["val"], loaded["test"]
    print(
        "Splits: "
        + ", ".join(
            f"{name} {len(split['labels'])} {split['class_counts']}"
            for name, split in (("train", train), ("val", val), ("test", test))
        )
    )

    # Augmentation on training windows only: flip, shifts, brightness.
    def shifted(images: np.ndarray, dx: int, dy: int) -> np.ndarray:
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return np.stack(
            [
                cv2.warpAffine(
                    image, matrix, (64, 128), borderMode=cv2.BORDER_REFLECT
                )
                for image in images
            ]
        )

    def brightness(images: np.ndarray, factor: float) -> np.ndarray:
        return np.clip(images.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    base = train["images"]
    parts = [
        base,
        base[:, :, ::-1, :],
        shifted(base, -4, 0),
        shifted(base, 4, 0),
        shifted(base, 0, -6),
        shifted(base, 0, 6),
        brightness(base, 0.8),
        brightness(base, 1.2),
    ]
    train_images = np.concatenate(parts)
    train_labels = np.tile(train["labels"], len(parts))

    print("Extracting features...")
    x_train = extract_feature_matrix(train_images)
    x_val = extract_feature_matrix(val["images"])
    x_test = extract_feature_matrix(test["images"])
    print(f"Feature count: {x_train.shape[1]}")

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)

    best = None
    for alpha_value in ALPHA_CANDIDATES:
        model = LogisticRegression(alpha=alpha_value, max_iter=2000, solver="lbfgs")
        model.fit(x_train_scaled, train_labels)
        val_prob = person_probabilities(model, x_val_scaled)
        val_metrics = evaluate(val["labels"], val_prob, 0.5)
        val_log_loss = float(log_loss(val["labels"], val_prob))
        print(
            f"alpha={alpha_value}: val log loss = {val_log_loss:.4f}, "
            f"val balanced accuracy at 0.5 = "
            f"{val_metrics['balanced_accuracy']:.4f}, val person recall = "
            f"{val_metrics['person_recall']:.4f}"
        )
        if best is None or val_log_loss < best[0]:
            best = (val_log_loss, alpha_value, model, val_prob)
    _, chosen_alpha, model, val_prob = best
    print(f"Chosen alpha: {chosen_alpha}")

    threshold, threshold_detail = choose_threshold(val["labels"], val_prob)
    print(f"Chosen threshold from validation: {threshold}")
    val_metrics_chosen = evaluate(val["labels"], val_prob, threshold)

    # Single held-out test evaluation.
    test_prob = person_probabilities(model, x_test_scaled)
    test_metrics = evaluate(test["labels"], test_prob, threshold)
    test_metrics["roc_auc"] = float(
        roc_auc_score((test["labels"] == PERSON_INDEX).astype(int), test_prob)
    )
    test_metrics["calibration"] = calibration(test["labels"], test_prob)
    test_metrics_half = evaluate(test["labels"], test_prob, 0.5)
    test_metrics_half["roc_auc"] = test_metrics["roc_auc"]
    test_metrics_half["calibration"] = test_metrics["calibration"]
    failures = failure_analysis(
        test["entries"], test["images"], test["labels"], test_prob, threshold
    )

    # Save portable artifact. Binary logistic regression in sklearn has
    # one coefficient row; expand to one row per class so prediction is
    # a plain softmax, matching the phase 1 artifact shape.
    if model.coef_.shape[0] == 1:
        coef = np.vstack([-model.coef_[0] / 2.0, model.coef_[0] / 2.0])
        intercept = np.array([-model.intercept_[0] / 2.0, model.intercept_[0] / 2.0])
        # sklearn binary coef points at classes_[1]; confirm that is person.
        if int(model.classes_[1]) != PERSON_INDEX:
            coef = coef[::-1]
            intercept = intercept[::-1]
    else:
        coef = model.coef_
        intercept = model.intercept_
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_PATH,
        coef=coef,
        intercept=intercept,
        classes=np.array(list(CLASSES)),
        feature_mean=scaler.mean_,
        feature_scale=scale,
        decision_threshold=np.array(threshold),
        feature_config_json=np.array(json.dumps(feature_config())),
    )
    artifact_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    MODEL_MANIFEST_PATH.write_text(
        json.dumps(
            {
                "artifact": "models/vision/person_window_real_classifier.npz",
                "sha256": artifact_sha256,
                "bytes": MODEL_PATH.stat().st_size,
                "classes": list(CLASSES),
                "decision_threshold": threshold,
                "trained_by": "training/cv_real/train.py",
                "dataset_manifest": "training/cv_real/dataset_manifest.json",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Verify the artifact reproduces the test probabilities, then time it.
    classifier = PersonPresenceClassifier(MODEL_PATH)
    artifact_probs = np.array(
        [classifier.person_probability(image) for image in test["images"]]
    )
    max_prob_diff = float(np.abs(artifact_probs - test_prob).max())
    print(f"Artifact probability check, max abs diff: {max_prob_diff:.2e}")
    if max_prob_diff > 1e-6:
        raise RuntimeError("Saved artifact does not reproduce test probabilities.")
    latency = measure_latency(classifier, test["images"])
    accept = acceptance(test_metrics, latency)

    report: Dict[str, object] = {
        "model": "person window, real data, HOG plus colour histogram logistic regression",
        "artifact": {
            "path": "models/vision/person_window_real_classifier.npz",
            "sha256": artifact_sha256,
            "bytes": MODEL_PATH.stat().st_size,
        },
        "dataset": {
            "name": "Open Images Dataset, validation split, person-window subset",
            "source": "https://storage.googleapis.com/openimages/web/index.html",
            "licence": (
                "Annotations CC BY 4.0 (Google LLC). Images listed as "
                "CC BY 2.0 in official metadata, kept only with that exact "
                "licence field, author attribution in dataset_manifest.json."
            ),
            "total_images": len(manifest["images"]),
            "images_per_class": manifest["images_per_class"],
            "eligible_counts": manifest["eligible_counts"],
            "total_download_bytes": manifest["total_download_bytes"],
            "annotation_files": manifest["annotation_files"],
        },
        "seed": args.seed,
        "splits": {
            name: {
                "total": int(len(split["labels"])),
                "class_counts": split["class_counts"],
                "image_ids": split["image_ids"],
            }
            for name, split in (("train", train), ("val", val), ("test", test))
        },
        "train_augmentation": "flip, shifts (-4/+4 px horizontal, -6/+6 px vertical), brightness 0.8 and 1.2; training split only, 8 rows per window",
        "feature_count": int(x_train.shape[1]),
        "feature_config": feature_config(),
        "chosen_alpha": chosen_alpha,
        "chosen_c_equivalent": 1.0 / chosen_alpha,
        "alpha_candidates": list(ALPHA_CANDIDATES),
        "chosen_threshold": threshold,
        "threshold_selection": threshold_detail,
        "validation_metrics_at_chosen_threshold": val_metrics_chosen,
        "test_metrics_at_chosen_threshold": test_metrics,
        "test_metrics_at_threshold_0_5": test_metrics_half,
        "failure_analysis": failures,
        "latency": latency,
        "acceptance_thresholds_set_before_test": ACCEPTANCE_THRESHOLDS,
        "acceptance": accept,
        "artifact_probability_max_abs_diff": max_prob_diff,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "reproduce_commands": REPRODUCE_COMMANDS,
    }
    write_reports(report)
    print(json.dumps(
        {
            "test_accuracy": test_metrics["accuracy"],
            "test_balanced_accuracy": test_metrics["balanced_accuracy"],
            "test_person_recall": test_metrics["person_recall"],
            "test_false_alarm_rate": test_metrics["false_alarm_rate"],
            "test_roc_auc": test_metrics["roc_auc"],
            "ece": test_metrics["calibration"]["expected_calibration_error"],
            "latency_mean_ms": latency["mean_ms_per_image"],
            "acceptance_all_pass": accept["all_pass"],
        },
        indent=2,
    ))
    print(f"Saved artifact: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_JSON_PATH} and {METRICS_MD_PATH}")
    print(f"Saved model card: {MODEL_CARD_PATH}")
    try:
        from mlops.experiments.tracker import log_training_run
        log_training_run(
            "cv_person_real", report,
            "open-images-person-window-seed42-v1", args.seed,
            "models/vision/person_window_real_classifier.npz",
            params={"chosen_threshold": threshold})
    except Exception as exc:
        print(f"WARNING: MLOps logging unavailable: {exc}")


if __name__ == "__main__":
    main()
