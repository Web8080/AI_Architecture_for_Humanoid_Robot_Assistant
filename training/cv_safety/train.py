"""
Title: Train CV Safety Scene Classifier
Author: Victor Ibhafidon

Trains and evaluates the mobility safety scene classifier baseline.

Pipeline:
    1. Generate the synthetic procedural dataset (seed 42, 400 images
       per class, 128x128). The data is synthetic, there is no real
       camera imagery in this pipeline.
    2. Stratified 60/20/20 train, validation and held-out test split.
    3. HOG plus spatial colour histogram features.
    4. Logistic regression (scikit-learn), regularisation strength chosen
       on the validation split only.
    5. Evaluate once on the held-out test split: accuracy, macro F1,
       per-class precision, recall, F1 and support, confusion matrix,
       and single-image inference latency and FPS measured on this machine
       through the saved portable artifact.
    6. Save the portable .npz artifact (numpy plus OpenCV needed at
       prediction time, no pickle), the model card, and the metrics
       report as JSON and Markdown.

Honest limitations: this is a baseline on synthetic data only. It is not
a replacement for YOLO or real perception, and it must be retrained and
validated on real labelled robot camera data before any deployment. The
real-data path is training/finetune_yolov11.py.

Reproduce, from the repository root:
    ../venv/bin/python -m training.cv_safety.train
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler

try:
    from .dataset import (
        CLASSES,
        DEFAULT_IMAGES_PER_CLASS,
        DEFAULT_SEED,
        IMAGE_SIZE,
        class_counts,
        generate_dataset,
        stratified_split,
    )
    from .predict import SafetySceneClassifier, extract_feature_matrix, feature_config
except ImportError:  # Running as a plain script rather than a module.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from training.cv_safety.dataset import (  # type: ignore[no-redef]
        CLASSES,
        DEFAULT_IMAGES_PER_CLASS,
        DEFAULT_SEED,
        IMAGE_SIZE,
        class_counts,
        generate_dataset,
        stratified_split,
    )
    from training.cv_safety.predict import (  # type: ignore[no-redef]
        SafetySceneClassifier,
        extract_feature_matrix,
        feature_config,
    )

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "models" / "vision" / "safety_scene_classifier.npz"
MODEL_CARD_PATH = (
    REPO_ROOT / "models" / "vision" / "safety_scene_classifier_model_card.md"
)
METRICS_JSON_PATH = REPO_ROOT / "evaluation" / "results" / "cv_safety_metrics.json"
METRICS_MD_PATH = REPO_ROOT / "evaluation" / "results" / "cv_safety_metrics.md"
REPRODUCE_COMMAND = "../venv/bin/python -m training.cv_safety.train"
C_CANDIDATES = (0.05, 0.2, 1.0, 5.0)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Accuracy, macro F1, per-class scores and confusion matrix."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CLASSES), average=None, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(CLASSES)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(CLASSES)
        ).tolist(),
        "confusion_matrix_labels": list(CLASSES),
    }


def measure_latency(
    classifier: SafetySceneClassifier, images: np.ndarray
) -> Dict[str, float]:
    """Single-image latency through the saved artifact, feature extraction
    included, measured on this machine after a short warm-up."""
    for image in images[:20]:
        classifier.predict(image)
    per_image_ms: List[float] = []
    for image in images:
        start = time.perf_counter()
        classifier.predict(image)
        per_image_ms.append((time.perf_counter() - start) * 1000.0)
    values = np.array(per_image_ms)
    mean_ms = float(values.mean())
    return {
        "mean_ms_per_image": mean_ms,
        "median_ms_per_image": float(np.median(values)),
        "p95_ms_per_image": float(np.percentile(values, 95)),
        "fps": float(1000.0 / mean_ms),
        "images_measured": int(len(values)),
    }


def save_artifact(
    model: LogisticRegression, scaler: StandardScaler, path: Path
) -> None:
    """Save coefficients and feature config as a portable .npz artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    np.savez(
        path,
        coef=model.coef_.astype(np.float64),
        intercept=model.intercept_.astype(np.float64),
        classes=np.array([str(c) for c in model.classes_]),
        feature_mean=scaler.mean_.astype(np.float64),
        feature_scale=scale.astype(np.float64),
        feature_config_json=np.array(json.dumps(feature_config())),
    )


def _per_class_table(per_class: Dict[str, Dict[str, float]]) -> str:
    lines = [
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for label in CLASSES:
        row = per_class[label]
        lines.append(
            f"| {label} | {row['precision']:.4f} | {row['recall']:.4f} "
            f"| {row['f1']:.4f} | {int(row['support'])} |"
        )
    return "\n".join(lines)


def _confusion_table(matrix: List[List[int]]) -> str:
    header = "| True \\ Predicted | " + " | ".join(CLASSES) + " |"
    divider = "|" + "---|" * (len(CLASSES) + 1)
    lines = [header, divider]
    for label, row in zip(CLASSES, matrix):
        lines.append(f"| {label} | " + " | ".join(str(int(v)) for v in row) + " |")
    return "\n".join(lines)


LIMITATIONS = """- Baseline trained and evaluated on synthetic procedural images only.
  The metrics describe performance on held-out synthetic scenes from the
  same generator, not on real robot camera footage.
- Not a replacement for YOLO or real perception. It classifies a whole
  scene into one of four labels, it does not detect, localise or track
  objects, and it has no notion of distance or depth.
- Must be retrained and validated on real labelled robot camera data
  before any deployment, including checks under real lighting, occlusion,
  motion blur and camera viewpoints.
- The real-data path is `training/finetune_yolov11.py`, which fine-tunes
  YOLOv11 on robot-specific labelled data.
- Synthetic scenes are simplified drawings. Real people, obstacles and
  hazards vary far more than the generator covers, so expect a large
  domain gap until real data is used."""


def write_metrics_markdown(metrics: Dict[str, object], path: Path) -> None:
    dataset = metrics["dataset"]  # type: ignore[assignment]
    splits = metrics["splits"]  # type: ignore[assignment]
    test = metrics["test_metrics"]  # type: ignore[assignment]
    validation = metrics["validation_metrics"]  # type: ignore[assignment]
    latency = metrics["latency"]  # type: ignore[assignment]
    split_lines = "\n".join(
        f"- {name}: {splits[name]['total']} images, "
        + ", ".join(
            f"{label} {splits[name]['per_class'][label]}" for label in CLASSES
        )
        for name in ("train", "validation", "test")
    )
    text = f"""# CV Safety Scene Classifier Metrics

Generated by `training/cv_safety/train.py` from an actual training run.
Every number below comes from that run.

## Dataset

- Synthetic data only. Procedurally generated scenes drawn with numpy and
  OpenCV, no real camera images.
- Classes: {", ".join(CLASSES)}.
- Image size: {dataset['image_size']}x{dataset['image_size']}, three channel BGR.
- Images per class: {dataset['images_per_class']}.
- Total images: {dataset['total_images']}.
- Seed: {dataset['seed']} (fixed, generation and split are deterministic).
- Scenes: wall and floor background with gradient and noise, a path
  corridor, distractor shapes outside the corridor in every class, and a
  person, crate obstacle, hazard (flame blob or warning triangle) or an
  empty corridor inside the corridor. Position, scale, colours, lighting,
  noise and blur are randomised, with overlapping colour ranges across
  classes so shape and position matter.

## Splits

Stratified 60/20/20 train, validation and held-out test split. The test
split is held out and used once for the final evaluation. The validation
split is used only to choose the logistic regression regularisation
strength.

{split_lines}

## Model

- Features: HOG plus spatial colour histograms,
  {metrics['model']['feature_dimension']} features per image. HOG backend
  used: {metrics['model']['feature_config']['hog_backend']}
  (cv2.HOGDescriptor where the installed OpenCV provides it, otherwise a
  numpy implementation with the same geometry, as OpenCV 5 removed
  cv2.HOGDescriptor).
- Classifier: logistic regression (scikit-learn), C = {metrics['model']['C']}
  chosen on validation macro F1 from {list(C_CANDIDATES)}.
- Artifact: `models/vision/safety_scene_classifier.npz` (coefficients,
  intercept, classes, feature standardisation and feature config).
  Prediction needs only numpy and OpenCV, no pickle.

## Validation results

- Accuracy: {validation['accuracy']:.4f}
- Macro F1: {validation['macro_f1']:.4f}

## Held-out test results

- Accuracy: {test['accuracy']:.4f}
- Macro F1: {test['macro_f1']:.4f}

{_per_class_table(test['per_class'])}

Confusion matrix, rows are true labels, columns are predicted labels:

{_confusion_table(test['confusion_matrix'])}

## Inference latency

Measured on this machine ({metrics['environment']['platform']},
Python {metrics['environment']['python']}), single image at a time
through the saved artifact, feature extraction included, over
{latency['images_measured']} test images after warm-up.

- Mean latency: {latency['mean_ms_per_image']:.3f} ms per image
- Median latency: {latency['median_ms_per_image']:.3f} ms per image
- 95th percentile latency: {latency['p95_ms_per_image']:.3f} ms per image
- Throughput: {latency['fps']:.1f} FPS

## Reproduce

From the repository root:

```bash
{REPRODUCE_COMMAND}
```

## Limitations

{LIMITATIONS}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_model_card(metrics: Dict[str, object], path: Path) -> None:
    dataset = metrics["dataset"]  # type: ignore[assignment]
    splits = metrics["splits"]  # type: ignore[assignment]
    test = metrics["test_metrics"]  # type: ignore[assignment]
    latency = metrics["latency"]  # type: ignore[assignment]
    text = f"""# Safety Scene Classifier Model Card

## Model

- Artifact: `models/vision/safety_scene_classifier.npz`
- Type: logistic regression over HOG plus spatial colour histogram
  features ({metrics['model']['feature_dimension']} features), saved as a
  portable .npz file. Prediction needs only numpy and OpenCV, no pickle.
- Classes: {", ".join(CLASSES)}.
- Input: one {IMAGE_SIZE}x{IMAGE_SIZE} three channel BGR image (other
  sizes are resized). Output: label plus confidence, with a probability
  per class available from `training/cv_safety/predict.py`.
- Author: Victor Ibhafidon.

## Intended use

A baseline scene safety classifier for the humanoid robot mobility
pipeline. It provides a simple perception signal of the kind the Mobility
Safety Gate in `src/safety/mobility_gate.py` consumes, for example whether
a person is in the path, so the training, evaluation and prediction loop
can be exercised end to end on CPU.

It is intended for development and simulation only. It is not intended
for deployment on a real robot, and its output must not be the sole basis
for movement decisions.

## Training data

- Synthetic data only. Procedurally generated scenes drawn with numpy and
  OpenCV, no real camera images. There is no usable real image dataset in
  the repository yet.
- {dataset['images_per_class']} images per class, {dataset['total_images']}
  images total, {dataset['image_size']}x{dataset['image_size']} BGR,
  seed {dataset['seed']}.
- Stratified 60/20/20 split: train {splits['train']['total']},
  validation {splits['validation']['total']}, held-out test
  {splits['test']['total']}.
- Scenes show a wall and floor background, a path corridor, distractor
  shapes outside the corridor in every class, and a person, crate
  obstacle, hazard (flame blob or warning triangle) or an empty corridor
  inside the corridor. Position, scale, colours, lighting, noise and blur
  are randomised with overlapping colour ranges across classes.

## Metrics

Held-out test split, from the training run that produced this card.
Full detail in `evaluation/results/cv_safety_metrics.md` and
`evaluation/results/cv_safety_metrics.json`.

- Accuracy: {test['accuracy']:.4f}
- Macro F1: {test['macro_f1']:.4f}
- Mean single-image latency on the training machine:
  {latency['mean_ms_per_image']:.3f} ms per image ({latency['fps']:.1f} FPS),
  feature extraction included.

{_per_class_table(test['per_class'])}

Confusion matrix, rows are true labels, columns are predicted labels:

{_confusion_table(test['confusion_matrix'])}

## Limitations

{LIMITATIONS}

## Reproduce

From the repository root:

```bash
{REPRODUCE_COMMAND}
```

This regenerates the synthetic dataset under the fixed seed, retrains the
classifier, rewrites the artifact, this model card, and the metrics
report in `evaluation/results/`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def train(images_per_class: int, seed: int) -> Dict[str, object]:
    print(f"Generating synthetic dataset: {images_per_class} images per class, "
          f"{len(CLASSES)} classes, seed {seed}.")
    x, y = generate_dataset(images_per_class=images_per_class, seed=seed)
    splits = stratified_split(x, y, seed=seed)
    for name in ("train", "validation", "test"):
        print(f"  {name}: {len(splits[name][1])} images, {class_counts(splits[name][1])}")

    print("Extracting HOG plus colour histogram features.")
    features = {
        name: extract_feature_matrix(splits[name][0])
        for name in ("train", "validation", "test")
    }
    feature_dimension = int(features["train"].shape[1])
    print(f"  feature dimension: {feature_dimension}")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(features["train"])
    validation_scaled = scaler.transform(features["validation"])
    y_train = splits["train"][1]
    y_validation = splits["validation"][1]
    y_test = splits["test"][1]

    print("Selecting regularisation strength on the validation split.")
    best_c = C_CANDIDATES[0]
    best_validation_f1 = -1.0
    validation_scores: Dict[str, float] = {}
    best_model: LogisticRegression | None = None
    for c_value in C_CANDIDATES:
        # scikit-learn 1.10 deprecates C in favour of alpha = 1 / C.
        candidate = LogisticRegression(
            alpha=1.0 / c_value, max_iter=1000, solver="lbfgs"
        )
        candidate.fit(train_scaled, y_train)
        predicted = candidate.predict(validation_scaled)
        macro_f1 = float(f1_score(y_validation, predicted, average="macro"))
        validation_scores[str(c_value)] = macro_f1
        print(f"  C={c_value}: validation macro F1 {macro_f1:.4f}")
        if macro_f1 > best_validation_f1 + 1e-12:
            best_validation_f1 = macro_f1
            best_c = c_value
            best_model = candidate
    assert best_model is not None
    print(f"  chosen C={best_c}")

    validation_metrics = evaluate(
        y_validation, best_model.predict(validation_scaled)
    )

    save_artifact(best_model, scaler, MODEL_PATH)
    print(f"Saved artifact: {MODEL_PATH}")

    # Evaluate the test split through the saved portable artifact, so the
    # reported numbers are exactly what prediction produces.
    classifier = SafetySceneClassifier(MODEL_PATH)
    test_predictions = np.array(
        [classifier.predict(image)[0] for image in splits["test"][0]]
    )
    test_metrics = evaluate(y_test, test_predictions)
    latency = measure_latency(classifier, splits["test"][0])
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Latency: {latency['mean_ms_per_image']:.3f} ms per image, "
          f"{latency['fps']:.1f} FPS")

    metrics: Dict[str, object] = {
        "dataset": {
            "type": "synthetic",
            "description": (
                "Procedurally generated scenes drawn with numpy and OpenCV. "
                "No real camera images. Wall and floor background with "
                "gradient and noise, path corridor, distractor shapes "
                "outside the corridor in every class, and a person, crate "
                "obstacle, hazard (flame blob or warning triangle) or empty "
                "corridor inside the corridor. Position, scale, colours, "
                "lighting, noise and blur randomised with overlapping "
                "colour ranges across classes."
            ),
            "seed": seed,
            "image_size": IMAGE_SIZE,
            "channel_order": "BGR",
            "classes": list(CLASSES),
            "images_per_class": images_per_class,
            "total_images": int(len(y)),
        },
        "splits": {
            name: {
                "total": int(len(splits[name][1])),
                "per_class": class_counts(splits[name][1]),
            }
            for name in ("train", "validation", "test")
        },
        "split_fractions": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "model": {
            "type": "logistic_regression",
            "features": (
                "HOG plus spatial colour histograms. HOG uses "
                "cv2.HOGDescriptor where available, otherwise a numpy "
                "implementation with the same geometry (OpenCV 5 removed "
                "cv2.HOGDescriptor). Backend recorded in feature_config."
            ),
            "feature_dimension": feature_dimension,
            "feature_config": feature_config(),
            "C": best_c,
            "C_candidates_validation_macro_f1": validation_scores,
            "artifact": "models/vision/safety_scene_classifier.npz",
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "latency": latency,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "reproduce_command": REPRODUCE_COMMAND,
        "limitations": [
            "Baseline on synthetic data only, metrics are for held-out "
            "synthetic scenes from the same generator.",
            "Not a replacement for YOLO or real perception, no detection, "
            "localisation, tracking, distance or depth.",
            "Must be retrained and validated on real labelled robot camera "
            "data before any deployment.",
            "Real-data path: training/finetune_yolov11.py.",
        ],
    }

    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_metrics_markdown(metrics, METRICS_MD_PATH)
    write_model_card(metrics, MODEL_CARD_PATH)
    print(f"Wrote {METRICS_JSON_PATH}")
    print(f"Wrote {METRICS_MD_PATH}")
    print(f"Wrote {MODEL_CARD_PATH}")
    try:
        from mlops.experiments.tracker import log_training_run
        log_training_run(
            "cv_safety_synthetic", metrics,
            "synthetic-scenes-seed42-v1", seed,
            "models/vision/safety_scene_classifier.npz",
            params={"images_per_class": images_per_class})
    except Exception as exc:
        print(f"WARNING: MLOps logging unavailable: {exc}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train the synthetic-data CV safety scene classifier baseline "
            "and write the artifact, model card and evaluation metrics."
        )
    )
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=DEFAULT_IMAGES_PER_CLASS,
        help=f"Synthetic images per class (default {DEFAULT_IMAGES_PER_CLASS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Fixed seed for generation and split (default {DEFAULT_SEED}).",
    )
    args = parser.parse_args()
    train(images_per_class=args.images_per_class, seed=args.seed)


if __name__ == "__main__":
    main()
