"""
Title: Real-Data Person Window Classifier Prediction
Author: Victor Ibhafidon

Loads the portable .npz artifact for the real-data person-window
classifier (person versus no_person window, trained on a subset of
the Open Images validation split) and classifies one window image.
The window is 64 wide by 128 high, the classic HOG person detector
geometry. Other sizes are resized to it, so a caller scanning a
camera frame should pass candidate windows at this aspect ratio.

This is separate from training/cv_safety, which is trained on synthetic
procedural images only and has its own artifact,
models/vision/safety_scene_classifier.npz. This module loads
models/vision/person_window_real_classifier.npz and never touches
the synthetic model.

Prediction needs only numpy and OpenCV. The artifact stores the
logistic regression coefficients, intercept, class names, feature
standardisation statistics, the decision threshold chosen on the
validation split, and the feature configuration. No pickle is used.

Features follow the phase 1 approach, adapted to the window: HOG over
the greyscale window, mean-pooled over bands of three block rows so
the descriptor keeps vertical position (head, torso, legs) at coarser
resolution and generalises better from a few hundred windows, plus
spatial colour histograms over a grid of window cells. HOG uses
cv2.HOGDescriptor where the installed OpenCV provides it. OpenCV 5
removed cv2.HOGDescriptor, so on that version a numpy implementation
with the same window, block, cell and bin geometry is used instead.
The backend used at training time is stored in the artifact and reused
at prediction time, so features always match.

Safety note: a person-window score is a perception signal, not a
safety guarantee. On its own it does not localise the person in the
frame, does not say whether the person is in the robot path, and
must not be the sole basis for movement decisions.

Command line, from the repository root:
    ../venv/bin/python -m training.cv_real.predict path/to/image.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np

WINDOW_WIDTH = 64
WINDOW_HEIGHT = 128
HIST_GRID_COLS = 4
HIST_GRID_ROWS = 8
HIST_BINS = 8
HOG_WIN_SIZE = (64, 128)
HOG_BLOCK_SIZE = (16, 16)
HOG_BLOCK_STRIDE = (8, 8)
HOG_CELL_SIZE = (8, 8)
HOG_NBINS = 9
HOG_POOL_BLOCK_ROWS = 3
CLASSES = ("no_person", "person")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "vision" / "person_window_real_classifier.npz"

_hog = None

HOG_BACKEND_CV2 = "cv2.HOGDescriptor"
HOG_BACKEND_NUMPY = "numpy_fallback"


def available_hog_backend() -> str:
    """HOG backend available in the installed OpenCV build.

    cv2.HOGDescriptor was removed in OpenCV 5, so newer builds use the
    numpy fallback with identical geometry.
    """
    return HOG_BACKEND_CV2 if hasattr(cv2, "HOGDescriptor") else HOG_BACKEND_NUMPY


def _get_hog():
    global _hog
    if _hog is None:
        _hog = cv2.HOGDescriptor(
            HOG_WIN_SIZE,
            HOG_BLOCK_SIZE,
            HOG_BLOCK_STRIDE,
            HOG_CELL_SIZE,
            HOG_NBINS,
        )
    return _hog


def _hog_features_numpy(grey: np.ndarray) -> np.ndarray:
    """HOG descriptor in numpy, same geometry as the cv2 configuration.

    8x8 pixel cells, 9 unsigned orientation bins, 2x2 cell blocks with
    an 8 pixel stride, L2-Hys block normalisation (clip at 0.2,
    renormalise). Output length matches cv2.HOGDescriptor for a
    64x128 window: 7x15 blocks of 36 values, 3780 features.
    """
    gx = cv2.Sobel(grey, cv2.CV_64F, 1, 0, ksize=1)
    gy = cv2.Sobel(grey, cv2.CV_64F, 0, 1, ksize=1)
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    bin_width = 180.0 / HOG_NBINS
    position = angle / bin_width - 0.5
    lower = np.floor(position).astype(int)
    fraction = position - lower
    lower_bin = lower % HOG_NBINS
    upper_bin = (lower + 1) % HOG_NBINS

    cell_h, cell_w = HOG_CELL_SIZE[1], HOG_CELL_SIZE[0]
    cells_y = WINDOW_HEIGHT // cell_h
    cells_x = WINDOW_WIDTH // cell_w
    cell_ids = (
        (np.arange(WINDOW_HEIGHT) // cell_h)[:, None] * cells_x
        + (np.arange(WINDOW_WIDTH) // cell_w)[None, :]
    ).ravel()
    hist_flat = np.bincount(
        cell_ids * HOG_NBINS + lower_bin.ravel(),
        weights=(magnitude * (1.0 - fraction)).ravel(),
        minlength=cells_y * cells_x * HOG_NBINS,
    ) + np.bincount(
        cell_ids * HOG_NBINS + upper_bin.ravel(),
        weights=(magnitude * fraction).ravel(),
        minlength=cells_y * cells_x * HOG_NBINS,
    )
    cell_hist = hist_flat.reshape(cells_y, cells_x, HOG_NBINS)

    block_cells_y = HOG_BLOCK_SIZE[1] // cell_h
    block_cells_x = HOG_BLOCK_SIZE[0] // cell_w
    blocks_y = cells_y - block_cells_y + 1
    blocks_x = cells_x - block_cells_x + 1
    shape = (blocks_y, blocks_x, block_cells_y, block_cells_x, HOG_NBINS)
    strides = (
        cell_hist.strides[0],
        cell_hist.strides[1],
        cell_hist.strides[0],
        cell_hist.strides[1],
        cell_hist.strides[2],
    )
    blocks = np.lib.stride_tricks.as_strided(
        cell_hist, shape=shape, strides=strides
    ).reshape(blocks_y * blocks_x, block_cells_y * block_cells_x * HOG_NBINS)
    norms = np.sqrt(np.sum(blocks ** 2, axis=1, keepdims=True) + 1e-12)
    blocks = np.minimum(blocks / norms, 0.2)
    norms = np.sqrt(np.sum(blocks ** 2, axis=1, keepdims=True) + 1e-12)
    return (blocks / norms).ravel()


def hog_features(grey: np.ndarray, backend: Optional[str] = None) -> np.ndarray:
    """Compute HOG features with the requested or available backend."""
    chosen = backend or available_hog_backend()
    if chosen == HOG_BACKEND_CV2:
        if not hasattr(cv2, "HOGDescriptor"):
            raise RuntimeError(
                "Artifact was trained with cv2.HOGDescriptor, which this "
                f"OpenCV build ({cv2.__version__}) does not provide."
            )
        return _get_hog().compute(grey).ravel().astype(np.float64)
    if chosen == HOG_BACKEND_NUMPY:
        return _hog_features_numpy(grey)
    raise ValueError(f"Unknown HOG backend: {chosen!r}")


def feature_config() -> Dict[str, object]:
    """Feature configuration stored inside the model artifact."""
    return {
        "window_width": WINDOW_WIDTH,
        "window_height": WINDOW_HEIGHT,
        "hist_grid_cols": HIST_GRID_COLS,
        "hist_grid_rows": HIST_GRID_ROWS,
        "hist_bins": HIST_BINS,
        "hog_win_size": list(HOG_WIN_SIZE),
        "hog_block_size": list(HOG_BLOCK_SIZE),
        "hog_block_stride": list(HOG_BLOCK_STRIDE),
        "hog_cell_size": list(HOG_CELL_SIZE),
        "hog_nbins": HOG_NBINS,
        "hog_pool_block_rows": HOG_POOL_BLOCK_ROWS,
        "hog_backend": available_hog_backend(),
        "channel_order": "BGR",
    }


def prepare_image(image: np.ndarray) -> np.ndarray:
    """Validate and resize an image array to 128x64x3 uint8 BGR window."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 image, got shape {image.shape}.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.shape[0] != WINDOW_HEIGHT or image.shape[1] != WINDOW_WIDTH:
        image = cv2.resize(
            image, (WINDOW_WIDTH, WINDOW_HEIGHT), interpolation=cv2.INTER_AREA
        )
    return image


def extract_features(
    image: np.ndarray, hog_backend: Optional[str] = None
) -> np.ndarray:
    """Extract HOG plus spatial colour histogram features from one image."""
    img = prepare_image(image)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog = hog_features(grey, backend=hog_backend)
    # Pool HOG blocks over bands of block rows: 15 block rows of
    # 7 blocks by 36 values become 5 bands, 1260 features.
    blocks_x = WINDOW_WIDTH // HOG_BLOCK_STRIDE[0] - 1
    blocks_y = WINDOW_HEIGHT // HOG_BLOCK_STRIDE[1] - 1
    hog_grid = hog.reshape(blocks_y, blocks_x, HOG_NBINS * 4)
    bands = blocks_y // HOG_POOL_BLOCK_ROWS
    hog = hog_grid.reshape(
        bands, HOG_POOL_BLOCK_ROWS, blocks_x, HOG_NBINS * 4
    ).mean(axis=1).ravel()

    cell_h = WINDOW_HEIGHT // HIST_GRID_ROWS
    cell_w = WINDOW_WIDTH // HIST_GRID_COLS
    hist_parts = []
    for row in range(HIST_GRID_ROWS):
        for col in range(HIST_GRID_COLS):
            patch = img[
                row * cell_h:(row + 1) * cell_h,
                col * cell_w:(col + 1) * cell_w,
            ]
            for channel in range(3):
                hist = cv2.calcHist(
                    [patch], [channel], None, [HIST_BINS], [0, 256]
                ).ravel().astype(np.float64)
                total = hist.sum()
                if total > 0:
                    hist = hist / total
                hist_parts.append(hist)
    colour_features = np.concatenate(hist_parts)
    return np.concatenate([hog, colour_features])


def extract_feature_matrix(
    images: np.ndarray, hog_backend: Optional[str] = None
) -> np.ndarray:
    """Extract features for a batch of windows, shape (n, 128, 64, 3)."""
    if len(images) == 0:
        raise ValueError("No images supplied.")
    return np.stack(
        [extract_features(image, hog_backend=hog_backend) for image in images]
    )


class PersonPresenceClassifier:
    """Logistic regression person-window classifier loaded from .npz.

    predict applies the decision threshold stored in the artifact,
    which was chosen on the validation split to favour person recall.
    predict_proba returns the raw class probabilities, so a caller can
    apply its own threshold instead.
    """

    def __init__(self, model_path: Union[str, Path] = DEFAULT_MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {path}. Download data and train "
                "first with: ../venv/bin/python -m training.cv_real.download_dataset "
                "then ../venv/bin/python -m training.cv_real.train"
            )
        with np.load(path, allow_pickle=False) as data:
            self.coef = np.array(data["coef"], dtype=np.float64)
            self.intercept = np.array(data["intercept"], dtype=np.float64)
            self.classes = [str(c) for c in data["classes"]]
            self.feature_mean = np.array(data["feature_mean"], dtype=np.float64)
            self.feature_scale = np.array(data["feature_scale"], dtype=np.float64)
            self.threshold = float(data["decision_threshold"])
            self.config = json.loads(str(data["feature_config_json"]))
        if self.coef.shape != (len(self.classes), len(self.feature_mean)):
            raise ValueError(
                f"Artifact shape mismatch: coef {self.coef.shape}, "
                f"classes {len(self.classes)}, features {len(self.feature_mean)}."
            )
        if tuple(self.classes) != CLASSES:
            raise ValueError(f"Unexpected classes in artifact: {self.classes}")
        if (
            int(self.config.get("window_width", WINDOW_WIDTH)) != WINDOW_WIDTH
            or int(self.config.get("window_height", WINDOW_HEIGHT)) != WINDOW_HEIGHT
        ):
            raise ValueError("Artifact was trained for a different window size.")

    def predict_proba(self, image: np.ndarray) -> Dict[str, float]:
        """Return a probability per class for one image array."""
        features = extract_features(
            image, hog_backend=self.config.get("hog_backend")
        )
        if features.shape[0] != len(self.feature_mean):
            raise ValueError(
                f"Feature length {features.shape[0]} does not match the "
                f"artifact feature length {len(self.feature_mean)}."
            )
        standardised = (features - self.feature_mean) / self.feature_scale
        logits = self.coef @ standardised + self.intercept
        logits = logits - logits.max()
        exp = np.exp(logits)
        probabilities = exp / exp.sum()
        return {label: float(probabilities[i]) for i, label in enumerate(self.classes)}

    def person_probability(self, image: np.ndarray) -> float:
        """Probability that a person is present in the window."""
        return self.predict_proba(image)["person"]

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Return (label, person_probability) using the stored threshold.

        The label is person when the person probability is at or above
        the validation-chosen threshold, otherwise no_person. The
        second value is always the person probability, so callers can
        see how close the decision was.
        """
        probability = self.person_probability(image)
        label = "person" if probability >= self.threshold else "no_person"
        return label, probability


def predict_image(
    image: np.ndarray, model_path: Union[str, Path] = DEFAULT_MODEL_PATH
) -> Tuple[str, float]:
    """Classify one image array. Returns (label, person_probability)."""
    return PersonPresenceClassifier(model_path).predict(image)


def main() -> None:
    """Command line entry point: classify one image file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to an image file.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    classifier = PersonPresenceClassifier(args.model)
    probabilities = classifier.predict_proba(image)
    label, person_probability = classifier.predict(image)
    print(
        json.dumps(
            {
                "label": label,
                "person_probability": person_probability,
                "threshold": classifier.threshold,
                "probabilities": probabilities,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
