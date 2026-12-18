"""
Title: CV Safety Scene Classifier Prediction
Author: Victor Ibhafidon

Loads the portable .npz artifact for the synthetic-data safety scene
classifier baseline and classifies one image.

Prediction needs only numpy and OpenCV. The artifact stores the logistic
regression coefficients, intercept, class names, feature standardisation
statistics and the feature configuration. No pickle is used.

Features are HOG over the greyscale image plus spatial colour histograms
over a grid of image cells, which together capture shape and where in the
scene that shape sits. HOG uses cv2.HOGDescriptor where the installed
OpenCV provides it. OpenCV 5 removed cv2.HOGDescriptor, so on that version
a numpy implementation with the same window, block, cell and bin geometry
is used instead. The backend used at training time is stored in the
artifact and reused at prediction time, so features always match.

Note: the model is trained on synthetic procedural images only. It is a
baseline, not a replacement for YOLO or real perception, and must be
retrained and validated on real labelled robot camera data before any
deployment. See training/finetune_yolov11.py for the real-data path.

Command line, from the repository root:
    ../venv/bin/python -m training.cv_safety.predict path/to/image.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np

IMAGE_SIZE = 128
HIST_GRID = 4
HIST_BINS = 8
HOG_WIN_SIZE = (128, 128)
HOG_BLOCK_SIZE = (16, 16)
HOG_BLOCK_STRIDE = (8, 8)
HOG_CELL_SIZE = (8, 8)
HOG_NBINS = 9

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "vision" / "safety_scene_classifier.npz"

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

    8x8 pixel cells, 9 unsigned orientation bins, 2x2 cell blocks with an
    8 pixel stride, L2-Hys block normalisation (clip at 0.2, renormalise).
    Output length matches cv2.HOGDescriptor for a 128x128 window:
    15x15 blocks of 36 values, 8100 features.
    """
    gx = cv2.Sobel(grey, cv2.CV_64F, 1, 0, ksize=1)
    gy = cv2.Sobel(grey, cv2.CV_64F, 0, 1, ksize=1)
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    # Soft assignment between neighbouring orientation bins.
    bin_width = 180.0 / HOG_NBINS
    position = angle / bin_width - 0.5
    lower = np.floor(position).astype(int)
    fraction = position - lower
    lower_bin = lower % HOG_NBINS
    upper_bin = (lower + 1) % HOG_NBINS

    cell_h, cell_w = HOG_CELL_SIZE[1], HOG_CELL_SIZE[0]
    cells_y = IMAGE_SIZE // cell_h
    cells_x = IMAGE_SIZE // cell_w
    cell_ids = (
        (np.arange(IMAGE_SIZE) // cell_h)[:, None] * cells_x
        + (np.arange(IMAGE_SIZE) // cell_w)[None, :]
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
    # Overlapping 2x2 cell blocks, one cell stride, via stride tricks.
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
        "image_size": IMAGE_SIZE,
        "hist_grid": HIST_GRID,
        "hist_bins": HIST_BINS,
        "hog_win_size": list(HOG_WIN_SIZE),
        "hog_block_size": list(HOG_BLOCK_SIZE),
        "hog_block_stride": list(HOG_BLOCK_STRIDE),
        "hog_cell_size": list(HOG_CELL_SIZE),
        "hog_nbins": HOG_NBINS,
        "hog_backend": available_hog_backend(),
        "channel_order": "BGR",
    }


def prepare_image(image: np.ndarray) -> np.ndarray:
    """Validate and resize an image array to 128x128x3 uint8 BGR."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 image, got shape {image.shape}.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.shape[0] != IMAGE_SIZE or image.shape[1] != IMAGE_SIZE:
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return image


def extract_features(
    image: np.ndarray, hog_backend: Optional[str] = None
) -> np.ndarray:
    """Extract HOG plus spatial colour histogram features from one image."""
    img = prepare_image(image)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog = hog_features(grey, backend=hog_backend)

    cell = IMAGE_SIZE // HIST_GRID
    hist_parts = []
    for row in range(HIST_GRID):
        for col in range(HIST_GRID):
            patch = img[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell]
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
    """Extract features for a batch of images, shape (n, 128, 128, 3)."""
    if len(images) == 0:
        raise ValueError("No images supplied.")
    return np.stack(
        [extract_features(image, hog_backend=hog_backend) for image in images]
    )


class SafetySceneClassifier:
    """Logistic regression safety scene classifier loaded from .npz."""

    def __init__(self, model_path: Union[str, Path] = DEFAULT_MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {path}. "
                "Train it first with: ../venv/bin/python -m training.cv_safety.train"
            )
        with np.load(path, allow_pickle=False) as data:
            self.coef = np.array(data["coef"], dtype=np.float64)
            self.intercept = np.array(data["intercept"], dtype=np.float64)
            self.classes = [str(c) for c in data["classes"]]
            self.feature_mean = np.array(data["feature_mean"], dtype=np.float64)
            self.feature_scale = np.array(data["feature_scale"], dtype=np.float64)
            self.config = json.loads(str(data["feature_config_json"]))
        if self.coef.shape != (len(self.classes), len(self.feature_mean)):
            raise ValueError(
                f"Artifact shape mismatch: coef {self.coef.shape}, "
                f"classes {len(self.classes)}, features {len(self.feature_mean)}."
            )
        if int(self.config.get("image_size", IMAGE_SIZE)) != IMAGE_SIZE:
            raise ValueError("Artifact was trained for a different image size.")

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
        return {
            label: float(probabilities[i]) for i, label in enumerate(self.classes)
        }

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """Return (label, confidence) for one image array."""
        probabilities = self.predict_proba(image)
        label = max(probabilities, key=probabilities.get)  # type: ignore[arg-type]
        return label, probabilities[label]


def load_image(path: Union[str, Path]) -> np.ndarray:
    """Load an image file as a BGR array, raising if it cannot be read."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image file: {path}")
    return image


def predict_image(
    image_or_path: Union[np.ndarray, str, Path],
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> Tuple[str, float]:
    """Classify an image array or file path, returning (label, confidence)."""
    classifier = SafetySceneClassifier(model_path)
    if isinstance(image_or_path, (str, Path)):
        image = load_image(image_or_path)
    else:
        image = image_or_path
    return classifier.predict(image)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Classify one image with the synthetic-data safety scene "
            "classifier baseline (clear_path, person_in_path, "
            "obstacle_in_path, hazard_object)."
        )
    )
    parser.add_argument("image", help="Path to an image file.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to safety_scene_classifier.npz.",
    )
    args = parser.parse_args()
    classifier = SafetySceneClassifier(args.model)
    probabilities = classifier.predict_proba(load_image(args.image))
    label = max(probabilities, key=probabilities.get)  # type: ignore[arg-type]
    print(
        json.dumps(
            {
                "label": label,
                "confidence": probabilities[label],
                "probabilities": probabilities,
                "note": "Baseline trained on synthetic data only.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
