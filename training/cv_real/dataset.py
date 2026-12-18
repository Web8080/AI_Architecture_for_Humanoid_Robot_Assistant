"""
Title: Real-Data Person Window Dataset Loading and Splitting
Author: Victor Ibhafidon

Loads the Open Images person-presence subset recorded in
dataset_manifest.json (see download_dataset.py for source, licence and
selection rule) and splits it deterministically.

Split: stratified 60/20/20 train, validation and held-out test, seed
42, shuffled per class from the manifest order. The held-out test
split is never trained on and never used for model or threshold
selection. Regularisation strength and the decision threshold are
chosen on the validation split only (see train.py).

Images are read from data/cv_real/images/<label>/<image_id>.jpg and
verified against the SHA256 checksum in the manifest. One window is
cropped per image and resized to 64 wide by 128 high BGR:

- person: the largest usable Person box recorded in the manifest,
  expanded to the 0.5 width-to-height window aspect with 10 percent
  height context, centred on the box and clipped to the image.
- no_person: a deterministic pseudo-random window of the same aspect,
  height between 0.35 and 0.95 of image height, seeded by the image
  ID so the crop does not depend on split assignment. The source
  image is verified person-free, so every window from it is a true
  negative.

Splitting is by image before cropping, one window per image, so no
image contributes windows to two splits. The dataset files are not
committed to the repository.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

try:
    from .predict import CLASSES, prepare_image
except ImportError:  # Running as a plain script rather than a module.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from training.cv_real.predict import CLASSES, prepare_image  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "cv_real"
MANIFEST_PATH = Path(__file__).resolve().parent / "dataset_manifest.json"
DEFAULT_SEED = 42
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2
# Test fraction is the remainder, 0.2.


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> Dict[str, object]:
    """Load the committed dataset manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}. Run "
            "../venv/bin/python -m training.cv_real.download_dataset first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def stratified_split(
    manifest: Dict[str, object], seed: int = DEFAULT_SEED
) -> Dict[str, List[Dict[str, object]]]:
    """Deterministic stratified 60/20/20 split of manifest entries.

    Entries are grouped by label in manifest order, shuffled per class
    with the seed, then cut 60 percent train, 20 percent validation,
    remainder test. The same manifest and seed always give the same
    split, and no image appears in more than one split.
    """
    entries = list(manifest["images"])  # type: ignore[arg-type]
    splits: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    rng = np.random.RandomState(seed)
    for label in CLASSES:
        class_entries = [e for e in entries if e["label"] == label]
        order = rng.permutation(len(class_entries))
        shuffled = [class_entries[int(i)] for i in order]
        n_train = int(round(len(shuffled) * TRAIN_FRACTION))
        n_val = int(round(len(shuffled) * VAL_FRACTION))
        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train:n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val:])
    seen = [str(e["image_id"]) for split in splits.values() for e in split]
    if len(seen) != len(set(seen)):
        raise RuntimeError("Split overlap detected: an image is in two splits.")
    if len(seen) != len(entries):
        raise RuntimeError("Split does not cover every manifest entry.")
    return splits


def class_counts(entries: List[Dict[str, object]]) -> Dict[str, int]:
    """Count entries per class."""
    return {label: sum(1 for e in entries if e["label"] == label) for label in CLASSES}



WINDOW_ASPECT = 0.5  # width divided by height, 64x128 window.


def crop_window(entry: Dict[str, object], image: np.ndarray) -> np.ndarray:
    """Crop the single training window for one manifest entry.

    Person entries crop around the recorded box. No-person entries
    crop a deterministic pseudo-random window seeded by image ID.
    Returns a 128x64x3 uint8 BGR window.
    """
    height, width = image.shape[0], image.shape[1]
    if entry["label"] == "person":
        box = entry["person_box"]
        if not box:
            raise RuntimeError(f"Person entry has no box: {entry['image_id']}")
        box_w = (float(box["x_max"]) - float(box["x_min"])) * width
        box_h = (float(box["y_max"]) - float(box["y_min"])) * height
        centre_x = (float(box["x_min"]) + float(box["x_max"])) / 2.0 * width
        centre_y = (float(box["y_min"]) + float(box["y_max"])) / 2.0 * height
        # 10 percent height context, then expand to window aspect.
        crop_h = box_h * 1.1
        crop_w = max(box_w * 1.1, crop_h * WINDOW_ASPECT)
        crop_h = max(crop_h, crop_w / WINDOW_ASPECT)
    else:
        seed = int(str(entry["image_id"]), 16) % (2 ** 31)
        rng = np.random.RandomState(seed)
        crop_h = height * float(rng.uniform(0.35, 0.95))
        crop_w = crop_h * WINDOW_ASPECT
        if crop_w > width:
            crop_w = float(width)
            crop_h = crop_w / WINDOW_ASPECT
        centre_x = float(rng.uniform(crop_w / 2.0, max(crop_w / 2.0, width - crop_w / 2.0)))
        centre_y = float(rng.uniform(crop_h / 2.0, max(crop_h / 2.0, height - crop_h / 2.0)))
    x0 = int(round(min(max(centre_x - crop_w / 2.0, 0), max(width - crop_w, 0))))
    y0 = int(round(min(max(centre_y - crop_h / 2.0, 0), max(height - crop_h, 0))))
    x1 = int(round(min(x0 + crop_w, width)))
    y1 = int(round(min(y0 + crop_h, height)))
    if x1 - x0 < 8 or y1 - y0 < 16:
        raise RuntimeError(f"Crop too small for {entry['image_id']}: {x1-x0}x{y1-y0}")
    return prepare_image(image[y0:y1, x0:x1])


def load_images(
    entries: List[Dict[str, object]], data_dir: Path = DEFAULT_DATA_DIR
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load, checksum-verify and crop windows for a list of entries.

    Returns (images, label_indices, image_ids) with images of shape
    (n, 128, 64, 3) uint8 BGR and label indices into CLASSES.
    """
    images = []
    labels = []
    image_ids = []
    for entry in entries:
        path = data_dir / str(entry["file"])
        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset image missing: {path}. Run "
                "../venv/bin/python -m training.cv_real.download_dataset first."
            )
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != entry["sha256"]:
            raise RuntimeError(
                f"SHA256 mismatch for {path}: manifest {entry['sha256']}, "
                f"actual {actual}. Refusing to train on unverified data."
            )
        decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError(f"Image did not decode: {path}")
        images.append(crop_window(entry, decoded))
        labels.append(CLASSES.index(str(entry["label"])))
        image_ids.append(str(entry["image_id"]))
    return (
        np.stack(images).astype(np.uint8),
        np.array(labels, dtype=np.int64),
        image_ids,
    )


def load_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
    manifest_path: Path = MANIFEST_PATH,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, object]]:
    """Load manifest, split it, and load images for every split."""
    manifest = load_manifest(manifest_path)
    entry_splits = stratified_split(manifest, seed=seed)
    loaded: Dict[str, Dict[str, object]] = {}
    for name, entries in entry_splits.items():
        images, labels, image_ids = load_images(entries, data_dir=data_dir)
        loaded[name] = {
            "entries": entries,
            "images": images,
            "labels": labels,
            "image_ids": image_ids,
            "class_counts": class_counts(entries),
        }
    loaded["manifest"] = {"manifest": manifest}  # type: ignore[assignment]
    return loaded
