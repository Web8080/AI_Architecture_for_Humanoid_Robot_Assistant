"""
Title: Download Open Images Person Window Subset
Author: Victor Ibhafidon

Downloads a small, deterministic, real-image subset of the Open Images
Dataset (validation split) for binary person-window classification:
a window containing a person versus a window with no person. The
window formulation follows the classic HOG person detector setup: a
whole Open Images photograph often contains a person covering only a
small fraction of the frame, so whole-image classification with
hand-crafted features is not a learnable or safety-relevant task at
this scale. A window classifier is the component a sliding-window or
proposal-based detector would call. This is the real-data counterpart to the
synthetic baseline in training/cv_safety. The two are kept separate.

Source and licence
------------------
Dataset: Open Images Dataset, Google. Official site:
    https://storage.googleapis.com/openimages/web/index.html
Annotations are licensed by Google LLC under CC BY 4.0:
    https://creativecommons.org/licenses/by/4.0/
Images are listed as CC BY 2.0, with the licence, author and original
Flickr landing page recorded per image in the official metadata file.
Google makes no warranty about any single image licence, so this script
keeps only images whose metadata licence field is exactly
https://creativecommons.org/licenses/by/2.0/ and records the author and
landing page for every kept image in dataset_manifest.json for
attribution. The dataset images themselves are not committed to the
repository. Only this script and the manifest are.

Files downloaded (no account needed)
------------------------------------
1. Class descriptions (boxable classes), Open Images V7.
2. Human-verified image-level labels for the validation split
   (boxable classes), Open Images V5 file, still served officially.
3. Validation image metadata with licence and author fields.
4. Human-verified bounding box annotations, validation split, used to
   require a large, clean person box and to crop the person window.
5. The selected images from the Open Images S3 mirror:
   https://open-images-dataset.s3.amazonaws.com/validation/<id>.jpg

Each annotation or metadata file is verified against the SHA256
checksum recorded below before use. A mismatch aborts the download.

Selection rule (deterministic, seed 42)
---------------------------------------
- person: human-verified image-level label Person (/m/01g317) with
  confidence 1, and at least one usable human-verified Person
  bounding box: height at least 0.30 of image height, area at least
  0.03 of image area, not a group box, not a depiction (poster,
  statue or picture of a person). The largest usable box is recorded
  in the manifest and cropped as the person window.
- no_person: human-verified Person label with confidence 0, and no
  positive human-verified label for any person-related class (Man,
  Woman, Boy, Girl, Human face, Human body and other Human part
  classes), so a person visible under a narrower label cannot leak
  into the negative class.
- Eligible image IDs are sorted, shuffled with seed 42, and taken in
  that order until 220 images per class have downloaded and decoded.
  220 per class keeps the total download, annotation files included,
  under about 200 MB
  successfully. Failures are recorded in the manifest and replaced by
  the next ID in the shuffled order, so the selection stays
  deterministic given the same network results.

Output
------
Images and annotation files go to data/cv_real/ (not for commit).
dataset_manifest.json next to this script records every kept image
with its label, author, licence, source URLs, byte size, dimensions
and SHA256 checksum.

Reproduce, from the repository root:
    ../venv/bin/python -m training.cv_real.download_dataset
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "cv_real"
MANIFEST_PATH = Path(__file__).resolve().parent / "dataset_manifest.json"

SEED = 42
IMAGES_PER_CLASS = 220
CLASSES = ("no_person", "person")
PERSON_LABEL = "/m/01g317"
# Usable person box thresholds, fractions of image height and area.
MIN_BOX_HEIGHT_FRACTION = 0.30
MIN_BOX_AREA_FRACTION = 0.03
# Person-related boxable classes. A positive label for any of these
# excludes an image from the no_person class.
PERSON_RELATED_LABELS = {
    "/m/01bl7v": "Boy",
    "/m/05r655": "Girl",
    "/m/0dzf4": "Human arm",
    "/m/02p0tk3": "Human body",
    "/m/039xj_": "Human ear",
    "/m/014sv8": "Human eye",
    "/m/0dzct": "Human face",
    "/m/031n1": "Human foot",
    "/m/03q69": "Human hair",
    "/m/0k65p": "Human hand",
    "/m/04hgtk": "Human head",
    "/m/035r7c": "Human leg",
    "/m/0283dt1": "Human mouth",
    "/m/0k0pj": "Human nose",
    "/m/04yx4": "Man",
    "/m/03bt1vf": "Woman",
}
REQUIRED_IMAGE_LICENCE = "https://creativecommons.org/licenses/by/2.0/"
IMAGE_URL_TEMPLATE = "https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
USER_AGENT = "humanoid-robot-cv-real/1.0 (Open Images subset download)"

# Official files with SHA256 checksums verified on 18 December 2026.
ANNOTATION_FILES = {
    "oidv7-class-descriptions-boxable.csv": {
        "url": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
        "sha256": "1839e0e7e84130ae281f7f67413768601b031581c0c42e7fc17527b8e2a99aa9",
        "role": "Boxable class descriptions, maps label IDs to names.",
    },
    "validation-annotations-human-imagelabels-boxable.csv": {
        "url": "https://storage.googleapis.com/openimages/v5/validation-annotations-human-imagelabels-boxable.csv",
        "sha256": "d5ff236d3cdbba36dac1ee6f7fdf9a26934205cbec5b933b0872722e2b6d3417",
        "role": "Human-verified image-level labels, validation split.",
    },
    "validation-annotations-bbox.csv": {
        "url": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
        "sha256": "d8bbd59410af14835d7733165a7bb8a3f0213981b22dd5077b0b9f7878991ff2",
        "role": "Human-verified bounding boxes, validation split.",
    },
    "validation-images-with-rotation.csv": {
        "url": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
        "sha256": "ed93a0e121fe345effdfc7359b848dbc64a1ff6778c8c73563157cb500b33a17",
        "role": "Validation image metadata: licence, author, landing page.",
    },
}


def sha256_bytes(data: bytes) -> str:
    """SHA256 hex digest of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    """Download one URL with a small retry loop. Raises on failure."""
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Download failed after {retries} attempts: {url}: {last_error}")


def download_annotation_files(data_dir: Path) -> Dict[str, Path]:
    """Download the three official CSV files and verify SHA256 checksums."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for filename, spec in ANNOTATION_FILES.items():
        path = data_dir / filename
        if path.is_file() and sha256_file(path) == spec["sha256"]:
            print(f"Verified existing {filename} (sha256 ok)")
        else:
            print(f"Downloading {spec['url']}")
            data = fetch(spec["url"])
            actual = sha256_bytes(data)
            if actual != spec["sha256"]:
                raise RuntimeError(
                    f"SHA256 mismatch for {filename}: expected {spec['sha256']}, "
                    f"got {actual}. Refusing to use unverified annotations."
                )
            path.write_bytes(data)
            print(f"Saved {filename} ({len(data)} bytes, sha256 ok)")
        paths[filename] = path
    return paths


def load_metadata(path: Path) -> Dict[str, Dict[str, str]]:
    """Load validation image metadata keyed by image ID."""
    metadata: Dict[str, Dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            metadata[row["ImageID"]] = row
    return metadata


def load_usable_person_boxes(bbox_path: Path) -> Dict[str, List[Dict[str, float]]]:
    """Largest usable Person box per image, from bbox annotations.

    Usable means height at least MIN_BOX_HEIGHT_FRACTION, area at
    least MIN_BOX_AREA_FRACTION, not a group box and not a depiction.
    Coordinates are fractions of image width and height.
    """
    best: Dict[str, Dict[str, float]] = {}
    with bbox_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["LabelName"] != PERSON_LABEL:
                continue
            if row["IsGroupOf"] != "0" or row["IsDepiction"] != "0":
                continue
            x_min, x_max = float(row["XMin"]), float(row["XMax"])
            y_min, y_max = float(row["YMin"]), float(row["YMax"])
            width, height = x_max - x_min, y_max - y_min
            if height < MIN_BOX_HEIGHT_FRACTION:
                continue
            if width * height < MIN_BOX_AREA_FRACTION:
                continue
            box = {
                "x_min": x_min, "x_max": x_max,
                "y_min": y_min, "y_max": y_max,
                "width_fraction": width, "height_fraction": height,
                "area_fraction": width * height,
                "is_occluded": int(row["IsOccluded"]),
                "is_truncated": int(row["IsTruncated"]),
            }
            current = best.get(row["ImageID"])
            if current is None or box["area_fraction"] > current["area_fraction"]:
                best[row["ImageID"]] = box
    return {image_id: [box] for image_id, box in best.items()}


def eligible_image_ids(
    labels_path: Path,
    metadata: Dict[str, Dict[str, str]],
    usable_boxes: Dict[str, List[Dict[str, float]]],
) -> Dict[str, List[str]]:
    """Apply the selection rule and return sorted eligible IDs per class."""
    person_positive = set()
    person_negative = set()
    related_positive = set()
    with labels_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = row["LabelName"]
            confidence = row["Confidence"]
            if label == PERSON_LABEL:
                if confidence == "1":
                    person_positive.add(row["ImageID"])
                elif confidence == "0":
                    person_negative.add(row["ImageID"])
            elif label in PERSON_RELATED_LABELS and confidence == "1":
                related_positive.add(row["ImageID"])

    def licence_ok(image_id: str) -> bool:
        row = metadata.get(image_id)
        return row is not None and row.get("License") == REQUIRED_IMAGE_LICENCE

    eligible = {
        "person": sorted(i for i in person_positive if licence_ok(i) and i in usable_boxes),
        "no_person": sorted(
            i for i in (person_negative - related_positive) if licence_ok(i)
        ),
    }
    return eligible


def shuffled(ids: List[str], seed: int) -> List[str]:
    """Deterministic shuffle of a sorted ID list."""
    order = np.random.RandomState(seed).permutation(len(ids))
    return [ids[int(i)] for i in order]


def _fetch_image(args):
    """Fetch or reuse one image. Returns (image_id, data or error)."""
    image_id, path = args
    if path.is_file():
        return image_id, path.read_bytes(), None
    url = IMAGE_URL_TEMPLATE.format(image_id=image_id)
    try:
        data = fetch(url, timeout=60, retries=3)
    except RuntimeError as error:
        return image_id, None, str(error)
    path.write_bytes(data)
    return image_id, data, None


def download_images(
    data_dir: Path,
    eligible: Dict[str, List[str]],
    metadata: Dict[str, Dict[str, str]],
    images_per_class: int,
    seed: int,
    usable_boxes: Dict[str, List[Dict[str, float]]],
    workers: int = 8,
) -> Dict[str, object]:
    """Download images in deterministic shuffled order until quotas fill.

    Downloads run in parallel batches for speed, but candidates are
    always considered in the deterministic shuffled order and kept
    entries are recorded in that order, so parallelism does not
    change the selection. A failed candidate is replaced by the next
    candidate in the shuffled order.
    """
    images_dir = data_dir / "images"
    kept: List[Dict[str, object]] = []
    failures: List[Dict[str, str]] = []
    total_bytes = 0
    for label in CLASSES:
        class_dir = images_dir / label
        class_dir.mkdir(parents=True, exist_ok=True)
        candidates = shuffled(eligible[label], seed)
        count = 0
        index = 0
        while count < images_per_class:
            if index >= len(candidates):
                raise RuntimeError(
                    f"Ran out of {label} candidates at {count} images."
                )
            batch_size = min(images_per_class - count, 64)
            batch = candidates[index:index + batch_size]
            index += batch_size
            jobs = [(image_id, class_dir / f"{image_id}.jpg") for image_id in batch]
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_fetch_image, jobs))
            for (image_id, path), (_, data, error) in zip(jobs, results):
                if count >= images_per_class:
                    break
                if error is not None or data is None:
                    failures.append(
                        {"image_id": image_id, "label": label, "error": error or "no data"}
                    )
                    print(f"FAIL {label} {image_id}: {error}")
                    continue
                decoded = cv2.imdecode(
                    np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if decoded is None:
                    failures.append(
                        {"image_id": image_id, "label": label,
                         "error": "JPEG did not decode"}
                    )
                    print(f"FAIL {label} {image_id}: JPEG did not decode")
                    path.unlink(missing_ok=True)
                    continue
                row = metadata[image_id]
                kept.append(
                    {
                        "image_id": image_id,
                        "label": label,
                        "file": f"images/{label}/{image_id}.jpg",
                        "source_url": IMAGE_URL_TEMPLATE.format(image_id=image_id),
                        "original_landing_url": row.get("OriginalLandingURL", ""),
                        "author": row.get("Author", ""),
                        "author_profile_url": row.get("AuthorProfileURL", ""),
                        "licence": row.get("License", ""),
                        "bytes": len(data),
                        "sha256": sha256_bytes(data),
                        "width": int(decoded.shape[1]),
                        "height": int(decoded.shape[0]),
                        "person_box": (
                            usable_boxes[image_id][0] if label == "person" else None
                        ),
                    }
                )
                total_bytes += len(data)
                count += 1
            print(f"{label}: {count}/{images_per_class}")
    return {"images": kept, "failures": failures, "total_image_bytes": total_bytes}


def main() -> None:
    """Download annotations, select images, download them, write manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--images-per-class", type=int, default=IMAGES_PER_CLASS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--annotations-only",
        action="store_true",
        help="Download and verify the CSV files, report eligible counts, stop.",
    )
    args = parser.parse_args()

    paths = download_annotation_files(args.data_dir)
    metadata = load_metadata(paths["validation-images-with-rotation.csv"])
    usable_boxes = load_usable_person_boxes(paths["validation-annotations-bbox.csv"])
    eligible = eligible_image_ids(
        paths["validation-annotations-human-imagelabels-boxable.csv"],
        metadata,
        usable_boxes,
    )
    print(f"Eligible person images: {len(eligible['person'])}")
    print(f"Eligible no_person images: {len(eligible['no_person'])}")
    if args.annotations_only:
        return

    result = download_images(
        args.data_dir, eligible, metadata, args.images_per_class, args.seed,
        usable_boxes,
    )
    annotation_bytes = sum(
        (args.data_dir / name).stat().st_size for name in ANNOTATION_FILES
    )
    manifest = {
        "dataset": "Open Images Dataset, validation split, person-window subset",
        "official_site": "https://storage.googleapis.com/openimages/web/index.html",
        "annotation_licence": "CC BY 4.0 (Google LLC), https://creativecommons.org/licenses/by/4.0/",
        "image_licence": "CC BY 2.0 per image metadata, author and landing page recorded per image below. Google makes no warranty about any single image licence.",
        "seed": args.seed,
        "images_per_class": args.images_per_class,
        "classes": list(CLASSES),
        "selection_rule": (
            "person: human-verified Person (/m/01g317) confidence 1 and a "
            "usable Person box (height at least 0.30, area at least 0.03, "
            "not group, not depiction); largest usable box recorded. "
            "no_person: human-verified Person confidence 0 and no positive "
            "person-related label. Licence field must be exactly "
            "https://creativecommons.org/licenses/by/2.0/. Sorted eligible "
            "IDs shuffled with the seed, taken in order until the quota "
            "fills with successfully decoded images."
        ),
        "eligible_counts": {label: len(ids) for label, ids in eligible.items()},
        "annotation_files": {
            name: {"url": spec["url"], "sha256": spec["sha256"], "role": spec["role"]}
            for name, spec in ANNOTATION_FILES.items()
        },
        "annotation_bytes": annotation_bytes,
        "total_image_bytes": result["total_image_bytes"],
        "total_download_bytes": annotation_bytes + int(result["total_image_bytes"]),
        "download_failures": result["failures"],
        "images": result["images"],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.data_dir / "README_NOT_FOR_COMMIT.txt").write_text(
        "Downloaded Open Images subset. Do not commit these images or CSV "
        "files. The committed record is training/cv_real/dataset_manifest.json "
        "plus training/cv_real/download_dataset.py.\n",
        encoding="utf-8",
    )
    print(f"Wrote manifest: {MANIFEST_PATH}")
    print(f"Images kept: {len(result['images'])}")
    print(f"Image bytes: {result['total_image_bytes']}")
    print(f"Annotation bytes: {annotation_bytes}")
    print(f"Total download bytes: {manifest['total_download_bytes']}")
    print(f"Download failures replaced: {len(result['failures'])}")


if __name__ == "__main__":
    main()
