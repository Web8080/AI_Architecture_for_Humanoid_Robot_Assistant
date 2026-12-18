"""
Title: CLINC150 Real Intent Dataset Loading
Author: Victor Ibhafidon

Loads the official CLINC150 splits from a locally downloaded
data_full.json and verifies its SHA256 checksum before use.

Dataset: CLINC150, from "An Evaluation Dataset for Intent
Classification and Out-of-Scope Prediction" (Larson et al.,
EMNLP-IJCNLP 2019). Real crowdsourced English utterances for
150 in-scope intents plus out-of-scope examples. This is real
labelled data, not synthetic data. It is separate from the
synthetic template dataset in training/nlp_intent/.

Source: https://github.com/clinc/oos-eval at pinned commit
828f8093932c8fe6ca7936c3d2e52903b1c523de
Direct download:
https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json
Licence: Creative Commons Attribution 3.0 (CC BY 3.0).
Attribution: Larson, S. et al. (2019), Clinc. The dataset file
itself is not committed to this repo. Run the download script:
    ../venv/bin/python -m training.nlp_real.download
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = (REPO_ROOT / "data" / "raw" / "nlp_real" /
                     "data_full.json")

DATASET_NAME = "CLINC150 (data_full.json)"
SOURCE_REPO_URL = "https://github.com/clinc/oos-eval"
SOURCE_COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/clinc/oos-eval/"
    "828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json")
LICENCE = "Creative Commons Attribution 3.0 (CC BY 3.0)"
LICENCE_URL = "https://creativecommons.org/licenses/by/3.0/"
ATTRIBUTION = (
    "Larson, Stefan et al. (2019). An Evaluation Dataset for "
    "Intent Classification and Out-of-Scope Prediction. "
    "EMNLP-IJCNLP 2019. Dataset by Clinc, CC BY 3.0.")
EXPECTED_SHA256 = (
    "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0")
EXPECTED_BYTES = 2495390

# Official split keys in data_full.json. In-scope splits hold the
# 150 intents. The oos_* splits hold out-of-scope examples whose
# label is the literal string "oos".
IN_SCOPE_SPLITS = ("train", "val", "test")
OOS_SPLITS = ("oos_train", "oos_val", "oos_test")
ALL_SPLITS = IN_SCOPE_SPLITS + OOS_SPLITS


def sha256_of_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path=DEFAULT_DATA_PATH):
    """Return the file SHA256, raising if it does not match."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run: "
            "../venv/bin/python -m training.nlp_real.download")
    actual = sha256_of_file(path)
    if actual != EXPECTED_SHA256:
        raise ValueError(
            f"SHA256 mismatch for {path}: got {actual}, expected "
            f"{EXPECTED_SHA256}. Refusing to use unverified data.")
    return actual


def load_splits(path=DEFAULT_DATA_PATH, verify=True):
    """Load official splits as {split: (texts, labels)}.

    The test and oos_test splits are held out. Callers must not
    train or tune on them.
    """
    if verify:
        verify_checksum(path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = {}
    for name in ALL_SPLITS:
        pairs = raw[name]
        texts = [str(text) for text, _label in pairs]
        labels = [str(label) for _text, label in pairs]
        splits[name] = (texts, labels)
    return splits


def split_summary(splits):
    """Sizes and per class counts for every split."""
    summary = {}
    for name, (_texts, labels) in splits.items():
        counts = Counter(labels)
        summary[name] = {
            "size": len(labels),
            "class_count": len(counts),
            "counts_per_class": dict(sorted(counts.items())),
            "min_per_class": min(counts.values()) if counts else 0,
            "max_per_class": max(counts.values()) if counts else 0,
        }
    return summary
