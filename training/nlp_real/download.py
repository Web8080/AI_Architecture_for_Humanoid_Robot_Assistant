"""
Title: Download CLINC150 Real Intent Dataset
Author: Victor Ibhafidon

Downloads the CLINC150 data_full.json file from the official
Clinc oos-eval GitHub repository at a pinned commit, verifies
its SHA256 checksum, and writes it under data/raw/nlp_real/,
which is gitignored. The dataset file is not committed.

Dataset: CLINC150 (Larson et al., EMNLP-IJCNLP 2019), real
crowdsourced utterances, 150 in-scope intents plus
out-of-scope examples.
Source: https://github.com/clinc/oos-eval
Pinned commit: 828f8093932c8fe6ca7936c3d2e52903b1c523de
Direct download:
https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json
Licence: Creative Commons Attribution 3.0 (CC BY 3.0),
https://creativecommons.org/licenses/by/3.0/
Attribution: Larson, Stefan et al. (2019), Clinc.

No account or credentials are needed. Usage from the repo root:
    ../venv/bin/python -m training.nlp_real.download
    ../venv/bin/python -m training.nlp_real.download --check-only
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

try:
    from training.nlp_real.dataset import (
        ATTRIBUTION, DATASET_NAME, DEFAULT_DATA_PATH, DOWNLOAD_URL,
        EXPECTED_BYTES, EXPECTED_SHA256, LICENCE, LICENCE_URL,
        SOURCE_COMMIT, SOURCE_REPO_URL, load_splits, split_summary,
        verify_checksum)
except ImportError:  # Running as a plain script file.
    from dataset import (  # noqa: F401
        ATTRIBUTION, DATASET_NAME, DEFAULT_DATA_PATH, DOWNLOAD_URL,
        EXPECTED_BYTES, EXPECTED_SHA256, LICENCE, LICENCE_URL,
        SOURCE_COMMIT, SOURCE_REPO_URL, load_splits, split_summary,
        verify_checksum)

MANIFEST_PATH = Path(__file__).resolve().parent / "dataset_manifest.json"


def manifest_dict(sha256, byte_count):
    return {
        "dataset": DATASET_NAME,
        "data_kind": "real crowdsourced labelled utterances",
        "source_repo": SOURCE_REPO_URL,
        "source_commit": SOURCE_COMMIT,
        "download_url": DOWNLOAD_URL,
        "licence": LICENCE,
        "licence_url": LICENCE_URL,
        "attribution": ATTRIBUTION,
        "file": "data_full.json",
        "local_path": "data/raw/nlp_real/data_full.json",
        "local_path_note": (
            "Downloaded locally, gitignored via data/raw/. "
            "Do not commit the dataset file."),
        "bytes": byte_count,
        "sha256": sha256,
        "official_splits": {
            "train": "15000 in-scope, 150 intents",
            "val": "3000 in-scope, 150 intents",
            "test": "4500 in-scope, 150 intents, held out",
            "oos_train": "100 out-of-scope",
            "oos_val": "100 out-of-scope",
            "oos_test": "1000 out-of-scope, held out",
        },
    }


def download(destination=DEFAULT_DATA_PATH, force=False):
    destination = Path(destination)
    if destination.exists() and not force:
        sha256 = verify_checksum(destination)
        print(f"Already present and verified: {destination}")
        print(f"SHA256: {sha256}")
        return destination
    print(f"Downloading {DOWNLOAD_URL}")
    request = urllib.request.Request(
        DOWNLOAD_URL, headers={"User-Agent": "nlp-real-download"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    sha256 = hashlib.sha256(payload).hexdigest()
    if sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"SHA256 mismatch after download: got {sha256}, "
            f"expected {EXPECTED_SHA256}. Nothing was written.")
    if len(payload) != EXPECTED_BYTES:
        raise ValueError(
            f"Byte count mismatch after download: got "
            f"{len(payload)}, expected {EXPECTED_BYTES}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    print(f"Wrote {destination} ({len(payload)} bytes)")
    print(f"SHA256 verified: {sha256}")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download and verify the CLINC150 dataset.")
    parser.add_argument("--output", default=str(DEFAULT_DATA_PATH),
                        help="Destination path for data_full.json")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if a verified file "
                             "already exists")
    parser.add_argument("--check-only", action="store_true",
                        help="Only verify the existing file and "
                             "print split sizes")
    parser.add_argument("--write-manifest", action="store_true",
                        help="Write dataset_manifest.json next to "
                             "this script")
    args = parser.parse_args(argv)

    if args.check_only:
        sha256 = verify_checksum(args.output)
        print(f"Verified {args.output}")
        print(f"SHA256: {sha256}")
    else:
        download(args.output, force=args.force)

    splits = load_splits(args.output)
    summary = split_summary(splits)
    for name in ("train", "val", "test",
                 "oos_train", "oos_val", "oos_test"):
        entry = summary[name]
        print(f"{name}: {entry['size']} examples, "
              f"{entry['class_count']} classes, "
              f"{entry['min_per_class']} to "
              f"{entry['max_per_class']} per class")

    if args.write_manifest:
        byte_count = Path(args.output).stat().st_size
        MANIFEST_PATH.write_text(
            json.dumps(manifest_dict(EXPECTED_SHA256, byte_count),
                       indent=2) + "\n",
            encoding="utf-8")
        print(f"Wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
