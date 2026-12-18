"""
Title: Dataset Versioning Manifests
Author: Victor Ibhafidon

Dataset versioning with the same concepts as DVC: each dataset
version is a committed manifest in mlops/versioning/manifests/
recording source URL, licence, download script, SHA256, split
sizes, seed and version tag. Dataset files themselves stay out of
git. The verify command checks manifest integrity and, when the
data is present locally, file checksums.

Upgrade path: when dataset size or team size outgrows manifests,
adopt DVC with a remote store. Each manifest here maps one to one
to a .dvc file: source becomes the DVC remote, sha256 becomes the
DVC hash, version tag becomes the git tag. No code change in the
training pipelines is needed because they already read manifests.
"""

from pathlib import Path

from mlops.common import (MANIFESTS_DIR, REPO_ROOT, read_json,
                          sha256_file)

REQUIRED_FIELDS = ("name", "version", "kind", "source_url",
                   "licence", "download_script", "seed", "splits")


def load_manifests(manifests_dir=None):
    """Load every dataset manifest, sorted by name."""
    manifests_dir = Path(manifests_dir) if manifests_dir else MANIFESTS_DIR
    manifests = []
    for path in sorted(manifests_dir.glob("*.json")):
        data = read_json(path)
        data["_manifest_path"] = str(path.relative_to(REPO_ROOT)) \
            if path.is_relative_to(REPO_ROOT) else str(path)
        manifests.append(data)
    return manifests


def verify_manifest(manifest, check_local_files=True):
    """Verify one manifest. Returns a list of check results.

    Checks required fields, that the download script exists, and
    the SHA256 of any local file the manifest pins. Missing local
    data is reported as not_present, not a failure, because data
    files are deliberately not committed.
    """
    checks = []
    for field in REQUIRED_FIELDS:
        checks.append({
            "check": f"field present: {field}",
            "passed": field in manifest and manifest[field] not in
            (None, "", {}),
        })
    script = manifest.get("download_script")
    if script and not script.startswith("generated"):
        checks.append({
            "check": f"download script exists: {script}",
            "passed": (REPO_ROOT / script).exists(),
        })
    local = manifest.get("local_file")
    expected = manifest.get("sha256")
    if local and expected and check_local_files:
        path = REPO_ROOT / local
        if path.exists():
            actual = sha256_file(path)
            checks.append({
                "check": f"local file sha256: {local}",
                "passed": actual == expected, "measured": actual,
            })
        else:
            checks.append({
                "check": f"local file sha256: {local}",
                "passed": True, "status": "not_present",
                "note": "data not downloaded locally, manifest only",
            })
    return checks


def verify_all(manifests_dir=None):
    """Verify every manifest. Returns (all_passed, per-manifest)."""
    results = {}
    all_passed = True
    for manifest in load_manifests(manifests_dir):
        checks = verify_manifest(manifest)
        passed = all(c["passed"] for c in checks)
        all_passed = all_passed and passed
        results[manifest.get("name", "unknown")] = {
            "version": manifest.get("version"),
            "passed": passed, "checks": checks,
        }
    return all_passed, results
