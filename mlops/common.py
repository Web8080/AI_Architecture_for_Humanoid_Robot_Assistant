"""
Title: MLOps Shared Utilities
Author: Victor Ibhafidon

Shared paths, hashing, JSON handling and git helpers for the
lightweight MLOps layer. Standard library only, so every MLOps
command runs in the light environment and in CI without MLflow,
DVC or any server.
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MLOPS_ROOT = REPO_ROOT / "mlops"
RUNS_PATH = MLOPS_ROOT / "experiments" / "runs.jsonl"
REGISTRY_PATH = MLOPS_ROOT / "registry" / "registry.json"
MANIFESTS_DIR = MLOPS_ROOT / "versioning" / "manifests"
REPORTS_DIR = MLOPS_ROOT / "monitoring" / "reports"


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path) -> str:
    """Return the SHA256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path) -> str:
    """Return a repo-relative POSIX path string when possible."""
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def read_json(path):
    """Read a JSON file into Python data."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data) -> None:
    """Write JSON with stable formatting, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")


def git_commit() -> str:
    """Return the current git HEAD commit, or unknown outside git."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=10, check=False)
        value = out.stdout.strip()
        return value if out.returncode == 0 and value else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def flatten_metrics(data, prefix=""):
    """Flatten nested numeric metrics into dotted keys.

    Only int and float values are kept, booleans excluded, so run
    comparison tables stay numeric and honest.
    """
    flat = {}
    if isinstance(data, dict):
        for key in sorted(data):
            name = f"{prefix}.{key}" if prefix else str(key)
            flat.update(flatten_metrics(data[key], name))
    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        flat[prefix] = float(data)
    return flat
