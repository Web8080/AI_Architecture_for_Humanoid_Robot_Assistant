"""
Title: Model Registry With Promotion Gates
Author: Victor Ibhafidon

Versioned model registry in mlops/registry/registry.json with the
same concepts as the MLflow model registry: versions, stages
(candidate, staging, production, archived), metrics, dataset,
artifact checksum, model card and promotion history.

Promotion to production is gated. Every gate rule must pass:
documented accuracy and safety thresholds from
docs/regulation_metrics.md, artifact SHA256 verification against
the registry and models/MANIFEST.sha256, and a recorded passing
test suite. A failed gate blocks promotion and is recorded in the
promotion history. The CLINC150 NLP model failed its
out-of-scope recall gate (0.4950 against 0.50), so it is flagged
and cannot be promoted to production until a fresh held-out
evaluation passes.
"""

import copy
from pathlib import Path

from mlops.common import (REGISTRY_PATH, REPO_ROOT, read_json, rel,
                          sha256_file, utc_now, write_json)

STAGES = ("candidate", "staging", "production", "archived")

# Gate rules per model family. Thresholds mirror
# docs/regulation_metrics.md, set before held-out evaluation.
GATE_RULES = {
    "cv_person_real": [
        ("test_metrics_at_chosen_threshold.balanced_accuracy",
         ">=", 0.65),
        ("test_metrics_at_chosen_threshold.person_recall", ">=", 0.75),
        ("test_metrics_at_chosen_threshold.roc_auc", ">=", 0.70),
        ("latency.mean_ms_per_image", "<=", 50.0),
    ],
    "nlp_clinc150_real": [
        ("test_metrics.accuracy", ">=", 0.85),
        ("test_metrics.macro_f1", ">=", 0.85),
        ("test_metrics.balanced_accuracy", ">=", 0.85),
        ("oos_test_metrics.oos_recall", ">=", 0.50),
        ("oos_test_metrics.in_scope_acceptance", ">=", 0.90),
        ("calibration.expected_calibration_error_10_bins", "<=", 0.10),
    ],
    "cv_safety_synthetic": [
        ("test_metrics.accuracy", ">=", 0.90),
        ("test_metrics.macro_f1", ">=", 0.90),
    ],
    "nlp_intent_synthetic": [
        ("test_metrics.accuracy", ">=", 0.95),
        ("test_metrics.macro_f1", ">=", 0.95),
    ],
}


def load_registry(path=None):
    """Load the registry JSON."""
    return read_json(Path(path) if path else REGISTRY_PATH)


def save_registry(registry, path=None):
    """Save the registry JSON."""
    write_json(Path(path) if path else REGISTRY_PATH, registry)


def get_model(registry, name):
    """Return one model entry or raise KeyError."""
    for model in registry["models"]:
        if model["name"] == name:
            return model
    raise KeyError(f"unknown model: {name}")


def get_version(model, version):
    """Return one version entry or raise KeyError."""
    for entry in model["versions"]:
        if entry["version"] == version:
            return entry
    raise KeyError(f"unknown version {version} for {model['name']}")


def production_version(model):
    """Return the current production version entry, or None."""
    for entry in model["versions"]:
        if entry["stage"] == "production":
            return entry
    return None


def manifest_checksums():
    """Parse models/MANIFEST.sha256 into path to digest."""
    path = REPO_ROOT / "models" / "MANIFEST.sha256"
    checksums = {}
    if not path.exists():
        return checksums
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        if digest and name:
            checksums[name.strip()] = digest.strip()
    return checksums


def evaluate_gates(model_name, entry, tests_passed=True):
    """Evaluate every promotion gate for one registry version.

    Returns a list of gate results with metric, rule, measured
    value and pass flag. Checksum and test gates are included.
    """
    results = []
    metrics = entry.get("metrics", {})
    for metric, operator, threshold in GATE_RULES.get(model_name, []):
        value = metrics.get(metric)
        if value is None:
            passed = False
        elif operator == ">=":
            passed = value >= threshold
        else:
            passed = value <= threshold
        results.append({
            "gate": f"{metric} {operator} {threshold}",
            "measured": value, "passed": bool(passed),
        })
    artifact = REPO_ROOT / entry["artifact_path"]
    actual = sha256_file(artifact) if artifact.exists() else None
    manifest = manifest_checksums()
    results.append({
        "gate": "artifact sha256 matches registry",
        "measured": actual,
        "passed": bool(actual and actual == entry["artifact_sha256"]),
    })
    results.append({
        "gate": "artifact sha256 matches models/MANIFEST.sha256",
        "measured": manifest.get(entry["artifact_path"]),
        "passed": bool(actual and manifest.get(entry["artifact_path"])
                       == actual),
    })
    results.append({
        "gate": "test suite recorded passing",
        "measured": bool(tests_passed),
        "passed": bool(tests_passed),
    })
    return results


def promote(registry, name, version, to_stage="production",
            tests_passed=True, actor="cli"):
    """Promote a version if gates pass. Returns (ok, gate_results).

    Blocked promotions are recorded in promotion history and the
    stage is left unchanged. Promoting to production archives the
    previous production version so rollback can restore it.
    """
    if to_stage not in STAGES:
        raise ValueError(f"unknown stage: {to_stage}")
    model = get_model(registry, name)
    entry = get_version(model, version)
    gates = evaluate_gates(name, entry, tests_passed=tests_passed) \
        if to_stage == "production" else []
    ok = all(g["passed"] for g in gates)
    history = {
        "timestamp_utc": utc_now(), "actor": actor,
        "from_stage": entry["stage"], "to_stage": to_stage,
        "result": "promoted" if ok else "blocked",
        "gates": gates,
    }
    entry.setdefault("promotion_history", []).append(history)
    if ok:
        if to_stage == "production":
            previous = production_version(model)
            if previous is not None and previous is not entry:
                previous["stage"] = "archived"
                previous.setdefault("promotion_history", []).append({
                    "timestamp_utc": utc_now(), "actor": actor,
                    "from_stage": "production", "to_stage": "archived",
                    "result": "archived",
                    "reason": f"superseded by {name} {version}",
                })
            model["production_version"] = version
        entry["stage"] = to_stage
    return ok, gates


def rollback(registry, name, actor="cli"):
    """Restore the most recently archived version to production.

    Returns the restored version string. Raises ValueError when
    there is no archived version to roll back to.
    """
    model = get_model(registry, name)
    archived = [v for v in model["versions"]
                if v["stage"] == "archived"]
    if not archived:
        raise ValueError(f"no archived version to roll back for {name}")
    target = archived[-1]
    current = production_version(model)
    if current is not None and current is not target:
        current["stage"] = "archived"
        current.setdefault("promotion_history", []).append({
            "timestamp_utc": utc_now(), "actor": actor,
            "from_stage": "production", "to_stage": "archived",
            "result": "archived", "reason": "rollback",
        })
    target["stage"] = "production"
    target.setdefault("promotion_history", []).append({
        "timestamp_utc": utc_now(), "actor": actor,
        "from_stage": "archived", "to_stage": "production",
        "result": "promoted", "reason": "rollback",
    })
    model["production_version"] = target["version"]
    return target["version"]


def registry_summary(registry):
    """Return one summary row per model for tables and CLIs."""
    rows = []
    for model in registry["models"]:
        prod = production_version(model)
        rows.append({
            "name": model["name"],
            "production_version": prod["version"] if prod else None,
            "versions": [
                {"version": v["version"], "stage": v["stage"],
                 "gate_status": v.get("gate_status")}
                for v in model["versions"]],
        })
    return rows


def copy_registry(registry):
    """Deep copy, used by tests so the real registry is untouched."""
    return copy.deepcopy(registry)
