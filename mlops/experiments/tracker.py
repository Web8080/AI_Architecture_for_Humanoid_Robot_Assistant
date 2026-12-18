"""
Title: Experiment Run Tracker
Author: Victor Ibhafidon

Lightweight experiment tracking with the same concepts as MLflow:
each training run records params, metrics, dataset version, seed,
git commit, artifact checksums and timestamps as one JSON line in
mlops/experiments/runs.jsonl. No server, no extra dependency.
Backfilled records for phase 1 and 2 models are marked as
backfilled with their source evaluation file, never presented as
live-tracked runs.
"""

import json
import uuid
from pathlib import Path

from mlops.common import (REPO_ROOT, RUNS_PATH, flatten_metrics,
                          git_commit, read_json, rel, sha256_file,
                          utc_now)

# Existing models and the evaluation files their metrics come from.
BACKFILL_SOURCES = [
    {
        "run_name": "cv-safety-synthetic-v1",
        "model": "cv_safety_synthetic",
        "metrics_file": "evaluation/results/cv_safety_metrics.json",
        "artifact": "models/vision/safety_scene_classifier.npz",
        "dataset_version": "synthetic-scenes-seed42-v1",
        "seed": 42,
        "params": {"model_type": "logistic_regression", "C": 0.05,
                   "images_per_class": 400},
    },
    {
        "run_name": "nlp-intent-synthetic-v1",
        "model": "nlp_intent_synthetic",
        "metrics_file": "evaluation/results/nlp_intent_metrics.json",
        "artifact": "models/nlp/intent_classifier.npz",
        "dataset_version": "synthetic-intents-seed42-v1",
        "seed": 42,
        "params": {"model_type": "tfidf_logistic_regression",
                   "selected_C": 5.0},
    },
    {
        "run_name": "cv-person-real-v1",
        "model": "cv_person_real",
        "metrics_file": "evaluation/results/cv_real_metrics.json",
        "artifact": "models/vision/person_window_real_classifier.npz",
        "dataset_version": "open-images-person-window-seed42-v1",
        "seed": 42,
        "params": {"model_type": "hog_colour_logistic_regression",
                   "chosen_threshold": 0.39},
    },
    {
        "run_name": "nlp-clinc150-real-v1",
        "model": "nlp_clinc150_real",
        "metrics_file": "evaluation/results/nlp_real_metrics.json",
        "artifact": "models/nlp/clinc150_intent_classifier.npz",
        "dataset_version": "clinc150-official-splits-v1",
        "seed": 42,
        "params": {"model_type": "tfidf_logistic_regression",
                   "selected_C": 20.0, "chosen_threshold": 0.16},
    },
]


def log_run(run_name, model, params, metrics, dataset_version,
            seed, artifact=None, source="live", runs_path=None):
    """Append one run record and return it."""
    runs_path = Path(runs_path) if runs_path else RUNS_PATH
    record = {
        "run_id": uuid.uuid4().hex[:12],
        "run_name": run_name,
        "model": model,
        "source": source,
        "timestamp_utc": utc_now(),
        "git_commit": git_commit(),
        "dataset_version": dataset_version,
        "seed": seed,
        "params": params or {},
        "metrics": flatten_metrics(metrics or {}),
        "artifact": None,
    }
    if artifact:
        artifact_path = REPO_ROOT / artifact
        record["artifact"] = {
            "path": rel(artifact_path),
            "sha256": (sha256_file(artifact_path)
                       if artifact_path.exists() else None),
            "bytes": (artifact_path.stat().st_size
                      if artifact_path.exists() else None),
        }
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    with open(runs_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def load_runs(runs_path=None):
    """Load all run records, oldest first."""
    runs_path = Path(runs_path) if runs_path else RUNS_PATH
    if not runs_path.exists():
        return []
    runs = []
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            runs.append(json.loads(line))
    return runs


def find_run(identifier, runs_path=None):
    """Find a run by run_id or run_name, latest match wins."""
    matches = [r for r in load_runs(runs_path)
               if r["run_id"] == identifier
               or r["run_name"] == identifier]
    return matches[-1] if matches else None


def compare_runs(left, right):
    """Return metric rows present in either run, with the delta."""
    keys = sorted(set(left["metrics"]) | set(right["metrics"]))
    rows = []
    for key in keys:
        a = left["metrics"].get(key)
        b = right["metrics"].get(key)
        rows.append({
            "metric": key, "left": a, "right": b,
            "delta": (b - a) if a is not None and b is not None else None,
        })
    return rows


def backfill(runs_path=None, force=False):
    """Create backfilled run records from existing evaluation files.

    Skips run names already present unless force is set. Metrics
    come only from the committed evaluation JSON files.
    """
    existing = {r["run_name"] for r in load_runs(runs_path)}
    created = []
    for spec in BACKFILL_SOURCES:
        if spec["run_name"] in existing and not force:
            continue
        metrics = read_json(REPO_ROOT / spec["metrics_file"])
        record = log_run(
            run_name=spec["run_name"], model=spec["model"],
            params=spec["params"], metrics=metrics,
            dataset_version=spec["dataset_version"], seed=spec["seed"],
            artifact=spec["artifact"],
            source=f"backfilled:{spec['metrics_file']}",
            runs_path=runs_path)
        created.append(record)
    return created


def log_training_run(model, metrics, dataset_version, seed,
                     artifact, params=None):
    """Best-effort hook for training pipelines.

    Tracking must never break training, so failures are reported
    as a printed warning and swallowed.
    """
    try:
        record = log_run(
            run_name=f"{model}-{utc_now()[:10]}", model=model,
            params=params or {}, metrics=metrics,
            dataset_version=dataset_version, seed=seed,
            artifact=artifact, source="live")
        print(f"MLOps run logged: {record['run_name']} "
              f"({record['run_id']})")
        return record
    except Exception as exc:  # tracking is observability, not safety
        print(f"WARNING: MLOps run logging failed: {exc}")
        return None
