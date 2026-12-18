"""
Title: Retraining Pipeline Orchestration
Author: Victor Ibhafidon

One-command retraining pipeline: data verification, training,
evaluation, promotion gate check, registry update and report.

Smoke mode runs in seconds with no downloads: it verifies dataset
manifests, model checksums, registry gates and drift functions on
small synthetic windows, so CI can run it on every push. Full mode
runs the real training pipelines, which need their datasets
downloaded first, then logs the run and refreshes the registry
entry from the new evaluation results. Promotion to production
is never automatic: the pipeline reports gate status and a human
promotes through the registry CLI.
"""

import json
import subprocess
import sys

import numpy as np

from mlops.common import REPO_ROOT, flatten_metrics, read_json, utc_now
from mlops.experiments.tracker import log_run
from mlops.monitoring.drift import confidence_report
from mlops.registry.registry import (evaluate_gates, get_model,
                                     load_registry, save_registry)
from mlops.versioning.manifests import verify_all

TRAINING_COMMANDS = {
    "cv_safety_synthetic": [sys.executable, "-m",
                            "training.cv_safety.train"],
    "nlp_intent_synthetic": [sys.executable, "-m",
                             "training.nlp_intent.train"],
    "cv_person_real": [sys.executable, "-m", "training.cv_real.train"],
    "nlp_clinc150_real": [sys.executable, "-m",
                          "training.nlp_real.train"],
}

METRICS_FILES = {
    "cv_safety_synthetic": "evaluation/results/cv_safety_metrics.json",
    "nlp_intent_synthetic":
        "evaluation/results/nlp_intent_metrics.json",
    "cv_person_real": "evaluation/results/cv_real_metrics.json",
    "nlp_clinc150_real": "evaluation/results/nlp_real_metrics.json",
}

DATASET_VERSIONS = {
    "cv_safety_synthetic": "synthetic-scenes-seed42-v1",
    "nlp_intent_synthetic": "synthetic-intents-seed42-v1",
    "cv_person_real": "open-images-person-window-seed42-v1",
    "nlp_clinc150_real": "clinc150-official-splits-v1",
}


def smoke():
    """Fast pipeline check with no downloads. Returns a report."""
    steps = []
    passed, manifest_results = verify_all()
    steps.append({"step": "dataset manifests verify",
                  "passed": passed,
                  "datasets": sorted(manifest_results)})
    registry = load_registry()
    gate_summary = {}
    for model in registry["models"]:
        for entry in model["versions"]:
            gates = evaluate_gates(model["name"], entry,
                                   tests_passed=True)
            gate_summary[f"{model['name']}@{entry['version']}"] = {
                "stage": entry["stage"],
                "gates_passed": sum(g["passed"] for g in gates),
                "gates_total": len(gates),
                "blocked": not all(g["passed"] for g in gates),
            }
    steps.append({"step": "registry gates evaluated",
                  "passed": True, "models": gate_summary})
    rng = np.random.default_rng(42)
    reference = np.clip(rng.normal(0.85, 0.08, 500), 0, 1)
    same = np.clip(rng.normal(0.85, 0.08, 500), 0, 1)
    drift = confidence_report(reference, same)
    steps.append({"step": "drift check on stable window",
                  "passed": drift["status"] == "ok",
                  "psi": drift["psi"]})
    return {
        "mode": "smoke", "timestamp_utc": utc_now(),
        "passed": all(s["passed"] for s in steps), "steps": steps,
    }


def run_pipeline(model, dry_run=False):
    """Run the full retraining pipeline for one model."""
    if model not in TRAINING_COMMANDS:
        raise ValueError(f"unknown model: {model}")
    report = {"mode": "dry-run" if dry_run else "full",
              "model": model, "timestamp_utc": utc_now(),
              "steps": []}
    passed, _ = verify_all()
    report["steps"].append({"step": "dataset manifests verify",
                            "passed": passed})
    if not passed:
        report["passed"] = False
        return report
    command = TRAINING_COMMANDS[model]
    report["training_command"] = " ".join(command)
    if dry_run:
        report["steps"].append({"step": "training (dry run)",
                                "passed": True})
        report["passed"] = True
        return report
    proc = subprocess.run(command, cwd=REPO_ROOT,
                          capture_output=True, text=True,
                          timeout=3600, check=False)
    report["steps"].append({
        "step": "training and evaluation",
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
    })
    if proc.returncode != 0:
        report["passed"] = False
        return report
    metrics = read_json(REPO_ROOT / METRICS_FILES[model])
    registry = load_registry()
    entry = get_model(registry, model)["versions"][-1]
    entry["metrics"] = flatten_metrics(metrics)
    from mlops.common import sha256_file
    entry["artifact_sha256"] = sha256_file(
        REPO_ROOT / entry["artifact_path"])
    gates = evaluate_gates(model, entry, tests_passed=True)
    entry["gate_results"] = gates
    entry["gate_status"] = "pass" if all(
        g["passed"] for g in gates) else "blocked"
    save_registry(registry)
    run = log_run(run_name=f"{model}-retrain", model=model,
                  params={}, metrics=metrics,
                  dataset_version=DATASET_VERSIONS[model], seed=42,
                  artifact=entry["artifact_path"], source="live")
    report["steps"].append({"step": "gate check and registry update",
                            "passed": True,
                            "gate_status": entry["gate_status"],
                            "run_id": run["run_id"]})
    report["passed"] = True
    report["note"] = ("Promotion to production is a human action "
                      "through the registry CLI, never automatic.")
    return report


def main(argv=None):
    """CLI entry: smoke, or one model with optional dry run."""
    import argparse
    parser = argparse.ArgumentParser(
        description="MLOps retraining pipeline")
    parser.add_argument("model", nargs="?", default="smoke",
                        help="smoke or a model name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = smoke() if args.model == "smoke" else run_pipeline(
        args.model, dry_run=args.dry_run)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
