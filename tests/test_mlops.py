"""
Title: MLOps Layer Tests
Author: Victor Ibhafidon

Tests for experiment tracking, registry promotion gates including
the blocked CLINC150 promotion, rollback, dataset manifest
verification, drift detection and pipeline smoke mode. The real
registry and runs store are never mutated: copies and temporary
paths are used.
"""

import numpy as np
import pytest

from mlops.experiments.tracker import (backfill, compare_runs,
                                       find_run, load_runs, log_run)
from mlops.monitoring.drift import (confidence_report, drift_level,
                                    ks_statistic,
                                    population_stability_index)
from mlops.pipelines.pipeline import run_pipeline, smoke
from mlops.registry.registry import (copy_registry, evaluate_gates,
                                     get_model, load_registry,
                                     promote, rollback)
from mlops.versioning.manifests import load_manifests, verify_all


def test_log_and_load_run(tmp_path):
    path = tmp_path / "runs.jsonl"
    record = log_run("test-run", "cv_person_real", {"C": 1.0},
                     {"test": {"accuracy": 0.9}}, "data-v1", 42,
                     artifact="models/vision/"
                              "person_window_real_classifier.npz",
                     runs_path=path)
    runs = load_runs(path)
    assert len(runs) == 1
    assert runs[0]["run_id"] == record["run_id"]
    assert runs[0]["metrics"]["test.accuracy"] == 0.9
    assert runs[0]["artifact"]["sha256"]
    assert find_run("test-run", path)["model"] == "cv_person_real"


def test_backfill_marks_source_and_is_idempotent(tmp_path):
    path = tmp_path / "runs.jsonl"
    created = backfill(runs_path=path)
    assert len(created) == 4
    assert all(r["source"].startswith("backfilled:")
               for r in created)
    assert backfill(runs_path=path) == []
    assert len(load_runs(path)) == 4


def test_compare_runs_delta():
    left = {"metrics": {"a": 0.8, "b": 1.0}}
    right = {"metrics": {"a": 0.9, "c": 2.0}}
    rows = {r["metric"]: r for r in compare_runs(left, right)}
    assert rows["a"]["delta"] == pytest.approx(0.1)
    assert rows["b"]["right"] is None
    assert rows["c"]["left"] is None


def test_registry_has_four_models_and_blocked_nlp():
    registry = load_registry()
    names = [m["name"] for m in registry["models"]]
    assert names == ["cv_safety_synthetic", "nlp_intent_synthetic",
                     "cv_person_real", "nlp_clinc150_real"]
    nlp = get_model(registry, "nlp_clinc150_real")["versions"][0]
    assert nlp["gate_status"] == "blocked"
    assert nlp["stage"] == "candidate"
    failed = [g for g in nlp["gate_results"] if not g["passed"]]
    assert len(failed) == 1
    assert "oos_recall" in failed[0]["gate"]


def test_blocked_promotion_is_recorded_and_stage_unchanged():
    registry = copy_registry(load_registry())
    ok, gates = promote(registry, "nlp_clinc150_real", "1.0.0")
    assert ok is False
    entry = get_model(registry, "nlp_clinc150_real")["versions"][0]
    assert entry["stage"] == "candidate"
    assert entry["promotion_history"][-1]["result"] == "blocked"
    assert any(not g["passed"] for g in gates)


def test_promotion_and_rollback():
    registry = copy_registry(load_registry())
    ok, _ = promote(registry, "cv_person_real", "1.0.0")
    assert ok is True
    model = get_model(registry, "cv_person_real")
    assert model["production_version"] == "1.0.0"
    # Add a second version, promote it, then roll back.
    import copy as _copy
    v2 = _copy.deepcopy(model["versions"][0])
    v2["version"] = "1.1.0"
    v2["stage"] = "candidate"
    model["versions"].append(v2)
    ok, _ = promote(registry, "cv_person_real", "1.1.0")
    assert ok is True
    assert model["versions"][0]["stage"] == "archived"
    assert rollback(registry, "cv_person_real") == "1.0.0"
    assert model["production_version"] == "1.0.0"
    assert model["versions"][0]["stage"] == "production"


def test_promotion_blocked_when_tests_failed():
    registry = copy_registry(load_registry())
    ok, gates = promote(registry, "cv_person_real", "1.0.0",
                        tests_passed=False)
    assert ok is False
    assert any("test suite" in g["gate"] and not g["passed"]
               for g in gates)


def test_checksum_gate_catches_tampered_registry():
    registry = copy_registry(load_registry())
    entry = get_model(registry, "cv_person_real")["versions"][0]
    entry["artifact_sha256"] = "0" * 64
    gates = evaluate_gates("cv_person_real", entry)
    assert any("matches registry" in g["gate"] and not g["passed"]
               for g in gates)


def test_dataset_manifests_verify():
    manifests = load_manifests()
    assert len(manifests) == 4
    passed, results = verify_all()
    assert passed, results
    clinc = [m for m in manifests if m["name"] == "clinc150"][0]
    assert clinc["splits"]["test"] == 4500
    assert clinc["sha256"].startswith("36923c37")


def test_drift_stable_vs_shifted():
    rng = np.random.default_rng(42)
    reference = np.clip(rng.normal(0.85, 0.08, 1000), 0, 1)
    stable = np.clip(rng.normal(0.85, 0.08, 1000), 0, 1)
    shifted = np.clip(rng.normal(0.30, 0.15, 1000), 0, 1)
    assert population_stability_index(reference, stable) < 0.10
    assert population_stability_index(reference, shifted) > 0.25
    assert drift_level(0.05) == "stable"
    assert drift_level(0.20) == "moderate"
    assert drift_level(0.50) == "major"
    assert ks_statistic(reference, shifted) > 0.5
    report = confidence_report(reference, shifted,
                               current_latency_ms=[20.0] * 10,
                               reference_latency_ms=[1.0] * 10,
                               latency_budget_ms=10.0)
    assert report["status"] == "alert"
    assert len(report["alerts"]) >= 2
    ok = confidence_report(reference, stable)
    assert ok["status"] == "ok"


def test_pipeline_smoke_and_dry_run():
    report = smoke()
    assert report["passed"] is True
    dry = run_pipeline("nlp_clinc150_real", dry_run=True)
    assert dry["passed"] is True
    assert dry["mode"] == "dry-run"
    with pytest.raises(ValueError):
        run_pipeline("no_such_model", dry_run=True)
