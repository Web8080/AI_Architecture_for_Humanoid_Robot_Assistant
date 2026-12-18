"""
Title: MLOps Command Line Interface
Author: Victor Ibhafidon

One CLI for the lightweight MLOps layer:

    python -m mlops.cli bootstrap
    python -m mlops.cli experiments list|show|compare
    python -m mlops.cli registry list|show|promote|rollback
    python -m mlops.cli data list|verify
    python -m mlops.cli monitor demo|check
    python -m mlops.cli pipeline smoke|<model> [--dry-run]

Monitor demo uses the real CLINC150 held-out test utterances as
the reference window and the real out-of-scope test utterances as
the shifted window, downloaded and checksum verified first. Both
are real held-out data, labelled in the report.
"""

import argparse
import json
import sys

import numpy as np

from mlops.bootstrap import bootstrap
from mlops.common import REPO_ROOT
from mlops.experiments.tracker import (compare_runs, find_run,
                                       load_runs)
from mlops.monitoring.drift import (confidence_report,
                                    timed_confidences, write_report)
from mlops.pipelines.pipeline import run_pipeline, smoke
from mlops.registry.registry import (evaluate_gates, get_model,
                                     load_registry, promote, rollback,
                                     save_registry)
from mlops.versioning.manifests import load_manifests, verify_all


def _print(data):
    print(json.dumps(data, indent=2, default=str))


def cmd_experiments(args):
    if args.action == "list":
        for run in load_runs():
            print(f"{run['run_name']}  {run['run_id']}  "
                  f"{run['model']}  {run['source']}")
        return 0
    if args.action == "show":
        run = find_run(args.target)
        if run is None:
            print(f"No run found: {args.target}")
            return 1
        _print(run)
        return 0
    if args.action == "compare":
        left, right = find_run(args.target), find_run(args.other)
        if left is None or right is None:
            print("Both runs must exist to compare.")
            return 1
        print(f"{'metric':70s} {'left':>12s} {'right':>12s} "
              f"{'delta':>12s}")
        for row in compare_runs(left, right):
            def fmt(value):
                return f"{value:12.4f}" if value is not None \
                    else f"{'-':>12s}"
            print(f"{row['metric'][:70]:70s} {fmt(row['left'])} "
                  f"{fmt(row['right'])} {fmt(row['delta'])}")
        return 0
    return 1


def cmd_registry(args):
    registry = load_registry()
    if args.action == "list":
        for model in registry["models"]:
            for entry in model["versions"]:
                print(f"{model['name']}  {entry['version']}  "
                      f"{entry['stage']}  gates="
                      f"{entry.get('gate_status')}")
        return 0
    if args.action == "show":
        _print(get_model(registry, args.target))
        return 0
    if args.action == "check":
        model = get_model(registry, args.target)
        entry = model["versions"][-1]
        gates = evaluate_gates(args.target, entry,
                               tests_passed=not args.tests_failed)
        _print({"model": args.target, "version": entry["version"],
                "gates": gates,
                "all_passed": all(g["passed"] for g in gates)})
        return 0 if all(g["passed"] for g in gates) else 1
    if args.action == "promote":
        ok, gates = promote(registry, args.target, args.version,
                            to_stage=args.stage,
                            tests_passed=not args.tests_failed)
        save_registry(registry)
        _print({"promoted": ok, "model": args.target,
                "version": args.version, "stage": args.stage,
                "gates": gates})
        return 0 if ok else 1
    if args.action == "rollback":
        version = rollback(registry, args.target)
        save_registry(registry)
        print(f"Rolled back {args.target} to production {version}")
        return 0
    return 1


def cmd_data(args):
    if args.action == "list":
        for manifest in load_manifests():
            print(f"{manifest['name']}  {manifest['version']}  "
                  f"{manifest['kind']}  {manifest['licence']}")
        return 0
    passed, results = verify_all()
    _print(results)
    return 0 if passed else 1


def _clinc_confidences():
    """Real held-out confidences: in-scope test vs out-of-scope."""
    from training.nlp_real.download import download
    from training.nlp_real.dataset import load_splits
    from training.nlp_real.predict import RealIntentClassifier
    download()
    splits = load_splits()
    classifier = RealIntentClassifier()
    test_texts = splits["test"][0][:1000]
    oos_texts = splits["oos_test"][0][:1000]
    predict = lambda text: classifier.predict(text)[1]  # noqa: E731
    ref_conf, ref_lat = timed_confidences(predict, test_texts)
    cur_conf, cur_lat = timed_confidences(predict, oos_texts)
    return ref_conf, ref_lat, cur_conf, cur_lat


def cmd_monitor(args):
    if args.action == "check":
        rng = np.random.default_rng(42)
        reference = np.clip(rng.normal(0.85, 0.08, 500), 0, 1)
        current = np.clip(rng.normal(0.85, 0.08, 500), 0, 1)
        report = confidence_report(reference, current)
        report["note"] = ("CI smoke check on synthetic stable "
                          "windows, seed 42. Not model evidence.")
        _print(report)
        return 0 if report["status"] == "ok" else 1
    ref_conf, ref_lat, cur_conf, cur_lat = _clinc_confidences()
    report = confidence_report(
        ref_conf, cur_conf, reference_latency_ms=ref_lat,
        current_latency_ms=cur_lat, latency_budget_ms=10.0)
    report["reference"] = ("CLINC150 in-scope held-out test, "
                           "first 1000 utterances, real data")
    report["current"] = ("CLINC150 out-of-scope held-out test, "
                         "1000 utterances, real data, shifted "
                         "distribution by design")
    report["note"] = ("Drift demo on real held-out data. The "
                      "out-of-scope window is a genuine "
                      "distribution shift, so an alert is the "
                      "correct monitoring outcome.")
    json_path, md_path = write_report(report, "clinc150_drift_demo")
    _print(report)
    print(f"Wrote {json_path} and {md_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="MLOps CLI")
    sub = parser.add_subparsers(dest="group", required=True)
    sub.add_parser("bootstrap")
    exp = sub.add_parser("experiments")
    exp.add_argument("action", choices=["list", "show", "compare"])
    exp.add_argument("target", nargs="?")
    exp.add_argument("other", nargs="?")
    reg = sub.add_parser("registry")
    reg.add_argument("action",
                     choices=["list", "show", "check", "promote",
                              "rollback"])
    reg.add_argument("target", nargs="?")
    reg.add_argument("version", nargs="?", default="1.0.0")
    reg.add_argument("--stage", default="production")
    reg.add_argument("--tests-failed", action="store_true",
                     help="record the test gate as failed")
    data = sub.add_parser("data")
    data.add_argument("action", choices=["list", "verify"])
    mon = sub.add_parser("monitor")
    mon.add_argument("action", choices=["demo", "check"])
    pipe = sub.add_parser("pipeline")
    pipe.add_argument("model", nargs="?", default="smoke")
    pipe.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.group == "bootstrap":
        _print(bootstrap())
        return 0
    if args.group == "experiments":
        return cmd_experiments(args)
    if args.group == "registry":
        return cmd_registry(args)
    if args.group == "data":
        return cmd_data(args)
    if args.group == "monitor":
        return cmd_monitor(args)
    if args.group == "pipeline":
        report = smoke() if args.model == "smoke" else run_pipeline(
            args.model, dry_run=args.dry_run)
        _print(report)
        return 0 if report["passed"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
