"""
Title: Drift And Performance Monitoring
Author: Victor Ibhafidon

Input drift, prediction confidence and latency monitoring for the
trained models. Drift is measured with population stability index
(PSI) and a two-sample Kolmogorov-Smirnov style statistic on
confidence distributions, computed with numpy only.

Alert thresholds: PSI below 0.10 stable, 0.10 to 0.25 moderate
drift, above 0.25 major drift. Mean confidence drop above 0.10
against the reference window alerts. Latency p95 above the
documented budget alerts. A drift alert never changes robot
behaviour by itself: it raises a report for a human, and the
Mobility Safety Gate keeps carrying movement safety.
"""

import time

import numpy as np

from mlops.common import REPORTS_DIR, utc_now, write_json

PSI_MODERATE = 0.10
PSI_MAJOR = 0.25
CONFIDENCE_DROP_ALERT = 0.10


def population_stability_index(reference, current, bins=10):
    """PSI between two samples using reference quantile bins."""
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    eps = 1e-6
    ref_pct = ref_counts / max(len(reference), 1) + eps
    cur_pct = cur_counts / max(len(current), 1) + eps
    return float(np.sum((cur_pct - ref_pct)
                        * np.log(cur_pct / ref_pct)))


def ks_statistic(reference, current):
    """Two-sample Kolmogorov-Smirnov D statistic."""
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    current = np.sort(np.asarray(current, dtype=np.float64))
    grid = np.concatenate([reference, current])
    ref_cdf = np.searchsorted(reference, grid, side="right") \
        / len(reference)
    cur_cdf = np.searchsorted(current, grid, side="right") \
        / len(current)
    return float(np.max(np.abs(ref_cdf - cur_cdf)))


def drift_level(psi):
    """Map a PSI value to stable, moderate or major."""
    if psi > PSI_MAJOR:
        return "major"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"


def confidence_report(reference_conf, current_conf,
                      reference_latency_ms=None,
                      current_latency_ms=None,
                      latency_budget_ms=None):
    """Build a drift and performance report from two windows."""
    reference_conf = np.asarray(reference_conf, dtype=np.float64)
    current_conf = np.asarray(current_conf, dtype=np.float64)
    psi = population_stability_index(reference_conf, current_conf)
    report = {
        "timestamp_utc": utc_now(),
        "reference_size": int(len(reference_conf)),
        "current_size": int(len(current_conf)),
        "psi": psi,
        "drift_level": drift_level(psi),
        "ks_statistic": ks_statistic(reference_conf, current_conf),
        "reference_mean_confidence": float(reference_conf.mean()),
        "current_mean_confidence": float(current_conf.mean()),
        "mean_confidence_drop": float(reference_conf.mean()
                                      - current_conf.mean()),
        "alerts": [],
    }
    if report["drift_level"] != "stable":
        report["alerts"].append(
            f"confidence drift {report['drift_level']}: "
            f"PSI {psi:.4f}")
    if report["mean_confidence_drop"] > CONFIDENCE_DROP_ALERT:
        report["alerts"].append(
            "mean confidence drop "
            f"{report['mean_confidence_drop']:.4f} above "
            f"{CONFIDENCE_DROP_ALERT}")
    if reference_latency_ms is not None and current_latency_ms:
        ref = np.asarray(reference_latency_ms, dtype=np.float64)
        cur = np.asarray(current_latency_ms, dtype=np.float64)
        report["latency"] = {
            "reference_p95_ms": float(np.quantile(ref, 0.95)),
            "current_p95_ms": float(np.quantile(cur, 0.95)),
            "current_mean_ms": float(cur.mean()),
            "budget_ms": latency_budget_ms,
        }
        if latency_budget_ms and \
                report["latency"]["current_p95_ms"] > latency_budget_ms:
            report["alerts"].append(
                "latency p95 above budget: "
                f"{report['latency']['current_p95_ms']:.3f} ms "
                f"over {latency_budget_ms} ms")
    report["status"] = "alert" if report["alerts"] else "ok"
    return report


def timed_confidences(predict_confidence, samples):
    """Return (confidences, latencies_ms) for a predict callable."""
    confidences, latencies = [], []
    for sample in samples:
        start = time.perf_counter()
        confidences.append(float(predict_confidence(sample)))
        latencies.append((time.perf_counter() - start) * 1000.0)
    return confidences, latencies


def write_report(report, name):
    """Write a monitoring report JSON and markdown summary."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / f"{name}.json"
    md_path = REPORTS_DIR / f"{name}.md"
    write_json(json_path, report)
    lines = [
        f"# Monitoring report: {name}",
        "",
        "Author: Victor Ibhafidon",
        "",
        f"Generated: {report['timestamp_utc']}",
        f"Status: {report['status']}",
        "",
        f"- Reference window: {report.get('reference', 'n/a')} "
        f"({report['reference_size']} samples)",
        f"- Current window: {report.get('current', 'n/a')} "
        f"({report['current_size']} samples)",
        f"- PSI: {report['psi']:.4f} ({report['drift_level']})",
        f"- KS statistic: {report['ks_statistic']:.4f}",
        "- Mean confidence: "
        f"{report['reference_mean_confidence']:.4f} reference, "
        f"{report['current_mean_confidence']:.4f} current, drop "
        f"{report['mean_confidence_drop']:.4f}",
    ]
    if "latency" in report:
        lat = report["latency"]
        lines.append(
            f"- Latency p95: {lat['reference_p95_ms']:.3f} ms "
            f"reference, {lat['current_p95_ms']:.3f} ms current")
    lines.append("")
    lines.append("Alerts:")
    lines.extend(f"- {a}" for a in report["alerts"]) \
        if report["alerts"] else lines.append("- none")
    lines.append("")
    lines.append(report.get("note", ""))
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
