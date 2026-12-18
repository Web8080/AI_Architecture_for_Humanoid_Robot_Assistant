"""
Title: NLP Intent Training and Evaluation (Synthetic Data)
Author: Victor Ibhafidon

Trains a TF-IDF (word ngrams 1 to 2) plus LogisticRegression intent
classifier on synthetic template based data with seed phrases from
the repo intent aliases. The held out test split is never used for
training or model selection. Model selection uses the validation
split only, then the final model is refit on train plus validation.

Writes a portable .npz artifact (numpy only at prediction time, no
pickle), evaluation metrics as JSON and Markdown, and a model card.
All reported numbers come from the run that writes them.

Reproduce from the repo root:
    ../venv/bin/python -m training.nlp_intent.train
"""

import json
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

try:
    from training.nlp_intent.dataset import (SEED, build_dataset,
                                             stratified_split)
    from training.nlp_intent.predict import IntentClassifier
except ImportError:  # Running as a plain script file.
    from dataset import SEED, build_dataset, stratified_split
    from predict import IntentClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "models" / "nlp" / "intent_classifier.npz"
MODEL_CARD_PATH = (REPO_ROOT / "models" / "nlp" /
                   "intent_classifier_model_card.md")
METRICS_JSON_PATH = (REPO_ROOT / "evaluation" / "results" /
                     "nlp_intent_metrics.json")
METRICS_MD_PATH = (REPO_ROOT / "evaluation" / "results" /
                   "nlp_intent_metrics.md")
REPRODUCE_COMMAND = "../venv/bin/python -m training.nlp_intent.train"
CANDIDATE_C = [0.5, 1.0, 5.0, 10.0]


def _make_vectorizer():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                           norm="l2", use_idf=True, smooth_idf=True,
                           sublinear_tf=False)


def _make_classifier(c_value):
    # scikit-learn 1.10 deprecates C in favour of alpha=1/C.
    return LogisticRegression(alpha=1.0 / c_value, max_iter=1000,
                              solver="lbfgs", random_state=SEED)


def _counts(labels):
    return dict(sorted(Counter(labels).items()))


def train_and_evaluate():
    texts, labels, info = build_dataset(seed=SEED)
    splits = stratified_split(texts, labels, seed=SEED)
    train_texts, train_labels = splits["train"]
    val_texts, val_labels = splits["validation"]
    test_texts, test_labels = splits["test"]

    # Model selection on validation only. Test stays held out.
    selection_vectorizer = _make_vectorizer()
    train_matrix = selection_vectorizer.fit_transform(train_texts)
    val_matrix = selection_vectorizer.transform(val_texts)
    validation_results = []
    for c_value in CANDIDATE_C:
        model = _make_classifier(c_value)
        model.fit(train_matrix, train_labels)
        predicted = model.predict(val_matrix)
        validation_results.append({
            "C": c_value,
            "validation_accuracy": float(
                accuracy_score(val_labels, predicted)),
            "validation_macro_f1": float(
                f1_score(val_labels, predicted, average="macro",
                         zero_division=0)),
        })
    best = max(validation_results, key=lambda r: r["validation_macro_f1"])
    best_c = best["C"]

    # Final fit on train plus validation with the selected C.
    final_texts = train_texts + val_texts
    final_labels = train_labels + val_labels
    vectorizer = _make_vectorizer()
    final_matrix = vectorizer.fit_transform(final_texts)
    classifier = _make_classifier(best_c)
    classifier.fit(final_matrix, final_labels)

    classes = [str(c) for c in classifier.classes_]
    vocabulary_by_index = sorted(vectorizer.vocabulary_.items(),
                                 key=lambda item: item[1])
    vocabulary = [term for term, _ in vocabulary_by_index]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_PATH,
        vocabulary=np.array(vocabulary),
        idf=np.asarray(vectorizer.idf_, dtype=np.float64),
        coefficients=np.asarray(classifier.coef_, dtype=np.float64),
        intercept=np.asarray(classifier.intercept_, dtype=np.float64),
        classes=np.array(classes),
        ngram_max=np.array(2),
    )

    # Evaluate the saved numpy only artifact on the held out test set,
    # so the reported metrics describe the shipped artifact exactly.
    artifact = IntentClassifier(MODEL_PATH)
    test_predicted = [artifact.predict(text)[0] for text in test_texts]

    report = classification_report(
        test_labels, test_predicted, labels=classes,
        output_dict=True, zero_division=0)
    per_class = {}
    for label in classes:
        entry = report[label]
        per_class[label] = {
            "precision": float(entry["precision"]),
            "recall": float(entry["recall"]),
            "f1": float(entry["f1-score"]),
            "support": int(entry["support"]),
        }

    matrix = confusion_matrix(test_labels, test_predicted, labels=classes)
    confused = []
    for i, true_label in enumerate(classes):
        for j, predicted_label in enumerate(classes):
            if i != j and matrix[i, j] > 0:
                confused.append({
                    "true": true_label,
                    "predicted": predicted_label,
                    "count": int(matrix[i, j]),
                })
    confused.sort(key=lambda item: (-item["count"], item["true"],
                                    item["predicted"]))

    # Inference latency per example, measured on this machine with
    # the numpy only prediction path, after a short warm up.
    for text in test_texts[:20]:
        artifact.predict(text)
    latencies_ms = []
    repeats = 3
    for _ in range(repeats):
        for text in test_texts:
            start = time.perf_counter()
            artifact.predict(text)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
    latencies_ms.sort()
    p95_index = min(len(latencies_ms) - 1,
                    int(round(0.95 * len(latencies_ms))) - 1)
    latency = {
        "mean_ms_per_example": float(statistics.fmean(latencies_ms)),
        "median_ms_per_example": float(statistics.median(latencies_ms)),
        "p95_ms_per_example": float(latencies_ms[p95_index]),
        "min_ms_per_example": float(latencies_ms[0]),
        "max_ms_per_example": float(latencies_ms[-1]),
        "measurements": len(latencies_ms),
        "repeats_over_test_set": repeats,
        "measured_on": platform.platform(),
        "python_version": platform.python_version(),
    }

    metrics = {
        "task": "NLP intent classification for humanoid robot",
        "data_kind": "synthetic",
        "dataset_description": (
            "Synthetic, template based dataset. Seed phrases are "
            "derived from the repo intent aliases in "
            "src/intent_router/router.py (underscores replaced by "
            "spaces), parsed from source with ast. All other "
            "examples are synthetic human sentence templates per "
            "canonical intent with slot fills for objects, rooms, "
            "names and times. Synthetic data only, not recorded "
            "speech and not labelled real user data."),
        "seed": SEED,
        "class_count": info["class_count"],
        "canonical_intents": info["canonical_intents"],
        "alias_count_in_router": info["alias_count"],
        "engine_intent_count_in_router": info["engine_intent_count"],
        "seed_phrase_count": info["seed_phrase_count"],
        "seed_phrase_note": (
            "Seed phrases cover the 84 router aliases plus the "
            "canonical name of the one engine only intent with no "
            "alias, object_fetch_from_location."),
        "ambiguous_examples_dropped": info["ambiguous_dropped"],
        "total_examples": info["total_examples"],
        "counts_per_class": info["counts_per_class"],
        "split": {
            "method": "stratified, fixed seed, 70/15/15",
            "train_size": len(train_texts),
            "validation_size": len(val_texts),
            "test_size": len(test_texts),
            "train_counts_per_class": _counts(train_labels),
            "validation_counts_per_class": _counts(val_labels),
            "test_counts_per_class": _counts(test_labels),
            "test_use": ("Held out. Never used in training or "
                         "model selection. Used once for the final "
                         "evaluation reported here."),
            "final_training_size": len(final_texts),
            "final_training_note": (
                "After validation based selection of C, the final "
                "model was refit on train plus validation."),
        },
        "model": {
            "type": "TF-IDF word ngrams 1 to 2 plus LogisticRegression",
            "library": "scikit-learn",
            "selected_C": best_c,
            "candidate_C_values": CANDIDATE_C,
            "validation_results": validation_results,
            "vocabulary_size": len(vocabulary),
            "artifact": "models/nlp/intent_classifier.npz",
            "artifact_contents": (
                "vocabulary, idf, coefficients, intercept, class "
                "labels, ngram_max. Prediction needs only numpy. "
                "No pickle."),
        },
        "test_metrics": {
            "accuracy": float(accuracy_score(test_labels, test_predicted)),
            "macro_f1": float(f1_score(test_labels, test_predicted,
                                       average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(test_labels, test_predicted,
                                          average="weighted",
                                          zero_division=0)),
            "per_class": per_class,
            "safety_intents": {
                label: per_class[label]
                for label in ("emergency_stop", "danger_alert",
                              "check_safety", "caution_warning")
            },
            "top_confused_pairs": confused[:10],
            "total_errors": int(sum(item["count"] for item in confused)),
        },
        "inference_latency": latency,
        "reproduce_command": REPRODUCE_COMMAND,
        "reproduce_note": "Run from the repo root.",
        "limitations": [
            "Training data is synthetic and template based, so test "
            "scores measure fit to these synthetic templates, not "
            "performance on real speech.",
            "Synthetic templates will not match the real speech "
            "distribution, vocabulary, noise, accents or phrasing "
            "of real users.",
            "Train, validation and test examples come from the same "
            "synthetic templates, so near duplicate phrasing across "
            "splits can inflate the reported scores.",
            "Retrain and re-evaluate on real labelled utterances "
            "before any deployment, especially for safety intents.",
            "Safety intents must not rely on this classifier alone. "
            "Keep deterministic safety checks and the mobility "
            "safety gate in place.",
        ],
    }

    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    METRICS_MD_PATH.write_text(_metrics_markdown(metrics),
                               encoding="utf-8")
    MODEL_CARD_PATH.write_text(_model_card_markdown(metrics),
                               encoding="utf-8")
    return metrics


def _metrics_markdown(metrics):
    test = metrics["test_metrics"]
    split = metrics["split"]
    latency = metrics["inference_latency"]
    lines = [
        "# NLP Intent Metrics (Synthetic Data)",
        "",
        "All numbers in this file were generated by the training run "
        "that wrote it. The dataset is synthetic and template based, "
        "with seed phrases derived from the repo intent aliases in "
        "`src/intent_router/router.py`. It is not recorded speech "
        "and not labelled real user data.",
        "",
        "## Dataset",
        "",
        f"- Total synthetic examples: {metrics['total_examples']}",
        f"- Classes (canonical intents): {metrics['class_count']}",
        f"- Router aliases used as seed phrases: "
        f"{metrics['alias_count_in_router']}",
        f"- Seed phrases in dataset: {metrics['seed_phrase_count']} "
        f"(84 aliases plus the canonical name of the one engine "
        f"only intent, object_fetch_from_location)",
        f"- Fixed seed: {metrics['seed']}",
        f"- Split: stratified 70/15/15, train {split['train_size']}, "
        f"validation {split['validation_size']}, test "
        f"{split['test_size']}",
        f"- Final model refit on train plus validation: "
        f"{split['final_training_size']} examples",
        "- Test split held out, never used in training or model "
        "selection. Model selection of C used validation only.",
        "",
        "Counts per class in the full synthetic dataset:",
        "",
        "| Intent | Examples | Train | Validation | Test |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in metrics["canonical_intents"]:
        lines.append(
            f"| {label} | {metrics['counts_per_class'][label]} | "
            f"{split['train_counts_per_class'][label]} | "
            f"{split['validation_counts_per_class'][label]} | "
            f"{split['test_counts_per_class'][label]} |")
    lines += [
        "",
        "## Model",
        "",
        "- TF-IDF, word ngrams 1 to 2, plus LogisticRegression "
        "(scikit-learn).",
        f"- Selected C by validation macro F1: "
        f"{metrics['model']['selected_C']}",
        f"- Vocabulary size: {metrics['model']['vocabulary_size']}",
        "- Artifact: `models/nlp/intent_classifier.npz` with "
        "vocabulary, idf, coefficients, intercept and class labels. "
        "Prediction needs only numpy. No pickle.",
        "",
        "Validation results used for model selection:",
        "",
        "| C | Validation accuracy | Validation macro F1 |",
        "| ---: | ---: | ---: |",
    ]
    for row in metrics["model"]["validation_results"]:
        lines.append(
            f"| {row['C']} | {row['validation_accuracy']:.4f} | "
            f"{row['validation_macro_f1']:.4f} |")
    lines += [
        "",
        "## Held Out Test Results",
        "",
        f"- Accuracy: {test['accuracy']:.4f}",
        f"- Macro F1: {test['macro_f1']:.4f}",
        f"- Weighted F1: {test['weighted_f1']:.4f}",
        f"- Total errors: {test['total_errors']} of "
        f"{split['test_size']}",
        "",
        "Safety intents on the held out synthetic test split:",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, entry in test["safety_intents"].items():
        lines.append(
            f"| {label} | {entry['precision']:.4f} | "
            f"{entry['recall']:.4f} | {entry['f1']:.4f} | "
            f"{entry['support']} |")
    lines += [
        "",
        "Per class results on the held out synthetic test split:",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in metrics["canonical_intents"]:
        entry = test["per_class"][label]
        lines.append(
            f"| {label} | {entry['precision']:.4f} | "
            f"{entry['recall']:.4f} | {entry['f1']:.4f} | "
            f"{entry['support']} |")
    lines += ["", "Top confused pairs (true, predicted, count):", ""]
    if test["top_confused_pairs"]:
        for item in test["top_confused_pairs"]:
            lines.append(
                f"- {item['true']} predicted as {item['predicted']}: "
                f"{item['count']}")
    else:
        lines.append("- None. No errors on the synthetic test split.")
    lines += [
        "",
        "## Inference Latency",
        "",
        f"- Mean: {latency['mean_ms_per_example']:.4f} ms per example",
        f"- Median: {latency['median_ms_per_example']:.4f} ms per "
        f"example",
        f"- p95: {latency['p95_ms_per_example']:.4f} ms per example",
        f"- Measurements: {latency['measurements']} "
        f"({latency['repeats_over_test_set']} passes over the test "
        f"set, numpy only prediction path, measured on this machine)",
        "",
        "## Reproduce",
        "",
        "From the repo root:",
        "",
        "```",
        REPRODUCE_COMMAND,
        "```",
        "",
        "## Limitations",
        "",
    ]
    for limitation in metrics["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def _model_card_markdown(metrics):
    test = metrics["test_metrics"]
    split = metrics["split"]
    latency = metrics["inference_latency"]
    safety_lines = []
    for label, entry in test["safety_intents"].items():
        safety_lines.append(
            f"| {label} | {entry['precision']:.4f} | "
            f"{entry['recall']:.4f} | {entry['f1']:.4f} | "
            f"{entry['support']} |")
    lines = [
        "# Model Card: NLP Intent Classifier (Synthetic Training Data)",
        "",
        "Author: Victor Ibhafidon",
        "",
        "## Intended Use",
        "",
        "Classify a short text command into one of the canonical "
        "robot intents defined by the intent router, for example "
        "object_grasp, navigate_to, emergency_stop, danger_alert, "
        "check_safety, greeting and control_lights, so the router "
        "can dispatch it to an engine. This is a software pipeline "
        "and evaluation baseline. It is not approved for deployment "
        "on a real robot without retraining and re-evaluation on "
        "real labelled utterances.",
        "",
        "Prediction needs only numpy and the portable artifact "
        "`models/nlp/intent_classifier.npz` (vocabulary, idf, "
        "coefficients, intercept, class labels). No pickle.",
        "",
        "```",
        "../venv/bin/python -m training.nlp_intent.predict "
        "\"go to the kitchen\"",
        "```",
        "",
        "## Training Data",
        "",
        "Synthetic, template based data only. Seed phrases are "
        "derived from the repo intent aliases in "
        "`src/intent_router/router.py` with underscores replaced by "
        "spaces. All other examples are synthetic human sentence "
        "templates per canonical intent with slot fills for "
        "objects, rooms, names and times. This synthetic data is "
        "not recorded speech and not labelled real user data.",
        "",
        f"- Total synthetic examples: {metrics['total_examples']}",
        f"- Classes: {metrics['class_count']} canonical intents",
        f"- Examples per class: "
        f"{min(metrics['counts_per_class'].values())} to "
        f"{max(metrics['counts_per_class'].values())}",
        f"- Stratified split with fixed seed {metrics['seed']}: "
        f"train {split['train_size']}, validation "
        f"{split['validation_size']}, test {split['test_size']}",
        "- Test split held out, never used in training or model "
        "selection. C was selected on validation, then the final "
        "model was refit on train plus validation.",
        "",
        "## Model",
        "",
        "- TF-IDF, word ngrams 1 to 2, plus LogisticRegression "
        "(scikit-learn).",
        f"- Selected C: {metrics['model']['selected_C']}",
        f"- Vocabulary size: {metrics['model']['vocabulary_size']}",
        "",
        "## Metrics Summary",
        "",
        "Held out synthetic test split, evaluated with the saved "
        "numpy only artifact. Full per class metrics are in "
        "`evaluation/results/nlp_intent_metrics.json` and "
        "`evaluation/results/nlp_intent_metrics.md`.",
        "",
        f"- Accuracy: {test['accuracy']:.4f}",
        f"- Macro F1: {test['macro_f1']:.4f}",
        f"- Weighted F1: {test['weighted_f1']:.4f}",
        f"- Inference latency, mean: "
        f"{latency['mean_ms_per_example']:.4f} ms per example, "
        f"median {latency['median_ms_per_example']:.4f} ms, p95 "
        f"{latency['p95_ms_per_example']:.4f} ms, measured on this "
        f"machine over {latency['measurements']} predictions.",
        "",
        "Safety intents on the held out synthetic test split:",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
        *safety_lines,
        "",
        "## Limitations",
        "",
    ]
    for limitation in metrics["limitations"]:
        lines.append(f"- {limitation}")
    lines += [
        "",
        "## Reproduce",
        "",
        "From the repo root:",
        "",
        "```",
        REPRODUCE_COMMAND,
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    metrics = train_and_evaluate()
    test = metrics["test_metrics"]
    print(f"Synthetic examples: {metrics['total_examples']}")
    print(f"Classes: {metrics['class_count']}")
    print(f"Split train/validation/test: "
          f"{metrics['split']['train_size']}/"
          f"{metrics['split']['validation_size']}/"
          f"{metrics['split']['test_size']}")
    print(f"Selected C: {metrics['model']['selected_C']}")
    print(f"Test accuracy: {test['accuracy']:.4f}")
    print(f"Test macro F1: {test['macro_f1']:.4f}")
    print(f"Mean latency ms per example: "
          f"{metrics['inference_latency']['mean_ms_per_example']:.4f}")
    print(f"Wrote {MODEL_PATH}")
    print(f"Wrote {METRICS_JSON_PATH}")
    print(f"Wrote {METRICS_MD_PATH}")
    print(f"Wrote {MODEL_CARD_PATH}")
    try:
        from mlops.experiments.tracker import log_training_run
        log_training_run(
            "nlp_intent_synthetic", metrics,
            "synthetic-intents-seed42-v1", 42,
            "models/nlp/intent_classifier.npz")
    except Exception as exc:
        print(f"WARNING: MLOps logging unavailable: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
