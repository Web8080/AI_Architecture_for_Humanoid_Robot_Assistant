"""
Title: Real Data NLP Intent Training and Evaluation (CLINC150)
Author: Victor Ibhafidon

Trains a TF-IDF (word ngrams 1 to 2) plus LogisticRegression
intent classifier on the real crowdsourced CLINC150 dataset
(Larson et al., EMNLP-IJCNLP 2019, CC BY 3.0, downloaded from
https://github.com/clinc/oos-eval at a pinned commit, see
training/nlp_real/dataset.py and dataset_manifest.json).

This is separate from the synthetic template based model in
training/nlp_intent/. The synthetic artifact
models/nlp/intent_classifier.npz is not read or overwritten.

Method, fixed before any test evaluation:
- Official CLINC150 splits. In-scope train 15000, val 3000,
  test 4500 over 150 intents. Out-of-scope oos_train 100,
  oos_val 100, oos_test 1000.
- Out-of-scope examples are never trained on as a class. They
  are used only to choose and evaluate a confidence rejection
  threshold, because 100 training examples cannot represent
  the open set of everything a user might say.
- The regularisation strength C is selected on the in-scope
  validation split only, by macro F1.
- The rejection threshold is selected on validation only
  (in-scope val plus oos_val): among thresholds keeping
  in-scope validation acceptance at or above 0.90, the one
  with the highest out-of-scope F1 wins, ties broken by
  higher out-of-scope recall, then lower threshold.
- The final model is refit on train plus val in-scope data
  with the selected C. The threshold from validation is kept.
- The test and oos_test splits are held out, never trained or
  tuned on, and used once for the final evaluation reported
  in evaluation/results/nlp_real_metrics.json and .md.
- Pass and fail gates below were set before test evaluation.

Safety relation: CLINC150 has no robot safety intents. The
safety intents emergency_stop, danger_alert and check_safety
stay on the existing deterministic router and safety path
(src/nlp/intent/classifier.py safety rules,
src/intent_router/router.py, mobility safety gate). This
model must never override a safety decision.

Writes a portable .npz artifact (numpy only at prediction
time, no pickle), evaluation metrics as JSON and Markdown,
and a model card. All reported numbers come from the run
that writes them.

Reproduce from the repo root:
    ../venv/bin/python -m training.nlp_real.download
    ../venv/bin/python -m training.nlp_real.train
"""

import json
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score)

try:
    from training.nlp_real.dataset import (
        ATTRIBUTION, DATASET_NAME, DEFAULT_DATA_PATH, DOWNLOAD_URL,
        EXPECTED_SHA256, LICENCE, LICENCE_URL, SOURCE_COMMIT,
        SOURCE_REPO_URL, load_splits, split_summary,
        verify_checksum)
    from training.nlp_real.predict import RealIntentClassifier
except ImportError:  # Running as a plain script file.
    from dataset import (  # noqa: F401
        ATTRIBUTION, DATASET_NAME, DEFAULT_DATA_PATH, DOWNLOAD_URL,
        EXPECTED_SHA256, LICENCE, LICENCE_URL, SOURCE_COMMIT,
        SOURCE_REPO_URL, load_splits, split_summary,
        verify_checksum)
    from predict import RealIntentClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (REPO_ROOT / "models" / "nlp" /
              "clinc150_intent_classifier.npz")
MODEL_CARD_PATH = (REPO_ROOT / "models" / "nlp" /
                   "clinc150_intent_classifier_model_card.md")
PACKAGE_MODEL_CARD_PATH = Path(__file__).resolve().parent / "MODEL_CARD.md"
METRICS_JSON_PATH = (REPO_ROOT / "evaluation" / "results" /
                     "nlp_real_metrics.json")
METRICS_MD_PATH = (REPO_ROOT / "evaluation" / "results" /
                   "nlp_real_metrics.md")
REPRODUCE_COMMANDS = [
    "../venv/bin/python -m training.nlp_real.download",
    "../venv/bin/python -m training.nlp_real.train",
]
SEED = 42
CANDIDATE_C = [0.5, 1.0, 5.0, 10.0, 20.0]
THRESHOLD_GRID = [round(0.05 + 0.01 * i, 2) for i in range(91)]
MIN_VALIDATION_IN_SCOPE_ACCEPTANCE = 0.90

# Pass and fail gates, set before test evaluation. The test
# split was not looked at when these values were chosen.
GATES = {
    "test_accuracy_min": 0.85,
    "test_macro_f1_min": 0.85,
    "test_balanced_accuracy_min": 0.85,
    "oos_test_recall_min": 0.50,
    "in_scope_test_acceptance_min": 0.90,
    "expected_calibration_error_max": 0.10,
    "mean_latency_ms_per_example_max": 10.0,
}


def _make_vectorizer():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                           min_df=2, norm="l2", use_idf=True,
                           smooth_idf=True, sublinear_tf=True)


def _make_classifier(c_value):
    # scikit-learn 1.10 deprecates C in favour of alpha=1/C.
    return LogisticRegression(alpha=1.0 / c_value, max_iter=1000,
                              solver="lbfgs", random_state=SEED)


def _oos_metrics(in_scope_confidences, oos_confidences, threshold):
    """Rejection metrics. Positive class is out-of-scope.

    An example is predicted out-of-scope when its confidence
    is below the threshold.
    """
    in_scope_confidences = np.asarray(in_scope_confidences)
    oos_confidences = np.asarray(oos_confidences)
    oos_rejected = int(np.sum(oos_confidences < threshold))
    oos_accepted = int(len(oos_confidences) - oos_rejected)
    in_rejected = int(np.sum(in_scope_confidences < threshold))
    in_accepted = int(len(in_scope_confidences) - in_rejected)
    precision = (oos_rejected / (oos_rejected + in_rejected)
                 if (oos_rejected + in_rejected) > 0 else 0.0)
    recall = (oos_rejected / len(oos_confidences)
              if len(oos_confidences) else 0.0)
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    in_acceptance = (in_accepted / len(in_scope_confidences)
                     if len(in_scope_confidences) else 0.0)
    return {
        "threshold": float(threshold),
        "oos_precision": float(precision),
        "oos_recall": float(recall),
        "oos_f1": float(f1),
        "in_scope_acceptance": float(in_acceptance),
        "in_scope_false_rejection_rate": float(1.0 - in_acceptance),
        "oos_false_acceptance_rate": float(
            oos_accepted / len(oos_confidences)
            if len(oos_confidences) else 0.0),
        "balanced_accuracy_in_vs_oos": float(
            (recall + in_acceptance) / 2.0),
        "counts": {
            "in_scope_total": int(len(in_scope_confidences)),
            "in_scope_accepted": in_accepted,
            "in_scope_rejected": in_rejected,
            "oos_total": int(len(oos_confidences)),
            "oos_rejected": oos_rejected,
            "oos_accepted": oos_accepted,
        },
    }


def _calibration(true_labels, predicted_labels, confidences,
                 probabilities, classes):
    """Confidence calibration on the in-scope test split."""
    correct = np.array([p == t for p, t in
                        zip(predicted_labels, true_labels)],
                       dtype=np.float64)
    confidences = np.asarray(confidences, dtype=np.float64)
    bins = []
    ece = 0.0
    for i in range(10):
        low, high = i / 10.0, (i + 1) / 10.0
        if i == 9:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        count = int(np.sum(mask))
        if count:
            mean_confidence = float(np.mean(confidences[mask]))
            accuracy = float(np.mean(correct[mask]))
            ece += (count / len(confidences)) * abs(
                accuracy - mean_confidence)
        else:
            mean_confidence = None
            accuracy = None
        bins.append({
            "bin_low": low, "bin_high": high, "count": count,
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
        })
    class_index = {label: i for i, label in enumerate(classes)}
    one_hot = np.zeros_like(probabilities)
    for row, label in enumerate(true_labels):
        one_hot[row, class_index[label]] = 1.0
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2,
                                 axis=1)))
    return {
        "expected_calibration_error_10_bins": float(ece),
        "bins": bins,
        "mean_confidence": float(np.mean(confidences)),
        "mean_confidence_correct": float(
            np.mean(confidences[correct == 1.0])),
        "mean_confidence_wrong": float(
            np.mean(confidences[correct == 0.0])),
        "multiclass_brier_score": brier,
        "log_loss": float(log_loss(true_labels, probabilities,
                                   labels=classes)),
    }


def train_and_evaluate(data_path=DEFAULT_DATA_PATH):
    sha256 = verify_checksum(data_path)
    splits = load_splits(data_path)
    summary = split_summary(splits)
    train_texts, train_labels = splits["train"]
    val_texts, val_labels = splits["val"]
    test_texts, test_labels = splits["test"]
    oos_val_texts, _oos_val_labels = splits["oos_val"]
    oos_test_texts, _oos_test_labels = splits["oos_test"]
    classes = sorted(set(train_labels))

    # Model selection on validation only. Test stays held out.
    selection_vectorizer = _make_vectorizer()
    train_matrix = selection_vectorizer.fit_transform(train_texts)
    val_matrix = selection_vectorizer.transform(val_texts)
    oos_val_matrix = selection_vectorizer.transform(oos_val_texts)
    validation_results = []
    selection_models = {}
    for c_value in CANDIDATE_C:
        model = _make_classifier(c_value)
        model.fit(train_matrix, train_labels)
        selection_models[c_value] = model
        predicted = model.predict(val_matrix)
        validation_results.append({
            "C": c_value,
            "validation_accuracy": float(
                accuracy_score(val_labels, predicted)),
            "validation_macro_f1": float(
                f1_score(val_labels, predicted, average="macro",
                         zero_division=0)),
        })
    best = max(validation_results,
               key=lambda r: r["validation_macro_f1"])
    best_c = best["C"]
    selection_model = selection_models[best_c]

    # Threshold selection on validation only: in-scope val plus
    # oos_val. oos_train is not used for anything, so the
    # threshold rule stays simple and fully validation based.
    val_confidences = np.max(
        selection_model.predict_proba(val_matrix), axis=1)
    oos_val_confidences = np.max(
        selection_model.predict_proba(oos_val_matrix), axis=1)
    threshold_candidates = []
    for threshold in THRESHOLD_GRID:
        entry = _oos_metrics(val_confidences, oos_val_confidences,
                             threshold)
        entry["meets_acceptance_constraint"] = bool(
            entry["in_scope_acceptance"]
            >= MIN_VALIDATION_IN_SCOPE_ACCEPTANCE)
        threshold_candidates.append(entry)
    eligible = [entry for entry in threshold_candidates
                if entry["meets_acceptance_constraint"]]
    chosen = max(
        eligible,
        key=lambda e: (e["oos_f1"], e["oos_recall"],
                       -e["threshold"]))
    threshold = chosen["threshold"]

    # Final fit on train plus val in-scope data, selected C.
    final_texts = train_texts + val_texts
    final_labels = train_labels + val_labels
    vectorizer = _make_vectorizer()
    final_matrix = vectorizer.fit_transform(final_texts)
    classifier = _make_classifier(best_c)
    classifier.fit(final_matrix, final_labels)
    final_classes = [str(c) for c in classifier.classes_]
    assert final_classes == classes
    vocabulary_by_index = sorted(vectorizer.vocabulary_.items(),
                                 key=lambda item: item[1])
    vocabulary = [term for term, _ in vocabulary_by_index]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        MODEL_PATH,
        vocabulary=np.array(vocabulary),
        idf=np.asarray(vectorizer.idf_, dtype=np.float32),
        coefficients=np.asarray(classifier.coef_, dtype=np.float32),
        intercept=np.asarray(classifier.intercept_,
                             dtype=np.float32),
        classes=np.array(final_classes),
        ngram_max=np.array(2),
        sublinear_tf=np.array(True),
        threshold=np.array(threshold, dtype=np.float64),
    )

    # Numeric parity between the scikit-learn model and the
    # shipped float32 numpy artifact, on validation texts.
    # This checks arithmetic only, it tunes nothing.
    artifact = RealIntentClassifier(MODEL_PATH)
    parity_sample = val_texts[:200]
    sklearn_probabilities = classifier.predict_proba(
        vectorizer.transform(parity_sample))
    artifact_probabilities = np.array(
        [artifact.predict_proba_array(text)
         for text in parity_sample])
    parity_max_abs_diff = float(np.max(np.abs(
        sklearn_probabilities - artifact_probabilities)))

    # Final evaluation of the shipped artifact on held out test
    # and oos_test. First and only use of these splits.
    test_probabilities = np.array(
        [artifact.predict_proba_array(text) for text in test_texts])
    test_confidences = np.max(test_probabilities, axis=1)
    test_predicted = [final_classes[int(i)] for i in
                      np.argmax(test_probabilities, axis=1)]
    oos_test_confidences = np.array(
        [artifact.predict(text)[1] for text in oos_test_texts])

    report = classification_report(
        test_labels, test_predicted, labels=final_classes,
        output_dict=True, zero_division=0)
    per_class = {}
    for label in final_classes:
        entry = report[label]
        per_class[label] = {
            "precision": float(entry["precision"]),
            "recall": float(entry["recall"]),
            "f1": float(entry["f1-score"]),
            "support": int(entry["support"]),
        }
    worst_classes = sorted(
        per_class.items(), key=lambda item: item[1]["f1"])[:10]
    best_classes = sorted(
        per_class.items(), key=lambda item: -item[1]["f1"])[:10]

    matrix = confusion_matrix(test_labels, test_predicted,
                              labels=final_classes)
    confused = []
    for i, true_label in enumerate(final_classes):
        for j, predicted_label in enumerate(final_classes):
            if i != j and matrix[i, j] > 0:
                confused.append({
                    "true": true_label,
                    "predicted": predicted_label,
                    "count": int(matrix[i, j]),
                })
    confused.sort(key=lambda item: (-item["count"], item["true"],
                                    item["predicted"]))

    oos_test_metrics = _oos_metrics(test_confidences,
                                    oos_test_confidences, threshold)
    # Threshold free ranking quality for out-of-scope detection.
    oos_scores = np.concatenate(
        [1.0 - test_confidences, 1.0 - oos_test_confidences])
    oos_truth = np.array([0] * len(test_confidences)
                         + [1] * len(oos_test_confidences))
    oos_test_metrics["auroc"] = float(
        roc_auc_score(oos_truth, oos_scores))
    oos_test_metrics["average_precision"] = float(
        average_precision_score(oos_truth, oos_scores))

    accepted_mask = test_confidences >= threshold
    accepted_correct = sum(
        1 for keep, true_label, predicted_label in zip(
            accepted_mask, test_labels, test_predicted)
        if keep and true_label == predicted_label)
    accepted_total = int(np.sum(accepted_mask))

    calibration = _calibration(test_labels, test_predicted,
                               test_confidences, test_probabilities,
                               final_classes)

    # Inference latency per example, numpy only prediction path,
    # after a short warm up, two passes over the test set.
    for text in test_texts[:20]:
        artifact.predict_with_rejection(text)
    latencies_ms = []
    repeats = 2
    for _ in range(repeats):
        for text in test_texts:
            start = time.perf_counter()
            artifact.predict_with_rejection(text)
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

    test_metrics = {
        "accuracy": float(accuracy_score(test_labels, test_predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(
            test_labels, test_predicted)),
        "macro_precision": float(precision_score(
            test_labels, test_predicted, average="macro",
            zero_division=0)),
        "macro_recall": float(recall_score(
            test_labels, test_predicted, average="macro",
            zero_division=0)),
        "macro_f1": float(f1_score(test_labels, test_predicted,
                                   average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(
            test_labels, test_predicted, average="weighted",
            zero_division=0)),
        "weighted_recall": float(recall_score(
            test_labels, test_predicted, average="weighted",
            zero_division=0)),
        "weighted_f1": float(f1_score(test_labels, test_predicted,
                                      average="weighted",
                                      zero_division=0)),
        "per_class": per_class,
        "worst_10_classes_by_f1": [
            {"intent": label, **entry}
            for label, entry in worst_classes],
        "best_10_classes_by_f1": [
            {"intent": label, **entry}
            for label, entry in best_classes],
        "top_confused_pairs": confused[:20],
        "confused_pair_count": len(confused),
        "total_errors": int(sum(item["count"] for item in confused)),
        "accepted_only": {
            "accepted": accepted_total,
            "coverage": float(accepted_total / len(test_texts)),
            "accuracy_on_accepted": float(
                accepted_correct / accepted_total
                if accepted_total else 0.0),
        },
    }

    gate_results = {
        "test_accuracy": {
            "value": test_metrics["accuracy"],
            "gate": f">= {GATES['test_accuracy_min']}",
            "passed": bool(test_metrics["accuracy"]
                           >= GATES["test_accuracy_min"])},
        "test_macro_f1": {
            "value": test_metrics["macro_f1"],
            "gate": f">= {GATES['test_macro_f1_min']}",
            "passed": bool(test_metrics["macro_f1"]
                           >= GATES["test_macro_f1_min"])},
        "test_balanced_accuracy": {
            "value": test_metrics["balanced_accuracy"],
            "gate": f">= {GATES['test_balanced_accuracy_min']}",
            "passed": bool(test_metrics["balanced_accuracy"]
                           >= GATES["test_balanced_accuracy_min"])},
        "oos_test_recall": {
            "value": oos_test_metrics["oos_recall"],
            "gate": f">= {GATES['oos_test_recall_min']}",
            "passed": bool(oos_test_metrics["oos_recall"]
                           >= GATES["oos_test_recall_min"])},
        "in_scope_test_acceptance": {
            "value": oos_test_metrics["in_scope_acceptance"],
            "gate": f">= {GATES['in_scope_test_acceptance_min']}",
            "passed": bool(oos_test_metrics["in_scope_acceptance"]
                           >= GATES["in_scope_test_acceptance_min"])},
        "expected_calibration_error": {
            "value": calibration[
                "expected_calibration_error_10_bins"],
            "gate": f"<= {GATES['expected_calibration_error_max']}",
            "passed": bool(
                calibration["expected_calibration_error_10_bins"]
                <= GATES["expected_calibration_error_max"])},
        "mean_latency_ms_per_example": {
            "value": latency["mean_ms_per_example"],
            "gate": ("<= "
                     f"{GATES['mean_latency_ms_per_example_max']}"),
            "passed": bool(
                latency["mean_ms_per_example"]
                <= GATES["mean_latency_ms_per_example_max"])},
    }

    metrics = {
        "task": ("NLP intent classification and out-of-scope "
                 "rejection on real data"),
        "data_kind": "real",
        "dataset": {
            "name": DATASET_NAME,
            "description": (
                "Real crowdsourced English utterances for 150 "
                "in-scope assistant intents plus out-of-scope "
                "examples, from Larson et al. (2019). Not "
                "synthetic. Separate from the synthetic template "
                "dataset in training/nlp_intent/."),
            "source_repo": SOURCE_REPO_URL,
            "source_commit": SOURCE_COMMIT,
            "download_url": DOWNLOAD_URL,
            "licence": LICENCE,
            "licence_url": LICENCE_URL,
            "attribution": ATTRIBUTION,
            "sha256": sha256,
            "expected_sha256": EXPECTED_SHA256,
            "local_path": "data/raw/nlp_real/data_full.json",
            "committed_to_repo": False,
        },
        "seed": SEED,
        "seed_note": (
            "Official splits are used, so no split seed is "
            "needed. Seed 42 is the LogisticRegression "
            "random_state only."),
        "class_count": len(final_classes),
        "classes": final_classes,
        "split": {
            "method": "official CLINC150 splits, unchanged",
            "summary": summary,
            "test_use": ("Held out. Never used in training or "
                         "tuning. Used once for the final "
                         "evaluation reported here."),
            "oos_use": ("Out-of-scope examples are never trained "
                        "on. oos_val chooses the threshold with "
                        "in-scope val. oos_test evaluates it. "
                        "oos_train is unused."),
            "final_training_size": len(final_texts),
            "final_training_note": (
                "After validation based selection of C and the "
                "threshold, the final model was refit on train "
                "plus val in-scope data. The validation chosen "
                "threshold was kept unchanged."),
        },
        "model": {
            "type": ("TF-IDF word ngrams 1 to 2, min_df 2, "
                     "sublinear tf, plus LogisticRegression"),
            "library": "scikit-learn",
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "selected_C": best_c,
            "candidate_C_values": CANDIDATE_C,
            "validation_results": validation_results,
            "vocabulary_size": len(vocabulary),
            "artifact": "models/nlp/clinc150_intent_classifier.npz",
            "artifact_bytes": int(MODEL_PATH.stat().st_size),
            "artifact_contents": (
                "vocabulary, idf, coefficients, intercept, class "
                "labels, ngram_max, sublinear_tf, threshold. "
                "Float32 weights, compressed. Prediction needs "
                "only numpy. No pickle."),
            "synthetic_artifact_unchanged": (
                "models/nlp/intent_classifier.npz (synthetic) "
                "is a different file and was not touched."),
            "sklearn_artifact_parity_max_abs_probability_diff": (
                parity_max_abs_diff),
            "parity_sample_size": len(parity_sample),
        },
        "threshold_selection": {
            "method": (
                "Grid 0.05 to 0.95 step 0.01 on validation only "
                "(in-scope val plus oos_val), using the "
                "selection model trained on train only. Among "
                "thresholds with in-scope validation acceptance "
                "at or above 0.90, highest out-of-scope F1 "
                "wins, ties by higher out-of-scope recall, then "
                "lower threshold."),
            "chosen_threshold": threshold,
            "validation_metrics_at_chosen_threshold": chosen,
            "grid": threshold_candidates,
        },
        "gates_set_before_test_evaluation": GATES,
        "gate_results": gate_results,
        "all_gates_passed": bool(all(
            entry["passed"] for entry in gate_results.values())),
        "test_metrics": test_metrics,
        "oos_test_metrics": oos_test_metrics,
        "calibration": calibration,
        "inference_latency": latency,
        "safety_relation": (
            "CLINC150 has no robot safety intents. "
            "emergency_stop, danger_alert and check_safety are "
            "not classes of this model. They stay on the "
            "existing deterministic path: safety rules in "
            "src/nlp/intent/classifier.py, the router in "
            "src/intent_router/router.py which latches the "
            "mobility safety gate on emergency_stop, and the "
            "mobility safety gate. Run the safety check first. "
            "This model is a general assistant intent and "
            "rejection layer and must never override a safety "
            "decision. Rejected input leads to clarification "
            "or no action, never robot motion."),
        "reproduce_commands": REPRODUCE_COMMANDS,
        "reproduce_note": "Run from the repo root.",
        "limitations": [
            "CLINC150 utterances are crowdsourced text for a "
            "general virtual assistant, not recorded speech to "
            "this robot, so scores do not measure performance "
            "on real robot commands, accents, or speech "
            "recognition errors.",
            "The 150 CLINC150 intents are assistant intents "
            "(banking, travel, weather, reminders and similar). "
            "They are not mapped to the robot canonical "
            "intents, and none of them is a safety intent.",
            "Out-of-scope rejection is a single confidence "
            "threshold on a linear model. It will accept some "
            "out-of-scope input and reject some in-scope input. "
            "The measured rates are in oos_test_metrics.",
            "The threshold was chosen on 100 oos_val examples, "
            "so the validation estimate behind it is noisy. "
            "oos_test with 1000 examples is the reliable "
            "rejection measurement.",
            "The final model was refit on train plus val after "
            "threshold selection on the train only selection "
            "model, so validation threshold metrics describe "
            "the selection model, not the shipped artifact. "
            "Test metrics describe the shipped artifact.",
            "English only, single intent only, short text only.",
            "Safety intents must not rely on this classifier. "
            "Keep deterministic safety checks and the mobility "
            "safety gate in place, ahead of this model.",
        ],
    }

    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    METRICS_MD_PATH.write_text(_metrics_markdown(metrics),
                               encoding="utf-8")
    card = _model_card_markdown(metrics)
    MODEL_CARD_PATH.write_text(card, encoding="utf-8")
    PACKAGE_MODEL_CARD_PATH.write_text(card, encoding="utf-8")
    return metrics


def _metrics_markdown(metrics):
    test = metrics["test_metrics"]
    oos = metrics["oos_test_metrics"]
    calibration = metrics["calibration"]
    latency = metrics["inference_latency"]
    summary = metrics["split"]["summary"]
    lines = [
        "# NLP Real Data Intent Metrics (CLINC150)",
        "",
        "All numbers in this file were generated by the training "
        "run that wrote it. The dataset is real crowdsourced "
        "CLINC150 data (Larson et al., 2019, CC BY 3.0), not "
        "synthetic data. It is separate from the synthetic "
        "template model in `training/nlp_intent/`.",
        "",
        "## Dataset",
        "",
        f"- Dataset: {metrics['dataset']['name']}",
        f"- Source: {metrics['dataset']['source_repo']} at "
        f"commit {metrics['dataset']['source_commit']}",
        f"- Download: {metrics['dataset']['download_url']}",
        f"- Licence: {metrics['dataset']['licence']}",
        f"- Attribution: {metrics['dataset']['attribution']}",
        f"- SHA256: {metrics['dataset']['sha256']}",
        "- Dataset file is downloaded locally and not committed.",
        f"- Classes: {metrics['class_count']} in-scope intents",
        "- Official splits, unchanged. Test and oos_test held "
        "out, never trained or tuned on, used once here.",
        "",
        "| Split | Examples | Classes | Per class |",
        "| --- | ---: | ---: | --- |",
    ]
    for name in ("train", "val", "test",
                 "oos_train", "oos_val", "oos_test"):
        entry = summary[name]
        lines.append(
            f"| {name} | {entry['size']} | "
            f"{entry['class_count']} | {entry['min_per_class']} "
            f"to {entry['max_per_class']} |")
    lines += [
        "",
        "Full per class counts for every split are in "
        "`nlp_real_metrics.json` under `split.summary`.",
        "",
        "## Model",
        "",
        "- TF-IDF, word ngrams 1 to 2, min_df 2, sublinear tf, "
        "plus LogisticRegression (scikit-learn "
        f"{metrics['model']['scikit_learn_version']}).",
        f"- Selected C by validation macro F1: "
        f"{metrics['model']['selected_C']}",
        f"- Vocabulary size: {metrics['model']['vocabulary_size']}",
        f"- Artifact: `models/nlp/clinc150_intent_classifier.npz` "
        f"({metrics['model']['artifact_bytes']} bytes, float32, "
        "compressed, numpy only prediction, no pickle). The "
        "synthetic artifact `models/nlp/intent_classifier.npz` "
        "is unchanged.",
        f"- scikit-learn to artifact parity, max absolute "
        f"probability difference on "
        f"{metrics['model']['parity_sample_size']} validation "
        f"texts: "
        f"{metrics['model']['sklearn_artifact_parity_max_abs_probability_diff']:.6f}",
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
    chosen = metrics["threshold_selection"][
        "validation_metrics_at_chosen_threshold"]
    lines += [
        "",
        "## Rejection Threshold (Chosen On Validation Only)",
        "",
        f"- Chosen threshold: "
        f"{metrics['threshold_selection']['chosen_threshold']:.2f}",
        "- Rule: grid 0.05 to 0.95 step 0.01 on in-scope val "
        "plus oos_val, in-scope validation acceptance at or "
        "above 0.90, then highest out-of-scope F1.",
        f"- Validation at chosen threshold: out-of-scope "
        f"precision {chosen['oos_precision']:.4f}, recall "
        f"{chosen['oos_recall']:.4f}, F1 {chosen['oos_f1']:.4f}, "
        f"in-scope acceptance "
        f"{chosen['in_scope_acceptance']:.4f} "
        f"({chosen['counts']['oos_rejected']} of "
        f"{chosen['counts']['oos_total']} oos_val rejected, "
        f"{chosen['counts']['in_scope_rejected']} of "
        f"{chosen['counts']['in_scope_total']} in-scope val "
        "rejected).",
        "",
        "## Gates Set Before Test Evaluation",
        "",
        "| Gate | Value | Requirement | Result |",
        "| --- | ---: | --- | --- |",
    ]
    for name, entry in metrics["gate_results"].items():
        lines.append(
            f"| {name} | {entry['value']:.4f} | {entry['gate']} | "
            f"{'PASS' if entry['passed'] else 'FAIL'} |")
    lines += [
        "",
        f"All gates passed: {metrics['all_gates_passed']}",
        "",
        "## Held Out In-Scope Test Results",
        "",
        f"- Accuracy: {test['accuracy']:.4f}",
        f"- Balanced accuracy: {test['balanced_accuracy']:.4f}",
        f"- Macro precision: {test['macro_precision']:.4f}, "
        f"macro recall: {test['macro_recall']:.4f}, macro F1: "
        f"{test['macro_f1']:.4f}",
        f"- Weighted precision: {test['weighted_precision']:.4f}, "
        f"weighted recall: {test['weighted_recall']:.4f}, "
        f"weighted F1: {test['weighted_f1']:.4f}",
        f"- Total errors: {test['total_errors']} of "
        f"{summary['test']['size']}",
        f"- Accepted at threshold: "
        f"{test['accepted_only']['accepted']} of "
        f"{summary['test']['size']} "
        f"(coverage {test['accepted_only']['coverage']:.4f}), "
        f"accuracy on accepted "
        f"{test['accepted_only']['accuracy_on_accepted']:.4f}",
        "",
        "Worst 10 classes by F1:",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for entry in test["worst_10_classes_by_f1"]:
        lines.append(
            f"| {entry['intent']} | {entry['precision']:.4f} | "
            f"{entry['recall']:.4f} | {entry['f1']:.4f} | "
            f"{entry['support']} |")
    lines += [
        "",
        "Full per class results on the held out test split:",
        "",
        "| Intent | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in metrics["classes"]:
        entry = test["per_class"][label]
        lines.append(
            f"| {label} | {entry['precision']:.4f} | "
            f"{entry['recall']:.4f} | {entry['f1']:.4f} | "
            f"{entry['support']} |")
    lines += [
        "",
        f"Top confused pairs (true, predicted, count), "
        f"{test['confused_pair_count']} confused pairs in total:",
        "",
    ]
    for item in test["top_confused_pairs"]:
        lines.append(
            f"- {item['true']} predicted as {item['predicted']}: "
            f"{item['count']}")
    lines += [
        "",
        "## Out-Of-Scope Test Results At Chosen Threshold",
        "",
        f"- Threshold: {oos['threshold']:.2f}",
        f"- Out-of-scope precision: {oos['oos_precision']:.4f}",
        f"- Out-of-scope recall: {oos['oos_recall']:.4f} "
        f"({oos['counts']['oos_rejected']} of "
        f"{oos['counts']['oos_total']} oos_test rejected)",
        f"- Out-of-scope F1: {oos['oos_f1']:.4f}",
        f"- In-scope acceptance: {oos['in_scope_acceptance']:.4f} "
        f"({oos['counts']['in_scope_accepted']} of "
        f"{oos['counts']['in_scope_total']} accepted, "
        f"{oos['counts']['in_scope_rejected']} falsely rejected)",
        f"- Out-of-scope false acceptance rate: "
        f"{oos['oos_false_acceptance_rate']:.4f}",
        f"- Balanced accuracy, in-scope versus out-of-scope: "
        f"{oos['balanced_accuracy_in_vs_oos']:.4f}",
        f"- AUROC for out-of-scope ranking by 1 minus "
        f"confidence: {oos['auroc']:.4f}",
        f"- Average precision for out-of-scope ranking: "
        f"{oos['average_precision']:.4f}",
        "",
        "## Calibration And Confidence (In-Scope Test)",
        "",
        f"- Expected calibration error, 10 bins: "
        f"{calibration['expected_calibration_error_10_bins']:.4f}",
        f"- Mean confidence: {calibration['mean_confidence']:.4f}",
        f"- Mean confidence when correct: "
        f"{calibration['mean_confidence_correct']:.4f}",
        f"- Mean confidence when wrong: "
        f"{calibration['mean_confidence_wrong']:.4f}",
        f"- Multiclass Brier score: "
        f"{calibration['multiclass_brier_score']:.4f}",
        f"- Log loss: {calibration['log_loss']:.4f}",
        "",
        "| Confidence bin | Count | Mean confidence | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for entry in calibration["bins"]:
        mean_confidence = ("n/a" if entry["mean_confidence"] is None
                           else f"{entry['mean_confidence']:.4f}")
        accuracy = ("n/a" if entry["accuracy"] is None
                    else f"{entry['accuracy']:.4f}")
        lines.append(
            f"| {entry['bin_low']:.1f} to {entry['bin_high']:.1f} "
            f"| {entry['count']} | {mean_confidence} | {accuracy} |")
    lines += [
        "",
        "## Inference Latency",
        "",
        f"- Mean: {latency['mean_ms_per_example']:.4f} ms per example",
        f"- Median: {latency['median_ms_per_example']:.4f} ms per "
        "example",
        f"- p95: {latency['p95_ms_per_example']:.4f} ms per example",
        f"- Measurements: {latency['measurements']} "
        f"({latency['repeats_over_test_set']} passes over the test "
        "set, numpy only prediction with rejection, measured on "
        "this machine)",
        "",
        "## Safety Relation",
        "",
        metrics["safety_relation"],
        "",
        "## Reproduce",
        "",
        "From the repo root:",
        "",
        "```",
        *REPRODUCE_COMMANDS,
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
    oos = metrics["oos_test_metrics"]
    latency = metrics["inference_latency"]
    summary = metrics["split"]["summary"]
    lines = [
        "# Model Card: NLP Intent Classifier (Real CLINC150 Data)",
        "",
        "Author: Victor Ibhafidon",
        "",
        "## Intended Use",
        "",
        "Classify a short English text into one of 150 general "
        "assistant intents from CLINC150, or reject it as "
        "out-of-scope or low confidence so the caller can ask "
        "for clarification or take no action. This is a real "
        "data intent and rejection layer, separate from the "
        "synthetic template based robot intent model in "
        "`training/nlp_intent/` with artifact "
        "`models/nlp/intent_classifier.npz`, which is unchanged.",
        "",
        "Prediction needs only numpy and the portable artifact "
        "`models/nlp/clinc150_intent_classifier.npz` "
        "(vocabulary, idf, coefficients, intercept, class "
        "labels, threshold). No pickle.",
        "",
        "```",
        "../venv/bin/python -m training.nlp_real.predict "
        "\"what is my account balance\"",
        "```",
        "",
        "## Safety Relation",
        "",
        metrics["safety_relation"],
        "",
        "## Training Data",
        "",
        "Real crowdsourced CLINC150 data (Larson et al., 2019), "
        "not synthetic data. Source "
        f"{metrics['dataset']['source_repo']} at commit "
        f"{metrics['dataset']['source_commit']}, licence "
        f"{metrics['dataset']['licence']}. "
        f"{metrics['dataset']['attribution']} The dataset file "
        "is downloaded by `training/nlp_real/download.py`, "
        "verified by SHA256, and not committed.",
        "",
        f"- SHA256: {metrics['dataset']['sha256']}",
        f"- Classes: {metrics['class_count']} in-scope intents",
        f"- Official splits: train {summary['train']['size']}, "
        f"val {summary['val']['size']}, test "
        f"{summary['test']['size']}, oos_train "
        f"{summary['oos_train']['size']}, oos_val "
        f"{summary['oos_val']['size']}, oos_test "
        f"{summary['oos_test']['size']}",
        "- Test and oos_test held out, never trained or tuned "
        "on. C and the rejection threshold were selected on "
        "validation only, then the final model was refit on "
        "train plus val in-scope data. Out-of-scope examples "
        "were never trained on.",
        "",
        "## Model",
        "",
        "- TF-IDF, word ngrams 1 to 2, min_df 2, sublinear tf, "
        "plus LogisticRegression (scikit-learn).",
        f"- Selected C: {metrics['model']['selected_C']}",
        f"- Vocabulary size: {metrics['model']['vocabulary_size']}",
        f"- Rejection threshold stored in artifact: "
        f"{metrics['threshold_selection']['chosen_threshold']:.2f}",
        "",
        "## Metrics Summary",
        "",
        "Held out test and oos_test splits, evaluated with the "
        "saved numpy only artifact. Full per class metrics are "
        "in `evaluation/results/nlp_real_metrics.json` and "
        "`evaluation/results/nlp_real_metrics.md`.",
        "",
        f"- In-scope test accuracy: {test['accuracy']:.4f}",
        f"- Balanced accuracy: {test['balanced_accuracy']:.4f}",
        f"- Macro precision {test['macro_precision']:.4f}, "
        f"macro recall {test['macro_recall']:.4f}, macro F1 "
        f"{test['macro_f1']:.4f}",
        f"- Weighted F1: {test['weighted_f1']:.4f}",
        f"- Out-of-scope test precision "
        f"{oos['oos_precision']:.4f}, recall "
        f"{oos['oos_recall']:.4f}, F1 {oos['oos_f1']:.4f} at "
        f"threshold {oos['threshold']:.2f}",
        f"- In-scope test acceptance "
        f"{oos['in_scope_acceptance']:.4f}, out-of-scope AUROC "
        f"{oos['auroc']:.4f}",
        f"- Expected calibration error (10 bins): "
        f"{metrics['calibration']['expected_calibration_error_10_bins']:.4f}",
        f"- Inference latency, mean: "
        f"{latency['mean_ms_per_example']:.4f} ms per example, "
        f"median {latency['median_ms_per_example']:.4f} ms, p95 "
        f"{latency['p95_ms_per_example']:.4f} ms, measured on "
        f"this machine over {latency['measurements']} "
        "predictions.",
        f"- Gates set before test evaluation all passed: "
        f"{metrics['all_gates_passed']}",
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
        *REPRODUCE_COMMANDS,
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    metrics = train_and_evaluate()
    test = metrics["test_metrics"]
    oos = metrics["oos_test_metrics"]
    summary = metrics["split"]["summary"]
    print(f"Dataset: {metrics['dataset']['name']} (real data)")
    print(f"Classes: {metrics['class_count']}")
    print("Official splits train/val/test: "
          f"{summary['train']['size']}/{summary['val']['size']}/"
          f"{summary['test']['size']}, oos_val/oos_test: "
          f"{summary['oos_val']['size']}/"
          f"{summary['oos_test']['size']}")
    print(f"Selected C: {metrics['model']['selected_C']}")
    print("Chosen threshold (validation only): "
          f"{metrics['threshold_selection']['chosen_threshold']:.2f}")
    print(f"Test accuracy: {test['accuracy']:.4f}")
    print(f"Test balanced accuracy: {test['balanced_accuracy']:.4f}")
    print(f"Test macro F1: {test['macro_f1']:.4f}")
    print(f"Test weighted F1: {test['weighted_f1']:.4f}")
    print(f"OOS test precision: {oos['oos_precision']:.4f}")
    print(f"OOS test recall: {oos['oos_recall']:.4f}")
    print(f"OOS test F1: {oos['oos_f1']:.4f}")
    print(f"In-scope test acceptance: "
          f"{oos['in_scope_acceptance']:.4f}")
    print(f"OOS AUROC: {oos['auroc']:.4f}")
    print("Expected calibration error: "
          f"{metrics['calibration']['expected_calibration_error_10_bins']:.4f}")
    print("Mean latency ms per example: "
          f"{metrics['inference_latency']['mean_ms_per_example']:.4f}")
    print(f"All gates passed: {metrics['all_gates_passed']}")
    print(f"Wrote {MODEL_PATH}")
    print(f"Wrote {METRICS_JSON_PATH}")
    print(f"Wrote {METRICS_MD_PATH}")
    print(f"Wrote {MODEL_CARD_PATH}")
    print(f"Wrote {PACKAGE_MODEL_CARD_PATH}")
    try:
        from mlops.experiments.tracker import log_training_run
        log_training_run(
            "nlp_clinc150_real", metrics,
            "clinc150-official-splits-v1", 42,
            "models/nlp/clinc150_intent_classifier.npz")
    except Exception as exc:
        print(f"WARNING: MLOps logging unavailable: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
