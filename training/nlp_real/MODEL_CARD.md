# Model Card: NLP Intent Classifier (Real CLINC150 Data)

Author: Victor Ibhafidon

## Intended Use

Classify a short English text into one of 150 general assistant intents from CLINC150, or reject it as out-of-scope or low confidence so the caller can ask for clarification or take no action. This is a real data intent and rejection layer, separate from the synthetic template based robot intent model in `training/nlp_intent/` with artifact `models/nlp/intent_classifier.npz`, which is unchanged.

Prediction needs only numpy and the portable artifact `models/nlp/clinc150_intent_classifier.npz` (vocabulary, idf, coefficients, intercept, class labels, threshold). No pickle.

```
../venv/bin/python -m training.nlp_real.predict "what is my account balance"
```

## Safety Relation

CLINC150 has no robot safety intents. emergency_stop, danger_alert and check_safety are not classes of this model. They stay on the existing deterministic path: safety rules in src/nlp/intent/classifier.py, the router in src/intent_router/router.py which latches the mobility safety gate on emergency_stop, and the mobility safety gate. Run the safety check first. This model is a general assistant intent and rejection layer and must never override a safety decision. Rejected input leads to clarification or no action, never robot motion.

## Training Data

Real crowdsourced CLINC150 data (Larson et al., 2019), not synthetic data. Source https://github.com/clinc/oos-eval at commit 828f8093932c8fe6ca7936c3d2e52903b1c523de, licence Creative Commons Attribution 3.0 (CC BY 3.0). Larson, Stefan et al. (2019). An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. EMNLP-IJCNLP 2019. Dataset by Clinc, CC BY 3.0. The dataset file is downloaded by `training/nlp_real/download.py`, verified by SHA256, and not committed.

- SHA256: 36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0
- Classes: 150 in-scope intents
- Official splits: train 15000, val 3000, test 4500, oos_train 100, oos_val 100, oos_test 1000
- Test and oos_test held out, never trained or tuned on. C and the rejection threshold were selected on validation only, then the final model was refit on train plus val in-scope data. Out-of-scope examples were never trained on.

## Model

- TF-IDF, word ngrams 1 to 2, min_df 2, sublinear tf, plus LogisticRegression (scikit-learn).
- Selected C: 20.0
- Vocabulary size: 13567
- Rejection threshold stored in artifact: 0.16

## Metrics Summary

Held out test and oos_test splits, evaluated with the saved numpy only artifact. Full per class metrics are in `evaluation/results/nlp_real_metrics.json` and `evaluation/results/nlp_real_metrics.md`.

- In-scope test accuracy: 0.9160
- Balanced accuracy: 0.9160
- Macro precision 0.9204, macro recall 0.9160, macro F1 0.9155
- Weighted F1: 0.9155
- Out-of-scope test precision 0.8023, recall 0.4950, F1 0.6122 at threshold 0.16
- In-scope test acceptance 0.9729, out-of-scope AUROC 0.9321
- Expected calibration error (10 bins): 0.0909
- Inference latency, mean: 0.0788 ms per example, median 0.0400 ms, p95 0.0647 ms, measured on this machine over 9000 predictions.
- Gates set before test evaluation all passed: False

## Limitations

- CLINC150 utterances are crowdsourced text for a general virtual assistant, not recorded speech to this robot, so scores do not measure performance on real robot commands, accents, or speech recognition errors.
- The 150 CLINC150 intents are assistant intents (banking, travel, weather, reminders and similar). They are not mapped to the robot canonical intents, and none of them is a safety intent.
- Out-of-scope rejection is a single confidence threshold on a linear model. It will accept some out-of-scope input and reject some in-scope input. The measured rates are in oos_test_metrics.
- The threshold was chosen on 100 oos_val examples, so the validation estimate behind it is noisy. oos_test with 1000 examples is the reliable rejection measurement.
- The final model was refit on train plus val after threshold selection on the train only selection model, so validation threshold metrics describe the selection model, not the shipped artifact. Test metrics describe the shipped artifact.
- English only, single intent only, short text only.
- Safety intents must not rely on this classifier. Keep deterministic safety checks and the mobility safety gate in place, ahead of this model.

## Reproduce

From the repo root:

```
../venv/bin/python -m training.nlp_real.download
../venv/bin/python -m training.nlp_real.train
```
