# Model Card: NLP Intent Classifier (Synthetic Training Data)

Author: Victor Ibhafidon

## Intended Use

Classify a short text command into one of the canonical robot intents defined by the intent router, for example object_grasp, navigate_to, emergency_stop, danger_alert, check_safety, greeting and control_lights, so the router can dispatch it to an engine. This is a software pipeline and evaluation baseline. It is not approved for deployment on a real robot without retraining and re-evaluation on real labelled utterances.

Prediction needs only numpy and the portable artifact `models/nlp/intent_classifier.npz` (vocabulary, idf, coefficients, intercept, class labels). No pickle.

```
../venv/bin/python -m training.nlp_intent.predict "go to the kitchen"
```

## Training Data

Synthetic, template based data only. Seed phrases are derived from the repo intent aliases in `src/intent_router/router.py` with underscores replaced by spaces. All other examples are synthetic human sentence templates per canonical intent with slot fills for objects, rooms, names and times. This synthetic data is not recorded speech and not labelled real user data.

- Total synthetic examples: 2580
- Classes: 43 canonical intents
- Examples per class: 60 to 60
- Stratified split with fixed seed 42: train 1806, validation 387, test 387
- Test split held out, never used in training or model selection. C was selected on validation, then the final model was refit on train plus validation.

## Model

- TF-IDF, word ngrams 1 to 2, plus LogisticRegression (scikit-learn).
- Selected C: 5.0
- Vocabulary size: 2506

## Metrics Summary

Held out synthetic test split, evaluated with the saved numpy only artifact. Full per class metrics are in `evaluation/results/nlp_intent_metrics.json` and `evaluation/results/nlp_intent_metrics.md`.

- Accuracy: 1.0000
- Macro F1: 1.0000
- Weighted F1: 1.0000
- Inference latency, mean: 0.0720 ms per example, median 0.0701 ms, p95 0.0849 ms, measured on this machine over 1161 predictions.

Safety intents on the held out synthetic test split:

| Intent | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| emergency_stop | 1.0000 | 1.0000 | 1.0000 | 9 |
| danger_alert | 1.0000 | 1.0000 | 1.0000 | 9 |
| check_safety | 1.0000 | 1.0000 | 1.0000 | 9 |
| caution_warning | 1.0000 | 1.0000 | 1.0000 | 9 |

## Limitations

- Training data is synthetic and template based, so test scores measure fit to these synthetic templates, not performance on real speech.
- Synthetic templates will not match the real speech distribution, vocabulary, noise, accents or phrasing of real users.
- Train, validation and test examples come from the same synthetic templates, so near duplicate phrasing across splits can inflate the reported scores.
- Retrain and re-evaluate on real labelled utterances before any deployment, especially for safety intents.
- Safety intents must not rely on this classifier alone. Keep deterministic safety checks and the mobility safety gate in place.

## Reproduce

From the repo root:

```
../venv/bin/python -m training.nlp_intent.train
```
