# CV Real-Data Person Window Metrics

Real images only: Open Images Dataset validation split subset,
person window versus no_person window (64x128, one crop per
image). Separate from the synthetic baseline in
`evaluation/results/cv_safety_metrics.md`; the numbers are not
comparable because the data are different.

## Data

- Source: https://storage.googleapis.com/openimages/web/index.html
- Licence: Annotations CC BY 4.0 (Google LLC). Images listed as CC BY 2.0 in official metadata, kept only with that exact licence field, author attribution in dataset_manifest.json.
- Images: 440 (220 per class), seed 42.
- Split (stratified 60/20/20): train 264 {'no_person': 132, 'person': 132}, validation 88 {'no_person': 44, 'person': 44}, held-out test 88 {'no_person': 44, 'person': 44}.
- Held-out test was never trained on. Regularisation and the
  decision threshold were chosen on validation only.
- Chosen alpha: 3000.0 (C equivalent 0.0003). Chosen threshold: 0.39 (validation rule in train.py).

## Held-out test metrics at the chosen threshold

- Accuracy: 0.7273
- Balanced accuracy: 0.7273
- Macro precision / recall / F1: 0.7350 / 0.7273 / 0.7250
- Weighted precision / recall / F1: 0.7350 / 0.7273 / 0.7250
- ROC AUC: 0.7996
- Person recall: 0.8182
- False negative rate (missed person): 0.1818
- False alarm rate (no_person called person): 0.3636
- Expected calibration error: 0.0846
- Latency: mean 1.661 ms per image (602.0 FPS), median 1.621 ms, p95 1.917 ms, measured through the saved artifact on 88 test images.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no_person | 0.7778 | 0.6364 | 0.7000 | 44 |
| person | 0.6923 | 0.8182 | 0.7500 | 44 |

Confusion matrix, rows true, columns predicted, order ['no_person', 'person']:

- no_person: [28, 16]
- person: [8, 36]

## Held-out test metrics at threshold 0.5 (reference)

- Accuracy: 0.7273, balanced accuracy: 0.7273, person recall: 0.6818, false alarm rate: 0.2273.

## Acceptance thresholds (set before first test evaluation)

| Check | Value | Threshold | Result |
|---|---|---|---|
| balanced_accuracy | 0.7273 | >= 0.65 | PASS |
| person_recall | 0.8182 | >= 0.75 | PASS |
| roc_auc | 0.7996 | >= 0.7 | PASS |
| expected_calibration_error | 0.0846 | <= 0.15 | PASS |
| mean_latency_ms | 1.6612 | <= 50.0 | PASS |

All acceptance checks pass: True.

## Failure analysis (held-out test, chosen threshold)

- False negatives (person missed): 8.
- False positives (false alarm): 16.
- Correct: 64.
- false_negatives: mean person probability 0.2301, mean brightness 107.0 of 255, mean aspect ratio 1.20, mean size 0.85 megapixels.
- false_positives: mean person probability 0.5747, mean brightness 108.9 of 255, mean aspect ratio 1.19, mean size 0.74 megapixels.
- correct: mean person probability 0.4685, mean brightness 108.4 of 255, mean aspect ratio 1.27, mean size 0.75 megapixels.
- Failure image IDs are listed in cv_real_metrics.json. No dataset
  images are committed; see dataset_manifest.json for source URLs,
  authors and licences.

## Reproduce

From the repository root:

```
../venv/bin/python -m training.cv_real.download_dataset
../venv/bin/python -m training.cv_real.train
```
