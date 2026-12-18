# Person Window Real-Data Classifier Model Card

## Model

- Artifact: `models/vision/person_window_real_classifier.npz`
- Artifact SHA256: `fcd9a81f7a8c57c4a8fa1e3f9057464bc30ce280b670dd0ff2d6d32d33f25093`
- Type: logistic regression over HOG plus spatial colour histogram
  features (2028 features), saved as a portable
  .npz file. Prediction needs only numpy and OpenCV, no pickle.
- Classes: no_person, person. Input: one three channel BGR
  window (resized to 64 wide by 128 high). Output: label plus
  person probability,
  with per-class probabilities from `training/cv_real/predict.py`.
- Decision threshold: 0.39, chosen on the
  validation split to favour person recall. Callers can apply
  their own threshold to the person probability instead.
- Author: Victor Ibhafidon.

## Intended use

A real-data perception baseline for the humanoid robot mobility
pipeline: does this candidate window contain a person. It is
the window classifier a sliding-window or proposal-based
detector would call. It is
the real-image counterpart to the synthetic safety scene
classifier in `training/cv_safety`, and the two artifacts and
metric reports are kept separate.

It is intended for development and simulation only. On its own
it does not localise the person in a frame or judge whether
they are in the robot path,
and its output must not be the sole basis for movement decisions.

## Training data

- Real photographs from the Open Images Dataset validation split,
  subset selected deterministically (seed 42) by
  `training/cv_real/download_dataset.py`. Exact images, authors,
  licences and checksums are in
  `training/cv_real/dataset_manifest.json`. Images are not
  committed to the repository.
- Annotations: CC BY 4.0, Google LLC. Images: listed as CC BY 2.0
  in the official metadata, kept only when the licence field is
  exactly that licence, with author attribution in the manifest.
- 440 images, 220 per class. Stratified
  60/20/20 split by image: train 264, validation
  88, held-out test 88.
  Augmentation (flip, shifts, brightness) on training only.
- Labels are human-verified. Person windows crop the largest
  usable Person box (height at least 0.30 of image height, area
  at least 0.03, not a group box, not a depiction). No_person
  windows crop deterministically from images where Person was
  verified absent and no person-related label (Man, Woman, Boy,
  Girl, Human face, Human body, other Human parts) is present.

## Metrics

Held-out test split, from the training run that produced this
card. Full detail in `evaluation/results/cv_real_metrics.md` and
`evaluation/results/cv_real_metrics.json`.

- Accuracy: 0.7273
- Balanced accuracy: 0.7273
- Macro F1: 0.7250
- ROC AUC: 0.7996
- Person recall: 0.8182 (false negative rate 0.1818)
- False alarm rate: 0.3636
- Expected calibration error: 0.0846
- Mean single-image latency on the training machine: 1.661 ms per image (602.0 FPS), feature extraction
  included, measured through the saved artifact.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no_person | 0.7778 | 0.6364 | 0.7000 | 44 |
| person | 0.6923 | 0.8182 | 0.7500 | 44 |

## Limitations

- Window classification with hand-crafted features on 440 
  diverse web photographs, one window per image. Small people,
  occluded people, people at the frame edge and unusual
  viewpoints will be missed, and scanning a full frame needs a
  proposal or sliding-window stage that is not built here.
- Open Images photographs are not robot camera imagery. Indoor
  robot viewpoints, motion blur, low light and the robot own
  camera geometry are not represented.
- No frame-level localisation or path judgement yet. A detector
  with non-maximum suppression and path geometry is the right
  next step, with this classifier as its window baseline.
- Acceptance thresholds and pass or fail are in the metrics
  report. A pass is a baseline bar, not a safety certification.
