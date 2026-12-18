# Safety Scene Classifier Model Card

## Model

- Artifact: `models/vision/safety_scene_classifier.npz`
- Type: logistic regression over HOG plus spatial colour histogram
  features (8484 features), saved as a
  portable .npz file. Prediction needs only numpy and OpenCV, no pickle.
- Classes: clear_path, person_in_path, obstacle_in_path, hazard_object.
- Input: one 128x128 three channel BGR image (other
  sizes are resized). Output: label plus confidence, with a probability
  per class available from `training/cv_safety/predict.py`.
- Author: Victor Ibhafidon.

## Intended use

A baseline scene safety classifier for the humanoid robot mobility
pipeline. It provides a simple perception signal of the kind the Mobility
Safety Gate in `src/safety/mobility_gate.py` consumes, for example whether
a person is in the path, so the training, evaluation and prediction loop
can be exercised end to end on CPU.

It is intended for development and simulation only. It is not intended
for deployment on a real robot, and its output must not be the sole basis
for movement decisions.

## Training data

- Synthetic data only. Procedurally generated scenes drawn with numpy and
  OpenCV, no real camera images. There is no usable real image dataset in
  the repository yet.
- 400 images per class, 1600
  images total, 128x128 BGR,
  seed 42.
- Stratified 60/20/20 split: train 960,
  validation 320, held-out test
  320.
- Scenes show a wall and floor background, a path corridor, distractor
  shapes outside the corridor in every class, and a person, crate
  obstacle, hazard (flame blob or warning triangle) or an empty corridor
  inside the corridor. Position, scale, colours, lighting, noise and blur
  are randomised with overlapping colour ranges across classes.

## Metrics

Held-out test split, from the training run that produced this card.
Full detail in `evaluation/results/cv_safety_metrics.md` and
`evaluation/results/cv_safety_metrics.json`.

- Accuracy: 0.9531
- Macro F1: 0.9531
- Mean single-image latency on the training machine:
  2.160 ms per image (462.9 FPS),
  feature extraction included.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| clear_path | 0.9398 | 0.9750 | 0.9571 | 80 |
| person_in_path | 0.9500 | 0.9500 | 0.9500 | 80 |
| obstacle_in_path | 0.9625 | 0.9625 | 0.9625 | 80 |
| hazard_object | 0.9610 | 0.9250 | 0.9427 | 80 |

Confusion matrix, rows are true labels, columns are predicted labels:

| True \ Predicted | clear_path | person_in_path | obstacle_in_path | hazard_object |
|---|---|---|---|---|
| clear_path | 78 | 2 | 0 | 0 |
| person_in_path | 3 | 76 | 0 | 1 |
| obstacle_in_path | 1 | 0 | 77 | 2 |
| hazard_object | 1 | 2 | 3 | 74 |

## Limitations

- Baseline trained and evaluated on synthetic procedural images only.
  The metrics describe performance on held-out synthetic scenes from the
  same generator, not on real robot camera footage.
- Not a replacement for YOLO or real perception. It classifies a whole
  scene into one of four labels, it does not detect, localise or track
  objects, and it has no notion of distance or depth.
- Must be retrained and validated on real labelled robot camera data
  before any deployment, including checks under real lighting, occlusion,
  motion blur and camera viewpoints.
- The real-data path is `training/finetune_yolov11.py`, which fine-tunes
  YOLOv11 on robot-specific labelled data.
- Synthetic scenes are simplified drawings. Real people, obstacles and
  hazards vary far more than the generator covers, so expect a large
  domain gap until real data is used.

## Reproduce

From the repository root:

```bash
../venv/bin/python -m training.cv_safety.train
```

This regenerates the synthetic dataset under the fixed seed, retrains the
classifier, rewrites the artifact, this model card, and the metrics
report in `evaluation/results/`.
