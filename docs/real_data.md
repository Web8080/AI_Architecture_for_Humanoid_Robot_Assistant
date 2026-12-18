# Real Data: Sources, Licences and the Kaggle/Roboflow Route

Author: Victor Ibhafidon

Phase 2 trained on real data obtained without an account, because
no Kaggle or Roboflow credentials were available in the build
environment and accounts must not be created on the author's
behalf. Datasets themselves are not committed. Download scripts
verify SHA256 checksums and record source and licence.

## Data used

- Computer vision: Open Images Dataset validation split,
  deterministic subset, seed 42, 440 images selected from eligible
  pools, one 64x128 person or no-person window per image.
  Annotations CC BY 4.0 (Google LLC), images listed CC BY 2.0 in
  official metadata with per-image attribution in
  training/cv_real/dataset_manifest.json. Google gives no
  per-image warranty, re-verify before commercial redistribution
  of the images. Source:
  https://storage.googleapis.com/openimages/web/index.html
  Reproduce: python -m training.cv_real.download_dataset, then
  python -m training.cv_real.train
- NLP: CLINC150, real crowdsourced utterances, CC BY 3.0,
  Larson et al. 2019, official splits, 15,000 train, 3,000
  validation, 4,500 test over 150 intents plus out-of-scope sets.
  Source: https://github.com/clinc/oos-eval pinned commit in
  training/nlp_real/dataset_manifest.json.
  Reproduce: python -m training.nlp_real.download, then
  python -m training.nlp_real.train

## Kaggle and Roboflow route, ready when a key exists

Verified candidate datasets, checked 18 December 2026:

- Roboflow Universe, People by datasets, listed CC BY 4.0,
  curated from a 25k COCO-2017 sample:
  https://universe.roboflow.com/datasets-p8xs3/people-kahye-uwmuc
  Caveat: COCO image copyright stays with Flickr owners under
  varied licences, per-image checks still apply commercially.
- Roboflow Universe, Person Detection by Projects, listed
  CC BY 4.0, 998 images:
  https://universe.roboflow.com/projects-y272a/person-detection-lder5
  A quick external test set for the window classifier.
- Roboflow INRIA Person listings, listed CC BY 4.0 on Roboflow.
  Caveat: original INRIA release terms are not a clean permissive
  licence, verify rights before relying on the label.
- Kaggle COCO128 by Ultralytics: pipeline smoke test only at
  this scale.

To use them: create a Roboflow or Kaggle account, generate an API
key, store it only in the environment (ROBOFLOW_API_KEY, or
KAGGLE_USERNAME and KAGGLE_KEY, see .env.example pattern), never
in code or git. Then download into data/cv_real/ (gitignored),
record source, licence and SHA256 in the dataset manifest, keep
image-level splits with a fresh untouched test set, and retrain
with training/cv_real/train.py. The same manifest and checksum
discipline applies to any Kaggle NLP dataset.
