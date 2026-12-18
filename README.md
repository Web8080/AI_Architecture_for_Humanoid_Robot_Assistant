# Humanoid Robot Assistant: AI Brain Architecture

Author: Victor Ibhafidon

A modular AI architecture for a humanoid robot assistant: language,
vision, memory, intent routing and task engines, with a deterministic
Mobility Safety Gate that no movement can bypass. Designed for benign
applications including search and rescue, healthcare assistance,
industrial inspection and research.

## Readiness, honestly

- **Software deployment readiness: 80%** (28 of 35 evidence-backed
  checklist items). Ready to deploy into simulation and against mock
  hardware, and ready for real drivers to be built behind the HAL.
- **Overall including hardware: 70%** (28 of 40).
- **Physical robot: not ready.** No physical robot has run this
  software. Hardware validation is 0 of 5. Nothing here certifies
  the system safe on a real robot.

Full scored checklist with evidence: [docs/deployment_readiness.md](docs/deployment_readiness.md).
Operator procedure, staged bring-up and rollback: [docs/operator_guide.md](docs/operator_guide.md).

## Quick start (light stack, CPU only)

Every command below was run and verified on 18 December 2026.

```bash
git clone https://github.com/Web8080/AI_Architecture_for_Humanoid_Robot_Assistant.git
cd AI_Architecture_for_Humanoid_Robot_Assistant
python3 -m venv venv
venv/bin/pip install -r requirements-light.txt

# Safety gate demo, no dependencies beyond the standard library
python3 scripts/demo_mobility_safety_gate.py

# Health check, structured JSON output, fails closed
venv/bin/python scripts/health_check.py

# Light test suite, see CI for current count
venv/bin/python -m pytest tests/test_memory_context_retention.py \
  tests/integration/test_home_assistant_integration.py \
  tests/integration/test_nlp_comprehensive.py \
  tests/integration/test_vision_comprehensive.py \
  tests/safety tests/test_hal_contracts.py \
  tests/test_nlp_intent_model.py tests/test_cv_safety_model.py -q
```

The full research stack (PyTorch, ROS 2, TensorRT, Detectron2 and
more) is in `requirements.txt`. It is not needed for the safety gate,
HAL mocks, training baselines, health check or light tests. The
Phase 3 multimodal test suite needs torch and does not run in the
light environment.

## Mobility Safety Gate

`src/safety/mobility_gate.py` is a deterministic supervisor between
planning and execution. Nothing moves without its permit. It returns
ALLOW with a short-lived single-use permit, or HOLD, STOP or HANDOVER
to a person, with machine-readable reasons. Rules cover person in
path, stale or degraded sensors, low perception confidence, joint,
speed, force and workspace limits, unstable balance, critical
battery, cascading actions, human override and e-stop latch, and
permit expiry. Every decision is written to a hash-chained audit log.

Measured 18 December 2026: 39 of 39 replay scenarios passed, 33 of 33
unsafe actions blocked, 0 false holds, permit bypass checks 5 of 5,
decision latency p50 about 0.013 ms on the development machine.
That is software decision time only, not hardware stopping time.
Details: [docs/drawerrr/README.md](docs/drawerrr/README.md).

## NLP intent model: training and evaluation

Reproducible pipeline in `training/nlp_intent/`. Data is synthetic
and labelled as such: seed phrases derived from the 84 intent aliases
in `src/intent_router/router.py`, plus synthetic sentence templates
with slot fills, 2,580 examples across 43 canonical intents, seed 42,
stratified 70/15/15 split with the test set held out. Model is TF-IDF
plus logistic regression, saved as a portable numpy artifact at
`models/nlp/intent_classifier.npz` with a model card.

Held-out synthetic test: accuracy 1.0000, macro F1 1.0000, safety
intents `emergency_stop`, `danger_alert` and `check_safety` each
F1 1.0000, median inference latency 0.07 ms per example. A perfect
score on synthetic template data measures fit to those templates,
not real speech performance. Retraining on real labelled utterances
is required before deployment. Full results:
[evaluation/results/nlp_intent_metrics.md](evaluation/results/nlp_intent_metrics.md).

```bash
venv/bin/python -m training.nlp_intent.train
venv/bin/python -m training.nlp_intent.predict "stop right now, emergency"
```

## Computer vision model: training and evaluation

Reproducible pipeline in `training/cv_safety/`. Data is synthetic
and labelled as such: 1,600 procedurally generated 128x128 scenes,
400 per class (`clear_path`, `person_in_path`, `obstacle_in_path`,
`hazard_object`), seed 42, stratified 60/20/20 split with the test
set held out. Model is HOG plus colour histogram features with
logistic regression, saved as a portable artifact at
`models/vision/safety_scene_classifier.npz` with a model card.

Held-out synthetic test: accuracy 0.9531, macro F1 0.9531, mean
inference latency 2.16 ms per image on the development machine.
This is a baseline trained on synthetic data, not a replacement for
YOLO or real perception. It must be retrained and validated on real
labelled robot camera data before deployment, the real-data path is
`training/finetune_yolov11.py`. Full results:
[evaluation/results/cv_safety_metrics.md](evaluation/results/cv_safety_metrics.md).

```bash
venv/bin/python -m training.cv_safety.train
```

## Real-data models: training and evaluation (phase 2)

Trained on real data, held-out test sets, thresholds set before
test evaluation. Synthetic results above stay separate. Dataset
sources, licences and the Kaggle/Roboflow route:
[docs/real_data.md](docs/real_data.md). No Kaggle or Roboflow
credentials were available, so account-free real datasets were
used and the key-based route is documented ready to run.

### CV person-window classifier, real images

Open Images validation subset, seed 42, 440 images, one 64x128
person or no-person window per image, stratified 60/20/20 split,
held-out test 88 windows. Annotations CC BY 4.0, images CC BY 2.0
per official metadata with per-image attribution in the manifest.
HOG plus colour features, logistic regression, artifact
`models/vision/person_window_real_classifier.npz`.

Held-out test at the validation-chosen threshold 0.39: accuracy
0.7273, balanced accuracy 0.7273, macro F1 0.7250, person recall
0.8182, person false negative rate 0.1818, false alarm rate
0.3636, ROC AUC 0.7996, calibration ECE 0.0846, latency 1.661 ms
per window (602 FPS). All five acceptance thresholds passed.
False alarm rate is too high for this output to gate movement on
its own. Full results:
[evaluation/results/cv_real_metrics.md](evaluation/results/cv_real_metrics.md).

```bash
venv/bin/python -m training.cv_real.download_dataset
venv/bin/python -m training.cv_real.train
```

### NLP intent classifier, real utterances

CLINC150, CC BY 3.0, official splits: 15,000 train, 3,000
validation, 4,500 test, 150 intents, plus 1,000 out-of-scope test
utterances. TF-IDF plus logistic regression, artifact
`models/nlp/clinc150_intent_classifier.npz`, confidence threshold
0.16 chosen on validation only for out-of-scope rejection.

Held-out test: accuracy 0.9160, macro F1 0.9155, weighted F1
0.9155, calibration ECE 0.0909, median latency 0.0400 ms.
Out-of-scope recall 0.4950 against a 0.50 threshold: that gate
failed by 5 examples, is reported as failed, and was not retuned
on test. Out-of-scope AUROC 0.9321. CLINC150 has no safety
intents, emergency stop and danger handling stay on deterministic
rules and the safety gate, never on this model. Full results:
[evaluation/results/nlp_real_metrics.md](evaluation/results/nlp_real_metrics.md).

```bash
venv/bin/python -m training.nlp_real.download
venv/bin/python -m training.nlp_real.train
```

## Regulation and standards metrics

Measured accuracy and safety metrics mapped to ISO 10218,
ISO/TS 15066, IEC 61508, IEC 62443 and EU AI Act Article 15
themes, with internal thresholds and pass or fail status, in
[docs/regulation_metrics.md](docs/regulation_metrics.md). This is
evidence toward compliance, not certification and not a SIL or
conformity claim.

## Security

Research basis and full audit: [docs/security_research.md](docs/security_research.md)
and [docs/security_audit.md](docs/security_audit.md), mapped to
ROS 2 SROS2, IEC 62443, NIST, OWASP IoT and LLM guidance, ENISA
and EU AI Act cybersecurity themes. Reporting route in
[SECURITY.md](SECURITY.md).

Found and closed in phase 2:

- Two hardcoded third-party API keys removed from code. They were
  in git history, so both must be rotated at the providers.
  Secrets now come only from the environment, .env.example ships
  empty values, and a CI secret scan blocks regression.
- Safety gate is mandatory: movement intents fail closed without
  a gate and state provider. Simulation override is explicit and
  logged. Language output cannot assert human approval, risk
  class or confidence, risk comes from a policy table, approval
  only from a trusted caller, and permits are consumed
  immediately before execution so they cannot be replayed.
- Spoofed state fails closed: NaN or non-finite sensor, battery,
  distance and joint values are refused, duplicate sensor reports
  are rejected, malformed intents are refused, route rate
  limiting applies per session.
- Model artifacts are SHA256 manifest verified in the health
  check and CI, loading uses allow_pickle=False, torch.load uses
  weights_only=True, no eval, exec, pickle, shell=True or unsafe
  yaml anywhere, verified by scan.
- Docker compose: localhost-only ports, no privileged container,
  capability drop, required secrets with no defaults, pinned
  monitoring images. Weather APIs moved to HTTPS, request
  timeouts added, os.system replaced with subprocess list form.
- Supply chain: light requirements pinned exactly, pip-audit and
  SBOM generation in CI, Dependabot configured, unpinned git
  dependencies removed, CI runs with read-only permissions.
- Audit log supports optional HMAC chaining via AUDIT_HMAC_KEY
  from the environment.

Accepted remaining risks are listed in the audit doc, including
no authentication layer yet because no server code exists, and
hardware items such as secure boot that need vendor support.


## MLOps

Real MLOps lives in `mlops/`, built lightweight on the standard
library plus numpy so it runs in the light environment and CI
with no server. MLflow and DVC were not installed: they are heavy
for this stack, so the same concepts are implemented directly
(experiment tracking, model registry, data versioning, drift
monitoring, retraining pipelines) with the upgrade path below.

- `mlops/experiments/`: run tracking. Every training run logs
  params, metrics, dataset version, seed, git commit and artifact
  SHA256 to `runs.jsonl`. Phase 1 and 2 runs are backfilled from
  their evaluation files and marked as backfilled. Training
  pipelines log live runs automatically.
- `mlops/registry/`: versioned model registry with stages
  candidate, staging, production, archived. Promotion to
  production is gated on the documented accuracy and safety
  thresholds, artifact checksum verification against the registry
  and `models/MANIFEST.sha256`, and a recorded passing test
  suite. Blocked promotions are recorded, never silent.
- `mlops/versioning/`: dataset manifests with source, licence,
  download script, SHA256, split sizes, seed and version tag,
  plus a verify command. Dataset files stay out of git.
- `mlops/monitoring/`: drift and performance monitoring with
  population stability index and KS statistic on confidence
  distributions, confidence drop and latency alerts. Demo on real
  CLINC150 held-out data: in-scope test versus out-of-scope test
  gave PSI 3.6474, major drift, KS 0.7420, mean confidence
  0.8179 to 0.2495, alert raised as designed. Report in
  `mlops/monitoring/reports/clinc150_drift_demo.md`.
- `mlops/pipelines/`: one-command retraining pipeline, data
  verification, training, evaluation, gate check, registry
  update and report. Smoke mode runs in CI with no downloads.
  Promotion is never automatic, a human promotes through the
  registry CLI.

Current registry state:

| Model | Version | Stage | Gates | Key held-out metric |
|---|---|---|---|---|
| cv_safety_synthetic | 1.0.0 | staging | pass | accuracy 0.9531, synthetic |
| nlp_intent_synthetic | 1.0.0 | staging | pass | accuracy 1.0000, synthetic |
| cv_person_real | 1.0.0 | candidate | pass | person recall 0.8182, Open Images |
| nlp_clinc150_real | 1.0.0 | candidate | blocked | accuracy 0.9160, OOS recall 0.4950 under 0.50 gate |

No model is in production yet. The CLINC150 model cannot be
promoted until out-of-scope recall passes on fresh held-out
evaluation. The CV real model passes its gates but its false
alarm rate is too high to gate movement alone, so promotion
needs a recorded human decision.

```bash
venv/bin/python -m mlops.cli experiments list
venv/bin/python -m mlops.cli experiments compare cv-safety-synthetic-v1 cv-person-real-v1
venv/bin/python -m mlops.cli registry list
venv/bin/python -m mlops.cli registry check nlp_clinc150_real
venv/bin/python -m mlops.cli registry promote cv_person_real 1.0.0
venv/bin/python -m mlops.cli registry rollback cv_person_real
venv/bin/python -m mlops.cli data list
venv/bin/python -m mlops.cli data verify
venv/bin/python -m mlops.cli monitor check
venv/bin/python -m mlops.cli monitor demo
venv/bin/python -m mlops.cli pipeline smoke
venv/bin/python -m mlops.cli pipeline nlp_clinc150_real --dry-run
```

Upgrade path: MLflow can replace the JSONL tracker and registry
file when a tracking server is justified, DVC can replace dataset
manifests when data volume needs a remote store, Kubeflow or
scheduled GitHub Actions can orchestrate retraining when datasets
are cached, and Triton can serve models when target compute is
named. None of those are present today and none are claimed.
The retraining workflow is manual dispatch only because full
retraining needs dataset downloads and a human promotion
decision.

## Hardware abstraction layer

`src/hal/interfaces.py` defines sensor, actuator and e-stop
contracts. `src/hal/mock.py` provides simulated adapters with fault
injection (freeze, degrade, fail, e-stop) that feed the safety gate,
covered by contract tests in `tests/test_hal_contracts.py`. Real
drivers implement the same contracts during staged bring-up. Mock
adapters prove software behaviour only, nothing about a physical
robot.

## Deployment

- `requirements-light.txt`: CPU-only dependencies for the light stack.
- `configs/deployment.example.yaml`: simulation, mock and supervised
  modes, safety gate limits, model paths, logging.
- `scripts/health_check.py`: per-subsystem pass or fail with
  structured JSON logs, non-zero exit on failure.
- `Dockerfile` and `docker-compose.yml`: light simulation image.
  Config syntax validated, the image was not built in the assessment
  environment, so no built-image claim is made.
- `.github/workflows/ci.yml`: security scan, dependency audit,
  SBOM, author headers, compile check, light tests, demo and
  health check on every push, read-only permissions.
- Every Python file starts with a title and author header, verified
  by `scripts/check_author_headers.py`.

## What exists, and what is a stub

Working and tested in the light stack: Mobility Safety Gate, HAL
mocks, intent router (84 normalisations, 42 engine mappings), memory
system, home assistant, NLP and vision comprehensive suites, trained
NLP and CV baselines. Engine folders for control, learning, memory,
navigation, perception, planning and vision under `src/engines/`
contain stubs. Locomotion, balance control, real hardware drivers
and locomotion-grade perception is not built yet. The longer-term research
architecture, roadmap and engine catalogue are in
[PROJECT_ROADMAP.md](PROJECT_ROADMAP.md) and
[STRUCTURE.md](STRUCTURE.md), read them as plans, not as shipped
capability.

## Limitations

- No hardware testing yet. Balance, joint and force limits,
  calibration, e-stop wiring and stopping distance can only be
  proven on a real robot, supervised, in stages.
- Synthetic model metrics do not transfer to real speech or real
  camera images. Real-data models are baselines: CV test is 88
  windows, NLP out-of-scope recall missed its threshold, and both
  need larger, robot-viewpoint, fresh held-out evaluation.
- The multimodal suite needs the heavy torch stack and is unverified
  in the light environment.

## License and contact

MIT License, Copyright (c) 2025 Victor Ibhafidon, Bastion Shield
Technologies. See [LICENSE](LICENSE).

- Author: Victor Ibhafidon
- Repository: [github.com/Web8080/AI_Architecture_for_Humanoid_Robot_Assistant](https://github.com/Web8080/AI_Architecture_for_Humanoid_Robot_Assistant)
