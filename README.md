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

# Light test suite, 90 tests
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
- `.github/workflows/ci.yml`: author headers, compile check, light
  tests, demo and health check on every push.
- Every Python file starts with a title and author header, verified
  by `scripts/check_author_headers.py`.

## What exists, and what is a stub

Working and tested in the light stack: Mobility Safety Gate, HAL
mocks, intent router (84 normalisations, 42 engine mappings), memory
system, home assistant, NLP and vision comprehensive suites, trained
NLP and CV baselines. Engine folders for control, learning, memory,
navigation, perception, planning and vision under `src/engines/`
contain stubs. Locomotion, balance control, real hardware drivers
and real-data perception are not built yet. The longer-term research
architecture, roadmap and engine catalogue are in
[PROJECT_ROADMAP.md](PROJECT_ROADMAP.md) and
[STRUCTURE.md](STRUCTURE.md), read them as plans, not as shipped
capability.

## Limitations

- No hardware testing yet. Balance, joint and force limits,
  calibration, e-stop wiring and stopping distance can only be
  proven on a real robot, supervised, in stages.
- Both trained models use synthetic data. Their metrics do not
  transfer to real speech or real camera images.
- The multimodal suite needs the heavy torch stack and is unverified
  in the light environment.

## License and contact

MIT License, Copyright (c) 2025 Victor Ibhafidon, Xtainless
Technologies. See [LICENSE](LICENSE).

- Author: Victor Ibhafidon
- Repository: [github.com/Web8080/AI_Architecture_for_Humanoid_Robot_Assistant](https://github.com/Web8080/AI_Architecture_for_Humanoid_Robot_Assistant)
