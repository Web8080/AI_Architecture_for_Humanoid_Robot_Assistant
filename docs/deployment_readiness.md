# Deployment Readiness Scorecard

Author: Victor Ibhafidon
Assessed: 18 December 2026, against evidence in this repository.

## The score, plainly

- **Software deployment readiness: 80% (28 of 35 checklist items).**
  The software is ready to deploy into simulation and against mock
  hardware, and ready for a hardware integration team to build real
  drivers behind the HAL.
- **Overall readiness including hardware: 70% (28 of 40).**
- **Physical robot readiness: not ready.** No physical robot has run
  this software. Hardware validation scores 0 of 5. Nothing here
  certifies the system safe on a real robot, and 100% is not claimed.

Every item below is scored only on evidence that exists in the repo
and was executed on 18 December 2026. Unrun, aspirational or
documentation-only claims score zero.

## Checklist

### Perception and computer vision: 3 of 5

- [x] Reproducible CV training pipeline, CPU only, fixed seed:
  `training/cv_safety/`
- [x] Held-out evaluation with per-class metrics and confusion
  matrix: `evaluation/results/cv_safety_metrics.md`
  (synthetic test accuracy 0.9531, macro F1 0.9531)
- [x] Portable model artifact plus model card:
  `models/vision/safety_scene_classifier.npz`,
  `models/vision/safety_scene_classifier_model_card.md`
- [ ] Trained and validated on real labelled robot camera data.
  Current model is a synthetic-data baseline only.
- [ ] Real-time detection, segmentation, depth and tracking
  validated on target compute. Modules exist, light-stack evidence
  does not.

### Language and NLP: 4 of 5

- [x] Reproducible intent training pipeline, fixed seed:
  `training/nlp_intent/`
- [x] Held-out evaluation with per-class metrics:
  `evaluation/results/nlp_intent_metrics.md` (synthetic test
  accuracy 1.0000 on template data, which measures fit to the
  synthetic templates, not real speech performance)
- [x] Portable model artifact plus model card:
  `models/nlp/intent_classifier.npz`,
  `models/nlp/intent_classifier_model_card.md`
- [x] Intent router with 84 normalisations and 42 engine mappings,
  safety intents routed, movement gated:
  `src/intent_router/router.py`
- [ ] Trained and validated on real labelled utterances, with ASR
  and TTS measured end to end on target hardware.

### Safety gate: 5 of 5

- [x] Deterministic pre-movement supervisor, ALLOW with expiring
  single-use permit, HOLD, STOP, HANDOVER:
  `src/safety/mobility_gate.py`
- [x] Ten deterministic rules covering person in path, stale or
  degraded sensors, confidence, joint, speed, force and workspace
  limits, balance, battery, cascading actions, override, expiry
- [x] Scenario replay harness with fault injection, 39 of 39
  scenarios, 33 of 33 unsafe blocked: `src/safety/scenarios.py`,
  `docs/drawerrr/README.md`
- [x] Hash-chained append-only audit log of every decision
- [x] Wired into the intent router, movement needs a permit,
  emergency stop intent latches the gate

### Control and hardware abstraction: 3 of 5

- [x] HAL contracts for sensors, actuators and e-stop:
  `src/hal/interfaces.py`
- [x] Mock adapters with fault injection feeding the safety gate:
  `src/hal/mock.py`
- [x] Contract tests, 7 passing: `tests/test_hal_contracts.py`
- [ ] Real hardware drivers (ROS 2 or vendor SDK) behind the HAL
- [ ] Locomotion and balance control implemented and tuned

### Testing: 4 of 5

- [x] Light test suite passing, 90 tests on 18 December 2026
  (51 baseline, 7 HAL contract, 26 NLP model, 6 CV model)
- [x] Safety scenario and bypass tests in the suite
- [x] CI workflow running headers, compile, light tests, demo and
  health check: `.github/workflows/ci.yml`
- [x] Author header verification for every Python file:
  `scripts/check_author_headers.py` (148 of 148)
- [ ] Full heavy-stack suite green. The Phase 3 multimodal suite
  needs torch and is blocked in the light environment, pre-existing.

### Deployment package: 4 of 5

- [x] Light CPU-only requirements that install and run:
  `requirements-light.txt`
- [x] Health check with structured JSON logging, fails closed,
  6 of 6 subsystems passing: `scripts/health_check.py`
- [x] Deployment config example with simulation, mock and
  supervised modes: `configs/deployment.example.yaml`
- [x] Dockerfile and docker-compose for the light stack, YAML and
  config syntax validated. The image was not built in the
  assessment environment because Docker is not installed there, so
  a built-image claim is not made.
- [ ] Target-device image (for example Jetson) built, tested and
  measured on the device

### Documentation: 5 of 5

- [x] README with measured metrics and commands that were run
- [x] Operator guide: modes, start-up, staged bring-up, rollback,
  incident response: `docs/operator_guide.md`
- [x] Model cards for both trained baselines
- [x] Safety case summary and limitations, plainly stated
- [x] This scorecard with evidence links per item

### Hardware validation: 0 of 5

- [ ] Sensor drivers verified against ground truth on a bench
- [ ] E-stop wiring and stop latency measured physically
- [ ] Joint, force and balance limits proven on the real body
- [ ] Person-in-path behaviour validated with real people at
  measured distances
- [ ] Supervised real-world operation with audit review

## Remaining gaps, in order

1. Real labelled data for perception and language, retrain and
   re-evaluate both baselines, replace synthetic metrics.
2. A named target robot and real HAL drivers.
3. Locomotion and balance control.
4. Staged supervised bring-up per `docs/operator_guide.md`,
   with measured stop latency and calibration records.
5. Target-device deployment image built and measured.
6. Heavy-stack test suite (torch multimodal) run and green.

Until items 1 to 4 are done, the correct deployment target is
simulation and mock hardware only.
