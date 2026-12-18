# Operator Guide: Deployment, Bring-Up, Rollback and Safety Case

Author: Victor Ibhafidon

This guide covers running the robot software in simulation, against
mock hardware, and the staged procedure for first contact with a real
robot. It does not certify the system safe on any physical robot.
No physical robot has run this software yet.

## Modes

Configuration lives in `configs/deployment.example.yaml`. Copy it to
`configs/deployment.yaml` and set `mode`:

- `simulation`: mock HAL adapters only, no hardware touched.
- `mock_hardware`: same adapters, used for contract and fault tests.
- `supervised_hardware`: real drivers behind the HAL interfaces,
  a trained operator present, e-stop in hand, only after the staged
  bring-up below is complete and signed off.

## Start-up sequence (simulation and mock)

1. Install light dependencies: `pip install -r requirements-light.txt`
2. Run the health check: `python scripts/health_check.py`
   Every subsystem must report `check_pass`. Do not start on a
   failed required check.
3. Run the safety gate demo: `python scripts/demo_mobility_safety_gate.py`
4. Run the light test suite (see README) after any change.

## Safety case summary

The claim: no movement starts without a permit from the Mobility
Safety Gate (`src/safety/mobility_gate.py`), and the gate refuses,
holds, stops or hands over to a person on unsafe state.

Evidence in this repo:

- Deterministic rules, no model in the decision loop: person in
  path, stale or degraded sensors, low perception confidence,
  joint, speed, force and workspace limits, unstable balance,
  critical battery, cascading actions, human override and e-stop
  latch, expiring single-use permits.
- Scenario replay harness with fault injection:
  `src/safety/scenarios.py`, results in `docs/drawerrr/README.md`.
- Hash-chained append-only audit log of every decision.
- HAL contract tests proving mock sensors, joint limits and e-stop
  behaviour feed the gate correctly: `tests/test_hal_contracts.py`.
- Health check fails closed: `scripts/health_check.py`.

Limits of the claim: the gate decides on the state it is given.
Sensor truth, actuator response, stopping distance, balance control
and e-stop wiring are hardware properties that simulation cannot
prove. They are proven only in staged bring-up, below.

## Staged hardware bring-up checklist

Each stage needs a named operator, a written pass record, and the
previous stage signed off. Stop at any unexpected movement.

1. Bench, no power to actuators: real sensor drivers behind the HAL,
   verify readings, timestamps and fault reporting against ground
   truth. E-stop read path verified.
2. Actuators powered, robot restrained or on a stand, joint limits
   set conservatively in config: single-joint movements through the
   gate at low speed, verify permit flow, stop latency measured with
   external timing, e-stop cut verified physically.
3. Standing, tethered, spotter present: balance state reporting,
   person-in-path hold and handover with a real person at measured
   distances, degraded sensor drills (cover camera, disconnect
   depth) must produce STOP.
4. Supervised movement in a closed area: short paths, speed caps
   raised in steps, battery and comms loss drills, full audit log
   review after every session.
5. Supervised operation near people only after stages 1 to 4 pass,
   a written risk assessment exists, and local regulations for the
   deployment setting are met.

Calibration tasks inside bring-up: camera and depth extrinsics,
IMU orientation, joint zero positions, force sensor offsets,
person detection distance thresholds on real bodies and clothing.

## Rollback

- Software: every deployment is a git commit. Roll back with
  `git checkout <previous-known-good-commit>`, rerun the health
  check and light tests, then restart. Model artifacts are versioned
  in `models/` with model cards, roll back model and code together.
- Configuration: keep the previous `configs/deployment.yaml`.
  Restoring it and restarting is the config rollback.
- Hardware state: after any rollback, the robot returns to
  `simulation` mode until the health check passes and an operator
  re-enables supervised mode deliberately.
- A latched safety stop is never cleared by rollback or restart
  automation. A person clears it after the cause is understood.

## Incident response

1. Press the physical e-stop. Software state is secondary.
2. Preserve the audit log and health check output.
3. Record what the gate decided and what the robot did. Any gap
   between the two is a stop-work defect until explained.
4. Do not resume supervised operation until the cause is fixed,
   covered by a new scenario or contract test, and the full light
   suite passes.
