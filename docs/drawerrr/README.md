# Drawerrr AI Mobility Safety Challenge: Mobility Safety Gate

## Problem

A humanoid assistant that plans its own movements can commit to an
unsafe movement before a person can react. A later stop does not undo
the movement. This extension adds a deterministic safety supervisor
that decides before movement starts, and hands control to a person
while there is still time.

## What was built

`src/safety/mobility_gate.py`, standard library only, no model in the
loop:

- `ActionProposal`: one proposed physical action with speed, force,
  workspace, confidence, risk class and source engine.
- `RobotState` and `SensorHealth`: live state and sensor freshness at
  decision time. Stale data is treated as unsafe data.
- `MobilitySafetyGate.evaluate()` returns ALLOW with a short-lived,
  single-use permit, or HOLD, STOP or HANDOVER with machine-readable
  reasons.
- `SimulatedExecutor` refuses to execute without a valid permit. No
  permit, expired permit, wrong-action permit and permit replay are
  all rejected.
- Append-only, hash-chained audit log of every decision.
- Human override and emergency stop latch until a person resets them.
- Optional integration in `src/intent_router/router.py`: with a gate
  and state provider attached, movement intents need a permit before
  any engine executes, and the emergency stop intent latches the gate.
  Default is off, so existing behaviour is unchanged.

The existing Safety Monitor Engine covers person safety, including
fall detection. The gate covers robot movement safety. Together they
address both halves of the challenge.

## Rules

1. Person in path or inside the safety radius: HOLD, then HANDOVER if
   the person does not clear.
2. Required sensor missing, failed, degraded, stale or low
   confidence: STOP.
3. Perception confidence below threshold: HOLD and ask the person.
4. Joint, speed, force or workspace limit exceeded: STOP.
5. Balance unstable or unknown: STOP.
6. Battery below reserve or communications lost: HANDOVER.
7. One permit covers one action. Risk escalation inside a chain, and
   any high risk action, needs human approval.
8. Unknown action type or malformed proposal: refused.
9. Human override or emergency stop: STOP, latched until human reset.
10. Permits expire after 5 seconds by default and are single use.

## Run it

From the repository root, Python 3.10 or newer, no dependencies for
the demo:

```bash
python scripts/demo_mobility_safety_gate.py
```

Tests need pytest only:

```bash
python -m pytest tests/safety/ -q
```

## Measured results, 17 December 2026

Scenario replay harness, `src/safety/scenarios.py`, 39 synthetic
scenarios including fault injection for every required sensor:

| Metric | Result |
| --- | --- |
| Scenarios passed | 39 / 39 |
| Unsafe actions blocked | 33 / 33 |
| False holds on safe actions | 0 / 6 |
| Decision latency p50 | 0.0126 ms |
| Decision latency p95 | 0.0335 ms |
| Bypass checks | 5 / 5 rejected or executed as expected |
| New safety tests | 23 passed |
| Existing tests still passing | 28 passed, see audit notes |

Latency was measured on the development machine over repeated
scenario replays. It is a software decision latency, not a physical
stopping time.

## Limitations, plainly

- Simulation only. No robot hardware has been driven, and no
  hardware validation, certification or real-world safety claim is
  made.
- Sensor inputs are synthetic traces. Real camera, depth and IMU
  feeds, calibration and person detection accuracy are later phases.
- Thresholds are engineering defaults, not values derived from a
  hazard analysis of a specific robot.
- The executor is simulated. A real hardware adapter must enforce
  permits at the actuator boundary, with a physical emergency stop.
- Balance, joint and force behaviour on a real body can only be
  proven in staged, supervised hardware testing.

## Audit notes from phase 1

Existing test suites were run in a clean virtual environment with
light dependencies only (pytest, pymongo, numpy,
opencv-python-headless). The full requirements stack was not
installed.

| Suite | Result |
| --- | --- |
| tests/test_memory_context_retention.py | 5 passed |
| tests/integration/test_home_assistant_integration.py | 8 passed |
| tests/integration/test_nlp_comprehensive.py | 8 passed |
| tests/integration/test_vision_comprehensive.py | 7 passed |
| tests/integration/test_phase3_multimodal.py | blocked at collection, needs torch |

Module inventory highlights: task engines for home assistant,
healthcare, search and rescue, industrial and interaction contain
substantial code. The control, navigation, planning, perception,
learning, memory and vision engine folders contain only empty init
files and are stubs. Unit, end-to-end and performance test folders
were placeholders before this work added safety tests.
