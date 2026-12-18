"""
Title: Health Check
Author: Victor Ibhafidon

Deployment readiness health check. Reports pass or fail per
subsystem with structured JSON log lines, and exits non-zero when
any required subsystem fails. Run before deployment and in CI:

    python scripts/health_check.py

Checks software only. A passing health check says nothing about
physical robot safety, which needs staged supervised bring-up.
"""

import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("health_check")


def log_event(event, **fields):
    record = {"ts": round(time.time(), 3), "event": event}
    record.update(fields)
    logger.info(json.dumps(record))


def check(name, fn, required=True):
    start = time.monotonic()
    try:
        detail = fn()
        log_event("check_pass", check=name, detail=str(detail),
                  ms=round((time.monotonic() - start) * 1000, 2))
        return True
    except Exception as exc:  # report, never crash the whole check
        log_event("check_fail", check=name, required=required,
                  error=f"{type(exc).__name__}: {exc}",
                  ms=round((time.monotonic() - start) * 1000, 2))
        return not required


def check_safety_gate():
    from src.safety.mobility_gate import ActionProposal, Decision, MobilitySafetyGate
    from src.hal.mock import MockRobot

    robot = MockRobot()
    gate = MobilitySafetyGate()
    decision = gate.evaluate(
        ActionProposal(action_id="health-1", action_type="move_direction"),
        robot.gate_state(),
        robot.gate_sensor_health(),
    )
    assert decision.decision is Decision.ALLOW, decision
    robot.estop.request_stop()
    stopped = gate.evaluate(
        ActionProposal(action_id="health-2", action_type="move_direction"),
        robot.gate_state(),
        robot.gate_sensor_health(),
    )
    assert stopped.decision is Decision.STOP, stopped
    return "allow on clear path, stop on e-stop"


def check_hal():
    from src.hal.interfaces import JointCommand
    from src.hal.mock import MockRobot

    robot = MockRobot()
    assert robot.joints.execute(JointCommand("elbow_left", 0.5)).accepted
    assert not robot.joints.execute(JointCommand("elbow_left", 99.0)).accepted
    snap = robot.snapshot()
    assert len(snap.sensors) == 3
    return "mock sensors, joints and limits respond"


def check_intent_router():
    from src.intent_router.router import IntentRouter

    router = IntentRouter()
    assert len(router.intent_normalization_map) >= 80
    assert len(router.intent_engine_map) >= 40
    return (
        f"{len(router.intent_normalization_map)} normalisations, "
        f"{len(router.intent_engine_map)} engine mappings"
    )


def check_nlp_model():
    from training.nlp_intent.predict import IntentClassifier

    model = IntentClassifier()
    label, confidence = model.predict("stop right now, emergency")
    assert label == "emergency_stop", (label, confidence)
    return f"emergency_stop at {confidence:.2f} confidence"


def check_cv_model():
    from training.cv_safety.predict import SafetySceneClassifier

    model = SafetySceneClassifier()
    return f"classes loaded: {', '.join(model.classes)}"


def check_model_integrity():
    from scripts.verify_model_manifest import verify

    problems = verify()
    assert not problems, problems
    return "all model artifacts match MANIFEST.sha256"


def check_config():
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs", "deployment.example.yaml",
    )
    assert os.path.exists(path), "configs/deployment.example.yaml missing"
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    for key in ("mode:", "safety_gate:", "hal:"):
        assert key in text, f"{key} missing from deployment config"
    return "deployment config present with mode, safety_gate, hal sections"


def main() -> int:
    results = [
        check("safety_gate", check_safety_gate),
        check("hal_mock", check_hal),
        check("intent_router", check_intent_router),
        check("nlp_model", check_nlp_model),
        check("cv_model", check_cv_model),
        check("model_integrity", check_model_integrity),
        check("deployment_config", check_config),
    ]
    passed = sum(results)
    log_event("health_summary", passed=passed, total=len(results),
              status="healthy" if all(results) else "unhealthy")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
