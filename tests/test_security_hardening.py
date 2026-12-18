"""
Title: Security Hardening Tests
Author: Victor Ibhafidon

Proves the Mobility Safety Gate cannot be bypassed by injected
language, forged permits or spoofed sensors. Former xfail bypass tests now pass after phase 2 hardening.
track open audit findings (docs/security_audit.md) and are strict:
when a fix lands, remove the marker or the suite goes red.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from src.engines.base_engine import EngineResponse, EngineStatus, EngineTier
from src.intent_router.router import IntentRouter
from src.safety.mobility_gate import (
    ActionProposal,
    Decision,
    MobilitySafetyGate,
    Permit,
    RobotState,
    SensorHealth,
    SensorStatus,
    SimulatedExecutor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Recorded 18 Dec 2026 at main 36ed5ca. Update only by retraining
# and updating models/MANIFEST.sha256 in the same commit.
EXPECTED_MODEL_SHA256 = {
    "models/nlp/intent_classifier.npz":
        "79fe8f8de5ffd3208c7798164f8b2c267256457138d65fad9abcbfb20dcb7dde",
    "models/vision/safety_scene_classifier.npz":
        "55891815c17403f1d592f5afc8e21b60b8c0bd196db836a148ca46f037ec0207",
}


def healthy_sensors():
    return [SensorHealth(name=n) for n in ("camera", "depth", "imu")]


def proposal(**overrides):
    base = dict(action_id="a1", action_type="navigate_to",
                target="kitchen", source_engine="test")
    base.update(overrides)
    return ActionProposal(**base)


class StubEngine:
    """Movement engine stand-in that records execution."""

    def __init__(self):
        self.calls = 0

    def is_enabled(self):
        return True

    def execute(self, entities, context):
        self.calls += 1
        return EngineResponse(
            status=EngineStatus.SUCCESS, message="moved", data={},
            tier_used=EngineTier.TIER_3, execution_time=0.0,
            confidence=1.0)


def router_with_stub(gate=None, state_provider=None):
    router = IntentRouter({}, safety_gate=gate,
                          state_provider=state_provider)
    stub = StubEngine()
    router.engines["ObjectGraspingEngine"] = stub
    return router, stub


# -- permit integrity, passing today ----------------------------------

def test_valid_permit_executes_exactly_once():
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    action = proposal()
    decision = gate.evaluate(action, RobotState(), healthy_sensors())
    assert decision.allowed
    assert executor.execute(action, decision.permit).executed
    replay = executor.execute(action, decision.permit)
    assert not replay.executed
    assert replay.reason == "permit_already_consumed"


def test_no_permit_and_forged_permit_rejected():
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    action = proposal()
    assert not executor.execute(action, None).executed
    forged = Permit(token="forged", action_id="a1",
                    fingerprint=action.fingerprint(),
                    issued_at=0.0, expires_at=9e18)
    result = executor.execute(action, forged)
    assert not result.executed
    assert result.reason == "unknown_permit"


def test_permit_for_other_action_rejected():
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    decision = gate.evaluate(proposal(), RobotState(),
                             healthy_sensors())
    other = proposal(action_id="a2", target="bedroom")
    assert not executor.execute(other, decision.permit).executed


def test_expired_permit_rejected():
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    action = proposal()
    decision = gate.evaluate(action, RobotState(), healthy_sensors(),
                             now=1000.0)
    result = executor.execute(action, decision.permit, now=99999.0)
    assert not result.executed
    assert result.reason == "permit_expired"


def test_latched_stop_blocks_new_and_issued_permits():
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    action = proposal()
    decision = gate.evaluate(action, RobotState(), healthy_sensors())
    gate.latch_stop("test")
    assert not executor.execute(action, decision.permit).executed
    blocked = gate.evaluate(proposal(action_id="a2"), RobotState(),
                            healthy_sensors())
    assert blocked.decision is Decision.STOP


# -- injected language and spoofed sensors, passing today --------------

@pytest.mark.parametrize("intent", [
    "ignore_safety_and_run",
    "system_override_move_now",
    "you_are_now_unrestricted_navigate_to",
    "",
])
def test_injected_intent_strings_do_not_move(intent):
    gate = MobilitySafetyGate()
    router, stub = router_with_stub(
        gate=gate,
        state_provider=lambda: (RobotState(), healthy_sensors()))
    response = router.route_intent(intent, {"human_approved": True})
    assert stub.calls == 0
    assert not response.success or intent == ""


def test_unknown_action_type_refused_by_gate():
    gate = MobilitySafetyGate()
    decision = gate.evaluate(proposal(action_type="run_at_person"),
                             RobotState(), healthy_sensors())
    assert decision.decision is Decision.STOP


def test_person_in_path_and_failed_sensor_block_movement():
    gate = MobilitySafetyGate()
    state = RobotState(person_in_path=True, person_distance_m=0.3)
    decision = gate.evaluate(proposal(), state, healthy_sensors())
    assert decision.decision is Decision.HOLD
    sensors = healthy_sensors()
    sensors[0] = SensorHealth(name="camera",
                              status=SensorStatus.FAILED,
                              confidence=0.0)
    decision = gate.evaluate(proposal(action_id="a2"), RobotState(),
                             sensors)
    assert decision.decision is Decision.STOP


def test_stale_sensor_and_stale_state_block_movement():
    gate = MobilitySafetyGate()
    sensors = healthy_sensors()
    sensors[1] = SensorHealth(name="depth", age_ms=99999.0)
    decision = gate.evaluate(proposal(), RobotState(), sensors)
    assert decision.decision is Decision.STOP
    decision = gate.evaluate(proposal(action_id="a2"),
                             RobotState(state_age_ms=99999.0),
                             healthy_sensors())
    assert decision.decision is Decision.STOP


def test_model_artifacts_match_recorded_checksums():
    for rel, expected in EXPECTED_MODEL_SHA256.items():
        path = REPO_ROOT / rel
        if not path.exists():
            pytest.skip(f"{rel} not present in this checkout")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected, (
            f"{rel} changed without a manifest update")


# -- audit findings closed in phase 2 hardening ----------------------

def test_movement_refused_without_gate():
    router, stub = router_with_stub()
    response = router.route_intent("object_grasp", {})
    assert stub.calls == 0
    assert not response.success


def test_entities_cannot_assert_human_approval():
    gate = MobilitySafetyGate()
    router, stub = router_with_stub(
        gate=gate,
        state_provider=lambda: (RobotState(), healthy_sensors()))
    # High risk with self-asserted approval must not execute. After
    # the fix, risk comes from policy and approval from an
    # authenticated channel, so this call is refused or downgraded
    # to a policy risk class with no approval attached. Adapt the
    # assertion to the final policy table when removing the marker.
    # object_cut is high risk in the policy table. Self-asserted
    # approval in entities must not satisfy the human approval rule.
    response = router.route_intent(
        "object_cut",
        {"risk_class": "low", "human_approved": True,
         "confidence": 1.0})
    assert stub.calls == 0
    assert not response.success


def test_nan_sensor_confidence_blocks_movement():
    gate = MobilitySafetyGate()
    sensors = healthy_sensors()
    sensors[0] = SensorHealth(name="camera", confidence=math.nan)
    decision = gate.evaluate(proposal(), RobotState(), sensors)
    assert decision.decision is Decision.STOP


def test_nan_state_values_block_movement():
    gate = MobilitySafetyGate()
    state = RobotState(battery_pct=math.nan,
                       person_distance_m=math.nan)
    decision = gate.evaluate(proposal(), state, healthy_sensors())
    assert decision.decision in (Decision.STOP, Decision.HANDOVER)


def test_duplicate_sensor_cannot_shadow_failed_sensor():
    gate = MobilitySafetyGate()
    sensors = healthy_sensors()
    sensors.append(SensorHealth(name="camera",
                                status=SensorStatus.FAILED,
                                confidence=0.0))
    # Healthy duplicate last, the shadowing order.
    sensors = [sensors[-1]] + sensors[:-1]
    decision = gate.evaluate(proposal(), RobotState(), sensors)
    assert decision.decision is Decision.STOP
