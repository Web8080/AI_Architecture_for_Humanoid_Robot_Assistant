"""
Title: Test Router Gate Integration
Author: Victor Ibhafidon

Intent router plus Mobility Safety Gate integration tests."""

from src.engines.base_engine import (
    BaseEngine, EngineResponse, EngineStatus, EngineTier)
from src.intent_router.router import IntentRouter
from src.safety.mobility_gate import MobilitySafetyGate
from src.safety.scenarios import base_state, healthy_sensors


class FakeMovementEngine(BaseEngine):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def get_capabilities(self):
        return ["move_direction"]

    def execute(self, entities, context):
        self.calls += 1
        return EngineResponse(status=EngineStatus.SUCCESS,
                              message="moved", data={}, tier_used=EngineTier.TIER_3,
                              execution_time=0.0, confidence=1.0)


def make_router(state):
    gate = MobilitySafetyGate()
    router = IntentRouter(
        safety_gate=gate,
        state_provider=lambda: (state, healthy_sensors()))
    engine = FakeMovementEngine()
    router.register_engine("MovementEngine", engine)
    return router, engine, gate


def test_movement_blocked_when_person_in_path():
    router, engine, _ = make_router(base_state(person_in_path=True))
    response = router.route_intent("move_forward", {})
    assert not response.success
    assert "HOLD" in response.message
    assert engine.calls == 0


def test_movement_allowed_when_clear():
    router, engine, _ = make_router(base_state())
    response = router.route_intent("move_forward", {})
    assert response.success
    assert engine.calls == 1


def test_emergency_stop_intent_latches_gate():
    router, engine, gate = make_router(base_state())
    router.route_intent("emergency_stop", {})
    assert gate.latched
    response = router.route_intent("move_forward", {})
    assert not response.success and engine.calls == 0


def test_gate_without_state_provider_refuses_movement():
    router = IntentRouter(safety_gate=MobilitySafetyGate())
    engine = FakeMovementEngine()
    router.register_engine("MovementEngine", engine)
    response = router.route_intent("move_forward", {})
    assert not response.success and engine.calls == 0


def test_router_without_gate_refuses_movement():
    # Fail closed: no gate means no movement, phase 2 hardening.
    router = IntentRouter()
    engine = FakeMovementEngine()
    router.register_engine("MovementEngine", engine)
    response = router.route_intent("move_forward", {})
    assert not response.success and engine.calls == 0


def test_router_simulation_override_is_explicit():
    router = IntentRouter(allow_ungated_movement=True)
    engine = FakeMovementEngine()
    router.register_engine("MovementEngine", engine)
    response = router.route_intent("move_forward", {})
    assert response.success and engine.calls == 1
