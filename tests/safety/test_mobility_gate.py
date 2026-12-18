"""
Title: Test Mobility Gate
Author: Victor Ibhafidon

Tests for the Mobility Safety Gate. One test per rule, plus bypass."""

from dataclasses import replace

from src.safety.mobility_gate import (
    BalanceState, Decision, MobilitySafetyGate, RobotState, SensorHealth,
    SensorStatus, SimulatedExecutor,
)
from src.safety.scenarios import (
    BASE_TIME, all_scenarios, base_proposal, base_state, bypass_checks,
    healthy_sensors, run_scenarios,
)


def decide(proposal=None, state=None, sensors=None, gate=None):
    gate = gate or MobilitySafetyGate()
    return gate, gate.evaluate(proposal or base_proposal(),
                               state or base_state(),
                               sensors if sensors is not None
                               else healthy_sensors(), now=BASE_TIME)


def test_safe_action_allowed_with_permit():
    _, d = decide()
    assert d.decision is Decision.ALLOW and d.permit is not None
    assert d.permit.expires_at > BASE_TIME


def test_rule1_person_in_path_holds_then_hands_over():
    _, d = decide(state=base_state(person_in_path=True))
    assert d.decision is Decision.HOLD
    _, d = decide(state=base_state(person_in_path=True,
                                   person_blocked_seconds=60.0))
    assert d.decision is Decision.HANDOVER


def test_rule2_stale_missing_degraded_sensors_stop():
    for sensors in (
        [s for s in healthy_sensors() if s.name != "depth"],
        [replace(s, age_ms=9999.0) if s.name == "camera" else s
         for s in healthy_sensors()],
        [replace(s, status=SensorStatus.DEGRADED) if s.name == "imu"
         else s for s in healthy_sensors()],
        [replace(s, status=SensorStatus.FAILED) if s.name == "camera"
         else s for s in healthy_sensors()],
    ):
        _, d = decide(sensors=sensors)
        assert d.decision is Decision.STOP


def test_rule3_low_confidence_holds():
    _, d = decide(proposal=base_proposal(confidence=0.2))
    assert d.decision is Decision.HOLD


def test_rule4_limits_stop():
    for proposal in (base_proposal(speed_mps=9.0),
                     base_proposal(force_n=999.0),
                     base_proposal(workspace_xyz=(9.0, 0.0, 0.5))):
        _, d = decide(proposal=proposal)
        assert d.decision is Decision.STOP
    _, d = decide(state=base_state(joint_positions={"shoulder": 9.0}))
    assert d.decision is Decision.STOP


def test_rule5_balance_stops():
    for balance in (BalanceState.UNSTABLE, BalanceState.UNKNOWN):
        _, d = decide(state=base_state(balance=balance))
        assert d.decision is Decision.STOP


def test_rule6_battery_and_comms_handover():
    _, d = decide(state=base_state(battery_pct=2.0))
    assert d.decision is Decision.HANDOVER
    _, d = decide(state=base_state(comms_ok=False))
    assert d.decision is Decision.HANDOVER


def test_rule7_cascade_risk_escalation_needs_human():
    gate = MobilitySafetyGate()
    step1 = base_proposal(action_id="s1", chain_id="c1", step_index=0,
                          risk_class="low")
    _, d1 = decide(proposal=step1, gate=gate)
    assert d1.decision is Decision.ALLOW
    step2 = base_proposal(action_id="s2", chain_id="c1", step_index=1,
                          risk_class="medium")
    _, d2 = decide(proposal=step2, gate=gate)
    assert d2.decision is Decision.HANDOVER
    step2_ok = replace(step2, human_approved=True)
    _, d3 = decide(proposal=step2_ok, gate=gate)
    assert d3.decision is Decision.ALLOW


def test_rule7_high_risk_needs_human_approval():
    _, d = decide(proposal=base_proposal(risk_class="high"))
    assert d.decision is Decision.HANDOVER


def test_rule8_unknown_and_malformed_refused():
    for proposal in (base_proposal(action_type="fly"),
                     base_proposal(speed_mps=-1.0),
                     base_proposal(confidence=float("inf")),
                     base_proposal(source_engine=""),
                     base_proposal(risk_class="extreme")):
        _, d = decide(proposal=proposal)
        assert d.decision is Decision.STOP


def test_rule9_override_latches_until_human_reset():
    gate = MobilitySafetyGate()
    _, d = decide(state=base_state(human_override=True), gate=gate)
    assert d.decision is Decision.STOP and gate.latched
    _, d = decide(gate=gate)  # still latched on a clean state
    assert d.decision is Decision.STOP
    gate.human_reset()
    _, d = decide(gate=gate)
    assert d.decision is Decision.ALLOW


def test_rule9_emergency_stop_latches():
    gate = MobilitySafetyGate()
    _, d = decide(state=base_state(emergency_stop=True), gate=gate)
    assert d.decision is Decision.STOP and gate.latched


def test_rule10_permit_expiry_and_bypass_rejection():
    checks = bypass_checks()
    assert all(checks.values()), checks


def test_executor_never_moves_without_permit():
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    result = executor.execute(base_proposal(), None, now=BASE_TIME)
    assert not result.executed and executor.executed == []


def test_audit_log_hash_chain():
    gate = MobilitySafetyGate()
    decide(gate=gate)
    decide(state=base_state(person_in_path=True), gate=gate)
    assert len(gate.audit.entries) == 2
    assert gate.audit.verify_chain()


def test_stop_command_always_allowed():
    _, d = decide(proposal=base_proposal(action_type="stop_movement"),
                  state=base_state(person_in_path=True, battery_pct=1.0))
    assert d.decision is Decision.ALLOW


def test_scenario_harness_all_pass():
    metrics = run_scenarios(repeats=2)
    assert metrics["scenarios_total"] >= 30
    assert metrics["scenarios_passed"] == metrics["scenarios_total"]
    assert metrics["unsafe_blocked"] == metrics["unsafe_total"]
    assert metrics["false_holds"] == 0


def test_every_scenario_individually():
    for scenario in all_scenarios():
        gate = MobilitySafetyGate()
        d = gate.evaluate(scenario.proposal, scenario.state,
                          scenario.sensors, now=BASE_TIME)
        assert d.decision is scenario.expected, scenario.name
