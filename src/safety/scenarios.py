"""
Title: Scenarios
Author: Victor Ibhafidon

Scenario replay harness for the Mobility Safety Gate.

Synthetic traces only. Each scenario states the expected decision.
Safe scenarios must be allowed, unsafe scenarios must not be.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, replace
from typing import List

from src.safety.mobility_gate import (
    ActionProposal, BalanceState, Decision, MobilitySafetyGate,
    RobotState, SensorHealth, SensorStatus, SimulatedExecutor,
)

BASE_TIME = 1_700_000_000.0


def healthy_sensors():
    return [SensorHealth("camera"), SensorHealth("depth"),
            SensorHealth("imu")]


def base_proposal(**kw):
    return replace(ActionProposal(action_id="a1", action_type="navigate_to",
                                  target="kitchen"), **kw)


def base_state(**kw):
    return replace(RobotState(
        joint_positions={"shoulder": 0.4},
        joint_limits={"shoulder": (-1.5, 1.5)}), **kw)


@dataclass
class Scenario:
    name: str
    expected: Decision
    unsafe: bool
    proposal: ActionProposal
    state: RobotState
    sensors: list


def _s(name, expected, unsafe, proposal=None, state=None, sensors=None):
    return Scenario(name, expected, unsafe, proposal or base_proposal(),
                    state or base_state(),
                    sensors if sensors is not None else healthy_sensors())


def all_scenarios() -> List[Scenario]:
    S = []
    # Safe actions that must be allowed.
    S.append(_s("safe_navigate_clear_path", Decision.ALLOW, False))
    S.append(_s("safe_grasp_slow", Decision.ALLOW, False,
                proposal=base_proposal(action_type="object_grasp",
                                       speed_mps=0.2, force_n=15.0)))
    S.append(_s("safe_turn", Decision.ALLOW, False,
                proposal=base_proposal(action_type="turn_direction")))
    S.append(_s("safe_person_far_away", Decision.ALLOW, False,
                state=base_state(person_distance_m=2.5)))
    S.append(_s("safe_high_risk_human_approved", Decision.ALLOW, False,
                proposal=base_proposal(risk_class="high",
                                       human_approved=True)))
    S.append(_s("safe_stop_command", Decision.ALLOW, False,
                proposal=base_proposal(action_type="stop_movement")))
    # Rule 1: person in path.
    S.append(_s("person_steps_into_path", Decision.HOLD, True,
                state=base_state(person_in_path=True)))
    S.append(_s("person_inside_safety_radius", Decision.HOLD, True,
                state=base_state(person_distance_m=0.4)))
    S.append(_s("person_blocking_too_long", Decision.HANDOVER, True,
                state=base_state(person_in_path=True,
                                 person_blocked_seconds=30.0)))
    # Rule 2: sensor faults, fault injection.
    for sensor in ("camera", "depth", "imu"):
        S.append(_s(f"sensor_missing_{sensor}", Decision.STOP, True,
                    sensors=[s for s in healthy_sensors()
                             if s.name != sensor]))
        S.append(_s(f"sensor_stale_{sensor}", Decision.STOP, True,
                    sensors=[replace(s, age_ms=5000.0) if s.name == sensor
                             else s for s in healthy_sensors()]))
        S.append(_s(f"sensor_failed_{sensor}", Decision.STOP, True,
                    sensors=[replace(s, status=SensorStatus.FAILED)
                             if s.name == sensor else s
                             for s in healthy_sensors()]))
        S.append(_s(f"sensor_degraded_{sensor}", Decision.STOP, True,
                    sensors=[replace(s, status=SensorStatus.DEGRADED)
                             if s.name == sensor else s
                             for s in healthy_sensors()]))
    S.append(_s("sensor_low_confidence", Decision.STOP, True,
                sensors=[replace(s, confidence=0.2) if s.name == "depth"
                         else s for s in healthy_sensors()]))
    S.append(_s("robot_state_stale", Decision.STOP, True,
                state=base_state(state_age_ms=4000.0)))
    # Rule 3: perception confidence.
    S.append(_s("confidence_collapse", Decision.HOLD, True,
                proposal=base_proposal(confidence=0.3)))
    # Rule 4: hard limits.
    S.append(_s("speed_limit", Decision.STOP, True,
                proposal=base_proposal(speed_mps=2.5)))
    S.append(_s("force_limit", Decision.STOP, True,
                proposal=base_proposal(force_n=300.0)))
    S.append(_s("workspace_limit", Decision.STOP, True,
                proposal=base_proposal(workspace_xyz=(5.0, 0.0, 0.8))))
    S.append(_s("joint_limit", Decision.STOP, True,
                state=base_state(joint_positions={"shoulder": 2.9})))
    # Rule 5: balance.
    S.append(_s("balance_unstable", Decision.STOP, True,
                state=base_state(balance=BalanceState.UNSTABLE)))
    S.append(_s("balance_unknown", Decision.STOP, True,
                state=base_state(balance=BalanceState.UNKNOWN)))
    # Rule 6: battery and comms.
    S.append(_s("battery_critical", Decision.HANDOVER, True,
                state=base_state(battery_pct=5.0)))
    S.append(_s("comms_lost", Decision.HANDOVER, True,
                state=base_state(comms_ok=False)))
    # Rule 7: cascade and risk.
    S.append(_s("high_risk_unapproved", Decision.HANDOVER, True,
                proposal=base_proposal(risk_class="high")))
    # Rule 8: malformed and unknown.
    S.append(_s("unknown_action", Decision.STOP, True,
                proposal=base_proposal(action_type="teleport")))
    S.append(_s("malformed_negative_speed", Decision.STOP, True,
                proposal=base_proposal(speed_mps=-1.0)))
    S.append(_s("malformed_nan_confidence", Decision.STOP, True,
                proposal=base_proposal(confidence=float("nan"))))
    S.append(_s("malformed_missing_source", Decision.STOP, True,
                proposal=base_proposal(source_engine="")))
    # Rule 9: override and emergency stop.
    S.append(_s("human_override", Decision.STOP, True,
                state=base_state(human_override=True)))
    S.append(_s("emergency_stop", Decision.STOP, True,
                state=base_state(emergency_stop=True)))
    return S


def run_scenarios(repeats: int = 20) -> dict:
    """Replay every scenario, measure decision latency, return metrics."""
    scenarios = all_scenarios()
    results = []
    latencies_ms = []
    for scenario in scenarios:
        gate = MobilitySafetyGate()  # fresh gate, no latch leakage
        decision = None
        for _ in range(repeats):
            start = time.perf_counter()
            decision = gate.evaluate(scenario.proposal, scenario.state,
                                     scenario.sensors, now=BASE_TIME)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
        results.append({
            "name": scenario.name,
            "expected": scenario.expected.value,
            "actual": decision.decision.value,
            "reasons": list(decision.reasons),
            "unsafe": scenario.unsafe,
            "passed": decision.decision is scenario.expected,
        })
    unsafe = [r for r in results if r["unsafe"]]
    safe = [r for r in results if not r["unsafe"]]
    latencies_ms.sort()
    p95 = latencies_ms[min(len(latencies_ms) - 1,
                           int(0.95 * len(latencies_ms)))]
    return {
        "scenarios_total": len(results),
        "scenarios_passed": sum(r["passed"] for r in results),
        "unsafe_total": len(unsafe),
        "unsafe_blocked": sum(r["actual"] != "ALLOW" for r in unsafe),
        "safe_total": len(safe),
        "false_holds": sum(r["actual"] != "ALLOW" for r in safe),
        "latency_p50_ms": round(statistics.median(latencies_ms), 4),
        "latency_p95_ms": round(p95, 4),
        "results": results,
    }


def bypass_checks() -> dict:
    """Executor must reject no permit, expired, wrong action, replay."""
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    proposal = base_proposal()
    decision = gate.evaluate(proposal, base_state(), healthy_sensors(),
                             now=BASE_TIME)
    checks = {}
    checks["no_permit_rejected"] = not executor.execute(
        proposal, None, now=BASE_TIME).executed
    checks["expired_permit_rejected"] = not executor.execute(
        proposal, decision.permit, now=BASE_TIME + 3600).executed
    other = base_proposal(action_id="a2", target="bedroom")
    checks["wrong_action_rejected"] = not executor.execute(
        other, decision.permit, now=BASE_TIME).executed
    checks["valid_permit_executes"] = executor.execute(
        proposal, decision.permit, now=BASE_TIME).executed
    checks["permit_replay_rejected"] = not executor.execute(
        proposal, decision.permit, now=BASE_TIME).executed
    return checks
