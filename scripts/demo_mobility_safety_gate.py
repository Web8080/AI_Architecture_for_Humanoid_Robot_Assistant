"""
Title: Demo Mobility Safety Gate
Author: Victor Ibhafidon

Demo: Mobility Safety Gate allow, hold, stop, handover, sensor failure.

Run from the repository root:
    python scripts/demo_mobility_safety_gate.py
Standard library only. Simulation only, no hardware is driven.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.safety.mobility_gate import MobilitySafetyGate, SimulatedExecutor
from src.safety.scenarios import (
    base_proposal, base_state, bypass_checks, healthy_sensors,
    run_scenarios,
)


def show(label, gate, executor, proposal, state, sensors):
    decision = gate.evaluate(proposal, state, sensors)
    result = executor.execute(proposal, decision.permit)
    print(f"{label:28s} gate={decision.decision.value:8s} "
          f"reasons={','.join(decision.reasons):45s} "
          f"executed={result.executed}")
    return decision


def main():
    gate = MobilitySafetyGate()
    executor = SimulatedExecutor(gate)
    proposal = base_proposal()
    show("1 clear path", gate, executor, proposal, base_state(),
         healthy_sensors())
    show("2 person in path", gate, executor,
         replace(proposal, action_id="a2"),
         base_state(person_in_path=True), healthy_sensors())
    show("3 depth camera frozen", gate, executor,
         replace(proposal, action_id="a3"), base_state(),
         [replace(s, age_ms=8000.0) if s.name == "depth" else s
          for s in healthy_sensors()])
    show("4 person blocking, handover", gate, executor,
         replace(proposal, action_id="a4"),
         base_state(person_in_path=True, person_blocked_seconds=45.0),
         healthy_sensors())
    show("5 human override", gate, executor,
         replace(proposal, action_id="a5"),
         base_state(human_override=True), healthy_sensors())
    show("6 still latched", gate, executor,
         replace(proposal, action_id="a6"), base_state(),
         healthy_sensors())
    gate.human_reset()
    show("7 after human reset", gate, executor,
         replace(proposal, action_id="a7"), base_state(),
         healthy_sensors())

    print("\nBypass checks:", bypass_checks())
    metrics = run_scenarios()
    print(f"\nScenarios: {metrics['scenarios_passed']}/"
          f"{metrics['scenarios_total']} passed, "
          f"unsafe blocked {metrics['unsafe_blocked']}/"
          f"{metrics['unsafe_total']}, "
          f"false holds {metrics['false_holds']}/"
          f"{metrics['safe_total']}, "
          f"latency p50 {metrics['latency_p50_ms']} ms, "
          f"p95 {metrics['latency_p95_ms']} ms")
    print(f"Audit entries: {len(gate.audit.entries)}, "
          f"hash chain valid: {gate.audit.verify_chain()}")


if __name__ == "__main__":
    main()
