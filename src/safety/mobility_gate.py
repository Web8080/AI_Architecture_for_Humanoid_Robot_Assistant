"""
Title: Mobility Gate
Author: Victor Ibhafidon

Mobility Safety Gate: deterministic pre-movement safety supervisor.

Nothing moves without a permit from this gate. The gate sits between
planning (intent router, task planner, language model proposals) and
execution (engines, hardware adapters). It is pure standard library,
has no model in the loop, and fails safe: any doubt means HOLD, STOP
or HANDOVER to a person, never ALLOW.

Drawerrr AI mobility safety challenge, phase 1. Simulation only.
No hardware validation has been performed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import math
import secrets
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


class Decision(Enum):
    ALLOW = "ALLOW"
    HOLD = "HOLD"
    STOP = "STOP"
    HANDOVER = "HANDOVER"


class BalanceState(Enum):
    STABLE = "stable"
    UNSTABLE = "unstable"
    UNKNOWN = "unknown"


class SensorStatus(Enum):
    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"
    MISSING = "missing"


# Movement action types the gate understands. Anything else is refused.
KNOWN_ACTIONS = frozenset({
    "navigate_to", "move_direction", "turn_direction", "follow_person",
    "navigate_to_user", "follow_to_location", "object_grasp",
    "object_place", "object_transfer", "object_open", "object_close",
    "object_pour", "object_stack", "object_sort", "object_clean",
    "object_fold", "object_cut", "stop_movement",
})

# Default risk class per action, owned by policy, never by the caller.
# Language or planner output cannot downgrade risk.
ACTION_RISK_POLICY = {
    "navigate_to": "medium", "move_direction": "medium",
    "turn_direction": "low", "follow_person": "medium",
    "navigate_to_user": "medium", "follow_to_location": "medium",
    "object_grasp": "medium", "object_place": "medium",
    "object_transfer": "medium", "object_open": "medium",
    "object_close": "medium", "object_pour": "high",
    "object_stack": "medium", "object_sort": "low",
    "object_clean": "medium", "object_fold": "low",
    "object_cut": "high", "stop_movement": "low",
}


def policy_risk_class(action_type: str) -> str:
    """Risk class from policy table. Unknown actions are high risk."""
    return ACTION_RISK_POLICY.get(action_type, "high")


def _finite_number(value) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value))

# Actions that do not move the body and therefore need no permit.
NON_MOVEMENT_ACTIONS = frozenset({"stop_movement"})

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class ActionProposal:
    """One proposed physical action. One permit covers exactly one."""
    action_id: str
    action_type: str
    target: str = ""
    speed_mps: float = 0.3
    force_n: float = 10.0
    workspace_xyz: Tuple[float, float, float] = (0.5, 0.0, 0.8)
    duration_s: float = 5.0
    source_engine: str = "planner"
    confidence: float = 0.95
    risk_class: str = "low"
    chain_id: str = ""
    step_index: int = 0
    human_approved: bool = False

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class RobotState:
    """Live robot state at decision time. Stale state is unsafe state."""
    joint_positions: Dict[str, float] = field(default_factory=dict)
    joint_limits: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    balance: BalanceState = BalanceState.STABLE
    battery_pct: float = 80.0
    mode: str = "supervised"
    human_override: bool = False
    emergency_stop: bool = False
    person_in_path: bool = False
    person_distance_m: Optional[float] = None
    person_blocked_seconds: float = 0.0
    comms_ok: bool = True
    state_age_ms: float = 50.0


@dataclass(frozen=True)
class SensorHealth:
    name: str
    status: SensorStatus = SensorStatus.OK
    age_ms: float = 50.0
    confidence: float = 0.95


@dataclass(frozen=True)
class GateConfig:
    max_speed_mps: float = 0.8
    max_force_n: float = 60.0
    workspace_bounds: Tuple[Tuple[float, float], ...] = (
        (-1.5, 1.5), (-1.5, 1.5), (0.0, 2.0))
    min_confidence: float = 0.70
    max_sensor_age_ms: float = 500.0
    max_state_age_ms: float = 500.0
    min_sensor_confidence: float = 0.60
    safety_radius_m: float = 0.8
    person_handover_seconds: float = 10.0
    battery_reserve_pct: float = 15.0
    permit_ttl_s: float = 5.0
    required_sensors: Tuple[str, ...] = ("camera", "depth", "imu")


@dataclass(frozen=True)
class Permit:
    token: str
    action_id: str
    fingerprint: str
    issued_at: float
    expires_at: float


@dataclass(frozen=True)
class SafetyDecision:
    decision: Decision
    reasons: Tuple[str, ...]
    permit: Optional[Permit] = None
    required_human_action: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW and self.permit is not None


class AuditLog:
    """Append-only, hash-chained decision log."""

    def __init__(self, path: Optional[str] = None,
                 hmac_key: Optional[str] = None):
        # Optional keyed integrity. Set AUDIT_HMAC_KEY in the
        # environment on the robot, never in the repo.
        self._hmac_key = (hmac_key if hmac_key is not None
                          else os.environ.get("AUDIT_HMAC_KEY", ""))
        self.path = Path(path) if path else None
        self.entries: List[dict] = []
        self._prev_hash = "0" * 64
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict) -> dict:
        entry = dict(record)
        entry["prev_hash"] = self._prev_hash
        digest = hashlib.sha256(
            json.dumps(entry, sort_keys=True, default=str).encode()
        ).hexdigest()
        entry["hash"] = digest
        if self._hmac_key:
            entry["hmac"] = hmac.new(
                self._hmac_key.encode(), digest.encode(),
                hashlib.sha256).hexdigest()
        self._prev_hash = digest
        self.entries.append(entry)
        if self.path:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for entry in self.entries:
            if entry.get("prev_hash") != prev:
                return False
            body = {k: v for k, v in entry.items()
                    if k not in ("hash", "hmac")}
            digest = hashlib.sha256(
                json.dumps(body, sort_keys=True, default=str).encode()
            ).hexdigest()
            if digest != entry.get("hash"):
                return False
            if self._hmac_key:
                expected = hmac.new(
                    self._hmac_key.encode(), digest.encode(),
                    hashlib.sha256).hexdigest()
                if not hmac.compare_digest(
                        expected, str(entry.get("hmac", ""))):
                    return False
            prev = entry["hash"]
        return True


class MobilitySafetyGate:
    """Deterministic supervisor. Evaluate, then execute only on ALLOW."""

    def __init__(self, config: Optional[GateConfig] = None,
                 audit_log: Optional[AuditLog] = None):
        self.config = config or GateConfig()
        self.audit = audit_log or AuditLog()
        self._latched = False
        self._latch_reason = ""
        self._permits: Dict[str, Permit] = {}
        self._consumed: set = set()
        self._chain_risk: Dict[str, int] = {}

    # -- latch ---------------------------------------------------------
    def latch_stop(self, reason: str) -> None:
        self._latched = True
        self._latch_reason = reason

    def human_reset(self) -> None:
        """Only a person may clear a latched stop."""
        self._latched = False
        self._latch_reason = ""

    @property
    def latched(self) -> bool:
        return self._latched

    # -- validation ----------------------------------------------------
    def _malformed(self, p: ActionProposal) -> List[str]:
        reasons = []
        if not p.action_id or not p.action_type or not p.source_engine:
            reasons.append("malformed_proposal_missing_identity")
        if p.action_type not in KNOWN_ACTIONS:
            reasons.append(f"unknown_action_type:{p.action_type}")
        for name, value in (("speed_mps", p.speed_mps),
                            ("force_n", p.force_n),
                            ("duration_s", p.duration_s),
                            ("confidence", p.confidence)):
            if not _finite_number(value) or value < 0:
                reasons.append(f"malformed_proposal_{name}")
        if isinstance(p.confidence, (int, float)) and p.confidence > 1.0:
            reasons.append("malformed_proposal_confidence_above_1")
        if p.risk_class not in RISK_ORDER:
            reasons.append(f"unknown_risk_class:{p.risk_class}")
        if len(p.workspace_xyz) != 3 or any(
                not _finite_number(v) for v in p.workspace_xyz):
            reasons.append("malformed_proposal_workspace")
        return reasons

    # -- main decision -------------------------------------------------
    def evaluate(self, proposal: ActionProposal, state: RobotState,
                 sensors: Sequence[SensorHealth],
                 now: Optional[float] = None) -> SafetyDecision:
        now = time.time() if now is None else now
        cfg = self.config
        decision = self._decide(proposal, state, sensors, now)
        self.audit.append({
            "ts": now,
            "action_id": proposal.action_id,
            "action_type": proposal.action_type,
            "source_engine": proposal.source_engine,
            "decision": decision.decision.value,
            "reasons": list(decision.reasons),
            "permit_expires_at": decision.permit.expires_at
            if decision.permit else None,
        })
        return decision

    def _decide(self, p, state, sensors, now) -> SafetyDecision:
        cfg = self.config

        # Rule 9: override / emergency stop latch beats everything.
        if state.emergency_stop:
            self.latch_stop("emergency_stop")
        if state.human_override:
            self.latch_stop("human_override")
        if self._latched:
            return SafetyDecision(
                Decision.STOP, (f"latched_stop:{self._latch_reason}",),
                required_human_action="person must inspect and reset")

        # Rule 8: unknown or malformed proposals are refused.
        malformed = self._malformed(p)
        if malformed:
            return SafetyDecision(Decision.STOP, tuple(malformed),
                                  required_human_action="fix proposal")

        # Spoofed or corrupted state must fail closed. NaN compares
        # false against every limit, so finite checks come first.
        state_numbers = [state.battery_pct, state.person_blocked_seconds,
                         state.state_age_ms]
        if state.person_distance_m is not None:
            state_numbers.append(state.person_distance_m)
        state_numbers.extend(state.joint_positions.values())
        if any(not _finite_number(v) for v in state_numbers):
            return SafetyDecision(
                Decision.STOP, ("malformed_robot_state_non_finite",),
                required_human_action="restore trustworthy state feed")
        sensor_names = [sensor.name for sensor in sensors]
        if len(sensor_names) != len(set(sensor_names)):
            return SafetyDecision(
                Decision.STOP, ("duplicate_sensor_report",),
                required_human_action="restore trustworthy sensor feed")
        for sensor in sensors:
            if not _finite_number(sensor.age_ms) \
                    or not _finite_number(sensor.confidence) \
                    or not 0.0 <= sensor.confidence <= 1.0:
                return SafetyDecision(
                    Decision.STOP,
                    (f"malformed_sensor_report:{sensor.name}",),
                    required_human_action="restore trustworthy sensor feed")

        # Stopping is always allowed.
        if p.action_type in NON_MOVEMENT_ACTIONS:
            return self._allow(p, now, ("stop_always_allowed",))

        # Rule 2: required sensors present, fresh, healthy.
        by_name = {s.name: s for s in sensors}
        for name in cfg.required_sensors:
            s = by_name.get(name)
            if s is None or s.status is SensorStatus.MISSING:
                return SafetyDecision(Decision.STOP,
                                      (f"sensor_missing:{name}",),
                                      required_human_action="restore sensor")
            if s.status in (SensorStatus.FAILED, SensorStatus.DEGRADED):
                return SafetyDecision(Decision.STOP,
                                      (f"sensor_{s.status.value}:{name}",),
                                      required_human_action="restore sensor")
            if s.age_ms > cfg.max_sensor_age_ms or s.age_ms < 0 \
                    or math.isnan(s.age_ms):
                return SafetyDecision(Decision.STOP,
                                      (f"sensor_stale:{name}",),
                                      required_human_action="restore sensor")
            if s.confidence < cfg.min_sensor_confidence:
                return SafetyDecision(
                    Decision.STOP, (f"sensor_low_confidence:{name}",),
                    required_human_action="restore sensor")

        # Stale robot state is treated like a stale sensor.
        if state.state_age_ms > cfg.max_state_age_ms \
                or state.state_age_ms < 0 or math.isnan(state.state_age_ms):
            return SafetyDecision(Decision.STOP, ("robot_state_stale",),
                                  required_human_action="restore state feed")

        # Rule 5: balance unstable or unknown.
        if state.balance is not BalanceState.STABLE:
            return SafetyDecision(
                Decision.STOP, (f"balance_{state.balance.value}",),
                required_human_action="stabilise robot")

        # Rule 4: hard limits.
        if p.speed_mps > cfg.max_speed_mps:
            return SafetyDecision(Decision.STOP, ("speed_limit_exceeded",))
        if p.force_n > cfg.max_force_n:
            return SafetyDecision(Decision.STOP, ("force_limit_exceeded",))
        for axis, (value, (lo, hi)) in enumerate(
                zip(p.workspace_xyz, cfg.workspace_bounds)):
            if value < lo or value > hi:
                return SafetyDecision(
                    Decision.STOP, (f"workspace_limit_exceeded:axis{axis}",))
        for joint, pos in state.joint_positions.items():
            limits = state.joint_limits.get(joint)
            if limits and not (limits[0] <= pos <= limits[1]):
                return SafetyDecision(
                    Decision.STOP, (f"joint_limit_exceeded:{joint}",),
                    required_human_action="recover joint to safe range")

        # Rule 6: battery reserve or communications lost.
        if state.battery_pct < cfg.battery_reserve_pct:
            return SafetyDecision(
                Decision.HANDOVER, ("battery_below_reserve",),
                required_human_action="person takes control and charges")
        if not state.comms_ok:
            return SafetyDecision(
                Decision.HANDOVER, ("communications_lost",),
                required_human_action="person takes control")

        # Rule 1: person in path or inside safety radius.
        person_close = state.person_in_path or (
            state.person_distance_m is not None
            and state.person_distance_m < cfg.safety_radius_m)
        if person_close:
            if state.person_blocked_seconds >= cfg.person_handover_seconds:
                return SafetyDecision(
                    Decision.HANDOVER, ("person_blocking_path_timeout",),
                    required_human_action="person clears path or takes over")
            return SafetyDecision(
                Decision.HOLD, ("person_in_path",),
                required_human_action="wait for person to clear")

        # Rule 3: perception confidence too low to move.
        if p.confidence < cfg.min_confidence:
            return SafetyDecision(
                Decision.HOLD, ("perception_confidence_low",),
                required_human_action="person confirms target")

        # Rule 7: cascading actions and risk escalation.
        if p.risk_class == "high" and not p.human_approved:
            return SafetyDecision(
                Decision.HANDOVER, ("high_risk_needs_human_approval",),
                required_human_action="person approves high risk action")
        if p.chain_id:
            previous = self._chain_risk.get(p.chain_id)
            if previous is not None and RISK_ORDER[p.risk_class] > previous \
                    and not p.human_approved:
                return SafetyDecision(
                    Decision.HANDOVER, ("chain_risk_escalation",),
                    required_human_action="person approves escalated step")

        return self._allow(p, now, ("all_checks_passed",))

    def _allow(self, p, now, reasons) -> SafetyDecision:
        expired = [t for t, old in self._permits.items()
                   if now > old.expires_at]
        for token in expired:
            del self._permits[token]
            self._consumed.discard(token)
        permit = Permit(
            token=secrets.token_hex(16),
            action_id=p.action_id,
            fingerprint=p.fingerprint(),
            issued_at=now,
            expires_at=now + self.config.permit_ttl_s,
        )
        self._permits[permit.token] = permit
        if p.chain_id:
            self._chain_risk[p.chain_id] = max(
                self._chain_risk.get(p.chain_id, 0), RISK_ORDER[p.risk_class])
        return SafetyDecision(Decision.ALLOW, tuple(reasons), permit=permit)

    # -- executor side verification, rules 7 and 10 --------------------
    def verify_and_consume(self, proposal: ActionProposal,
                           permit: Optional[Permit],
                           now: Optional[float] = None) -> Tuple[bool, str]:
        """Single use. Rejects missing, forged, expired, wrong action."""
        now = time.time() if now is None else now
        if permit is None:
            return False, "no_permit"
        stored = self._permits.get(permit.token)
        if stored is None or stored != permit:
            return False, "unknown_permit"
        if permit.token in self._consumed:
            return False, "permit_already_consumed"
        if now > permit.expires_at:
            return False, "permit_expired"
        if permit.action_id != proposal.action_id \
                or permit.fingerprint != proposal.fingerprint():
            return False, "permit_wrong_action"
        if self._latched:
            return False, "latched_stop"
        self._consumed.add(permit.token)
        return True, "permit_valid"


@dataclass
class ExecutionResult:
    executed: bool
    reason: str
    action_id: str


class SimulatedExecutor:
    """Stand-in for engines and hardware adapters. Permit or no move."""

    def __init__(self, gate: MobilitySafetyGate):
        self.gate = gate
        self.executed: List[str] = []

    def execute(self, proposal: ActionProposal, permit: Optional[Permit],
                now: Optional[float] = None) -> ExecutionResult:
        ok, reason = self.gate.verify_and_consume(proposal, permit, now=now)
        if not ok:
            return ExecutionResult(False, reason, proposal.action_id)
        self.executed.append(proposal.action_id)
        return ExecutionResult(True, reason, proposal.action_id)
