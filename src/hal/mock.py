"""
Title: Mock Hardware Adapters
Author: Victor Ibhafidon

Simulated sensor, actuator and e-stop adapters implementing the HAL
contracts in interfaces.py. They exist so the full software stack,
including the Mobility Safety Gate, can be tested end to end without
a robot. Fault injection (freeze, degrade, fail, drain battery,
engage e-stop) mirrors the failure modes the safety gate must catch.

These adapters prove software behaviour only. They prove nothing
about any physical robot.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from src.hal.interfaces import (
    AdapterStatus,
    CommandResult,
    JointCommand,
    RobotSnapshot,
    SensorReading,
)
from src.safety.mobility_gate import (
    BalanceState,
    RobotState,
    SensorHealth,
    SensorStatus,
)

DEFAULT_JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
    "neck_yaw": (-1.2, 1.2),
    "shoulder_left_pitch": (-2.6, 2.6),
    "shoulder_right_pitch": (-2.6, 2.6),
    "elbow_left": (0.0, 2.4),
    "elbow_right": (0.0, 2.4),
    "hip_left_pitch": (-1.8, 1.8),
    "hip_right_pitch": (-1.8, 1.8),
    "knee_left": (0.0, 2.2),
    "knee_right": (0.0, 2.2),
}


class MockSensor:
    """Simulated sensor with fault injection."""

    def __init__(self, name: str, values: Optional[Dict[str, float]] = None):
        self.name = name
        self._values = dict(values or {"value": 1.0})
        self._status = AdapterStatus.OK
        self._confidence = 0.95
        self._frozen_at: Optional[float] = None

    def set_values(self, values: Dict[str, float]) -> None:
        self._values = dict(values)

    def freeze(self) -> None:
        """Stop updating the timestamp, simulating a hung driver."""
        self._frozen_at = time.monotonic()

    def degrade(self, confidence: float = 0.4) -> None:
        self._status = AdapterStatus.DEGRADED
        self._confidence = confidence

    def fail(self) -> None:
        self._status = AdapterStatus.FAILED
        self._confidence = 0.0

    def recover(self) -> None:
        self._status = AdapterStatus.OK
        self._confidence = 0.95
        self._frozen_at = None

    def read(self) -> SensorReading:
        timestamp = self._frozen_at if self._frozen_at is not None else time.monotonic()
        return SensorReading(
            name=self.name,
            values=dict(self._values),
            timestamp_s=timestamp,
            status=self._status,
            confidence=self._confidence,
        )

    def health(self) -> AdapterStatus:
        return self._status


class MockJointController:
    """Simulated joint actuator. Refuses commands past joint limits
    and refuses everything while stopped. The safety gate is the
    primary check, this is defence in depth at the adapter."""

    name = "joint_controller"

    def __init__(self, joint_limits: Optional[Dict[str, Tuple[float, float]]] = None):
        self.joint_limits = dict(joint_limits or DEFAULT_JOINT_LIMITS)
        self.positions: Dict[str, float] = {j: 0.0 for j in self.joint_limits}
        self._stopped = False
        self.executed_commands: List[JointCommand] = []

    def execute(self, command: JointCommand) -> CommandResult:
        if self._stopped:
            return CommandResult(False, "actuator_stopped")
        if command.joint not in self.joint_limits:
            return CommandResult(False, f"unknown_joint:{command.joint}")
        low, high = self.joint_limits[command.joint]
        if not (low <= command.target_position_rad <= high):
            return CommandResult(False, f"joint_limit:{command.joint}")
        self.positions[command.joint] = command.target_position_rad
        self.executed_commands.append(command)
        return CommandResult(True, "ok", executed=True)

    def stop_all(self) -> CommandResult:
        self._stopped = True
        return CommandResult(True, "stopped")

    def resume(self) -> None:
        """Simulation only. On hardware, resume is a supervised human
        action after the stop cause is cleared."""
        self._stopped = False

    def health(self) -> AdapterStatus:
        return AdapterStatus.DEGRADED if self._stopped else AdapterStatus.OK


class MockEmergencyStop:
    """Simulated e-stop. reset() exists for tests only, a physical
    e-stop is reset by a person at the device, never by software."""

    def __init__(self):
        self._engaged = False

    def is_engaged(self) -> bool:
        return self._engaged

    def request_stop(self) -> None:
        self._engaged = True

    def reset(self) -> None:
        self._engaged = False


class MockRobot:
    """Assembles mock adapters into safety-gate-ready state."""

    def __init__(self):
        self.camera = MockSensor("camera", {"person_in_path": 0.0, "person_distance_m": 3.0})
        self.depth = MockSensor("depth", {"nearest_obstacle_m": 2.5})
        self.imu = MockSensor("imu", {"balance_stable": 1.0, "tilt_deg": 1.5})
        self.joints = MockJointController()
        self.estop = MockEmergencyStop()
        self.battery_pct = 80.0
        self.human_override = False
        self.comms_ok = True

    def sensors(self) -> List[MockSensor]:
        return [self.camera, self.depth, self.imu]

    def snapshot(self) -> RobotSnapshot:
        return RobotSnapshot(
            joint_positions=dict(self.joints.positions),
            joint_limits=dict(self.joints.joint_limits),
            battery_pct=self.battery_pct,
            emergency_stop=self.estop.is_engaged(),
            human_override=self.human_override,
            comms_ok=self.comms_ok,
            sensors=[s.read() for s in self.sensors()],
        )

    def gate_state(self) -> RobotState:
        """Convert the snapshot to the Mobility Safety Gate input."""
        snap = self.snapshot()
        camera = self.camera.read()
        imu = self.imu.read()
        balance = (
            BalanceState.STABLE
            if imu.values.get("balance_stable", 0.0) >= 0.5
            else BalanceState.UNSTABLE
        )
        return RobotState(
            joint_positions=snap.joint_positions,
            joint_limits=snap.joint_limits,
            balance=balance,
            battery_pct=snap.battery_pct,
            human_override=snap.human_override,
            emergency_stop=snap.emergency_stop,
            person_in_path=bool(camera.values.get("person_in_path", 0.0)),
            person_distance_m=camera.values.get("person_distance_m"),
            comms_ok=snap.comms_ok,
            state_age_ms=0.0,
        )

    def gate_sensor_health(self) -> List[SensorHealth]:
        status_map = {
            AdapterStatus.OK: SensorStatus.OK,
            AdapterStatus.DEGRADED: SensorStatus.DEGRADED,
            AdapterStatus.FAILED: SensorStatus.FAILED,
            AdapterStatus.NOT_CONNECTED: SensorStatus.MISSING,
        }
        health = []
        for sensor in self.sensors():
            reading = sensor.read()
            health.append(
                SensorHealth(
                    name=reading.name,
                    status=status_map[reading.status],
                    age_ms=reading.age_ms(),
                    confidence=reading.confidence,
                )
            )
        return health
