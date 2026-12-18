"""
Title: Hardware Abstraction Layer Interfaces
Author: Victor Ibhafidon

Contracts between the robot software and any physical or simulated
hardware. Real drivers (ROS 2, vendor SDKs) and the mock adapters in
mock.py implement the same interfaces, so the safety gate, planners
and tests run unchanged against simulation, mock hardware and, after
staged supervised bring-up, a real robot.

Nothing in this module talks to real hardware.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Protocol, Tuple


class AdapterStatus(Enum):
    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"
    NOT_CONNECTED = "not_connected"


@dataclass(frozen=True)
class SensorReading:
    """One timestamped sensor sample. Age is computed, never assumed."""

    name: str
    values: Dict[str, float]
    timestamp_s: float
    status: AdapterStatus = AdapterStatus.OK
    confidence: float = 0.95

    def age_ms(self, now_s: Optional[float] = None) -> float:
        now = time.monotonic() if now_s is None else now_s
        return max(0.0, (now - self.timestamp_s) * 1000.0)


@dataclass(frozen=True)
class JointCommand:
    joint: str
    target_position_rad: float
    max_speed_rad_s: float = 0.5


@dataclass
class CommandResult:
    accepted: bool
    reason: str = ""
    executed: bool = False


class SensorAdapter(Protocol):
    name: str

    def read(self) -> SensorReading:
        ...

    def health(self) -> AdapterStatus:
        ...


class ActuatorAdapter(Protocol):
    name: str

    def execute(self, command: JointCommand) -> CommandResult:
        ...

    def stop_all(self) -> CommandResult:
        ...

    def health(self) -> AdapterStatus:
        ...


class EmergencyStopAdapter(Protocol):
    """Hardware e-stop. Software can read it and request a stop.

    Resetting a physical e-stop is a human action on the device.
    Software reset exists only on the mock for simulation tests.
    """

    def is_engaged(self) -> bool:
        ...

    def request_stop(self) -> None:
        ...


@dataclass
class RobotSnapshot:
    """Point-in-time view assembled from adapters for the safety gate."""

    joint_positions: Dict[str, float] = field(default_factory=dict)
    joint_limits: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    battery_pct: float = 80.0
    emergency_stop: bool = False
    human_override: bool = False
    comms_ok: bool = True
    sensors: List[SensorReading] = field(default_factory=list)
    timestamp_s: float = field(default_factory=time.monotonic)
