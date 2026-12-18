"""
Title: Hardware Abstraction Layer Package
Author: Victor Ibhafidon

Interfaces and mock adapters between robot software and hardware.
Real drivers implement the same contracts during staged bring-up.
"""

from src.hal.interfaces import (
    AdapterStatus,
    CommandResult,
    JointCommand,
    RobotSnapshot,
    SensorReading,
)
from src.hal.mock import (
    MockEmergencyStop,
    MockJointController,
    MockRobot,
    MockSensor,
)

__all__ = [
    "AdapterStatus",
    "CommandResult",
    "JointCommand",
    "RobotSnapshot",
    "SensorReading",
    "MockEmergencyStop",
    "MockJointController",
    "MockRobot",
    "MockSensor",
]
