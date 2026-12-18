"""
Title: Test Hardware Abstraction Layer Contracts
Author: Victor Ibhafidon

Contract tests for the mock HAL adapters and their integration with
the Mobility Safety Gate. These prove software behaviour against
simulated hardware only.
"""

import time

from src.hal.interfaces import AdapterStatus, JointCommand
from src.hal.mock import MockEmergencyStop, MockJointController, MockRobot, MockSensor
from src.safety.mobility_gate import (
    ActionProposal,
    Decision,
    MobilitySafetyGate,
)


def test_sensor_reading_age_and_fault_injection():
    sensor = MockSensor("camera")
    reading = sensor.read()
    assert reading.status is AdapterStatus.OK
    assert reading.age_ms() < 1000
    sensor.freeze()
    frozen_age = sensor.read().age_ms()
    time.sleep(0.02)
    assert sensor.read().age_ms() > frozen_age + 10
    sensor.degrade()
    assert sensor.health() is AdapterStatus.DEGRADED
    sensor.fail()
    assert sensor.health() is AdapterStatus.FAILED
    sensor.recover()
    assert sensor.health() is AdapterStatus.OK


def test_joint_controller_limits_and_stop():
    joints = MockJointController()
    ok = joints.execute(JointCommand("elbow_left", 1.0))
    assert ok.accepted and ok.executed
    past_limit = joints.execute(JointCommand("elbow_left", 99.0))
    assert not past_limit.accepted
    unknown = joints.execute(JointCommand("toe_left", 0.1))
    assert not unknown.accepted
    joints.stop_all()
    stopped = joints.execute(JointCommand("elbow_left", 0.5))
    assert not stopped.accepted
    joints.resume()
    assert joints.execute(JointCommand("elbow_left", 0.5)).accepted


def test_estop_latches_until_reset():
    estop = MockEmergencyStop()
    assert not estop.is_engaged()
    estop.request_stop()
    assert estop.is_engaged()
    estop.reset()
    assert not estop.is_engaged()


def test_mock_robot_clear_path_allows_movement():
    robot = MockRobot()
    gate = MobilitySafetyGate()
    decision = gate.evaluate(
        ActionProposal(action_id="t1", action_type="move_direction"),
        robot.gate_state(),
        robot.gate_sensor_health(),
    )
    assert decision.decision is Decision.ALLOW
    assert decision.permit is not None


def test_mock_robot_person_in_path_holds():
    robot = MockRobot()
    robot.camera.set_values({"person_in_path": 1.0, "person_distance_m": 0.8})
    gate = MobilitySafetyGate()
    decision = gate.evaluate(
        ActionProposal(action_id="t2", action_type="move_direction"),
        robot.gate_state(),
        robot.gate_sensor_health(),
    )
    assert decision.decision in (Decision.HOLD, Decision.HANDOVER, Decision.STOP)


def test_mock_robot_failed_sensor_stops():
    robot = MockRobot()
    robot.depth.fail()
    gate = MobilitySafetyGate()
    decision = gate.evaluate(
        ActionProposal(action_id="t3", action_type="move_direction"),
        robot.gate_state(),
        robot.gate_sensor_health(),
    )
    assert decision.decision is Decision.STOP


def test_mock_robot_estop_stops():
    robot = MockRobot()
    robot.estop.request_stop()
    gate = MobilitySafetyGate()
    decision = gate.evaluate(
        ActionProposal(action_id="t4", action_type="move_direction"),
        robot.gate_state(),
        robot.gate_sensor_health(),
    )
    assert decision.decision is Decision.STOP
