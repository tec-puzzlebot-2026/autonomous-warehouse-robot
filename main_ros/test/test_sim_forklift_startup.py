"""Tests for simulation startup clearance and tolerance/recovery behavior."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from main_ros.manipulation.sim_forklift import LiftModel


def advance(m, begin, end, follow=True):
    for i in range(round(begin*100), round(end*100)):
        cmd = m.step(i/100, 0.01)
        if follow and cmd is not None:
            m.measure(cmd)


def test_startup_waits_for_joint_feedback_and_settles():
    m = LiftModel(startup_height_mm=12.0, tolerance_mm=0.25)
    advance(m, 0, 1)
    assert m.command is None and not m.startup_ready
    m.measure(0)
    advance(m, 1, 1.1)
    assert not m.startup_ready and m.state == 'MOVING'
    advance(m, 1.1, 2)
    assert m.startup_ready and m.state == 'ARRIVED' and m.height == 12
    assert m.set_goal(25.1, 2)
    advance(m, 2, 3)
    assert m.state == 'ARRIVED' and m.height == 25.1


def test_startup_stall_does_not_claim_ready():
    m = LiftModel(startup_height_mm=12.0, timeout_s=1)
    m.measure(0)
    advance(m, 0, 2, False)
    assert not m.startup_ready and m.state.startswith('GOAL_NOT_REACHED')


def test_held_height_can_recover_long_after_startup():
    m = LiftModel(startup_height_mm=12.0, tolerance_mm=0.25, timeout_s=1)
    m.measure(0)
    advance(m, 0, 2)
    assert m.state == 'ARRIVED'
    m.measure(11)
    m.step(20, .01)
    assert m.state == 'MOVING' and m.goal == 12
    advance(m, 20.01, 21)
    assert m.state == 'ARRIVED'


def test_disabled_startup_preserves_explicit_goal():
    m = LiftModel()
    m.measure(0)
    m.set_goal(70, 0)
    advance(m, 0, 1.5)
    assert m.state == 'ARRIVED' and m.height == 70


def test_stop_during_startup_does_not_restart_motion():
    m = LiftModel(startup_height_mm=12.0)
    m.measure(0)
    advance(m, 0, .05)
    m.stop()
    hold = m.command
    advance(m, .05, 2)
    assert m.command == hold and not m.startup_ready


def test_zero_tolerance_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        LiftModel(tolerance_mm=0)


def test_arrival_does_not_accept_wrong_measured_height():
    m = LiftModel(tolerance_mm=.25)
    m.measure(0)
    m.set_goal(25.1, 0)
    advance(m, 0, 1, False)
    m.measure(24.8)
    advance(m, 1, 2, False)
    assert m.state == 'MOVING'
    m.measure(25.0)
    advance(m, 2, 3, False)
    assert m.state == 'ARRIVED'
