"""READY remains stable for 15 s, then requires a fresh camera measurement."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

from test_wheel_odometry_calibrated import _import


def test_ready_holds_for_fifteen_seconds_then_restarts_search(monkeypatch):
    warehouse = ModuleType('warehouse_msgs')
    actions = ModuleType('warehouse_msgs.action')
    actions.PickBox = actions.SetDownBox = MagicMock()
    monkeypatch.setitem(sys.modules, 'warehouse_msgs', warehouse)
    monkeypatch.setitem(sys.modules, 'warehouse_msgs.action', actions)
    module = _import('main_ros.manipulation.real_pick_trial')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 100.0)
    trial = object.__new__(module.RealPickTrial)
    trial.stage = 'READY'
    trial.ready_at = 90.0
    trial.ready_requested = False
    trial.has_box = False
    trial.drop_state = 'IDLE'
    trial.last_classical_scan_at = 100.0
    trial.clear_measurement = MagicMock()
    trial.publish = lambda stage, detail: setattr(trial, 'stage', stage)

    assert trial.ready_remaining() == 5.0
    assert trial.process_image(object()) is False
    trial.clear_measurement.assert_not_called()
    assert trial.stage == 'READY'

    trial.ready_at = 84.9
    assert trial.process_image(object()) is False
    trial.clear_measurement.assert_called_once()
    assert trial.stage == 'WAIT_SENSORS'


def test_ready_request_remains_pinned_until_pickup_command(monkeypatch):
    warehouse = ModuleType('warehouse_msgs')
    actions = ModuleType('warehouse_msgs.action')
    actions.PickBox = actions.SetDownBox = MagicMock()
    monkeypatch.setitem(sys.modules, 'warehouse_msgs', warehouse)
    monkeypatch.setitem(sys.modules, 'warehouse_msgs.action', actions)
    module = _import('main_ros.manipulation.real_pick_trial')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 100.0)
    trial = object.__new__(module.RealPickTrial)
    trial.stage = 'READY'
    trial.ready_at = 80.0
    trial.ready_requested = True
    trial.has_box = False
    trial.drop_state = 'IDLE'
    trial.clear_measurement = MagicMock()
    assert trial.process_image(object()) is False
    trial.clear_measurement.assert_not_called()
    assert trial.stage == 'READY'


def test_bad_camera_frame_after_r_keeps_waiting_for_a_valid_one(monkeypatch):
    warehouse = ModuleType('warehouse_msgs')
    actions = ModuleType('warehouse_msgs.action')
    actions.PickBox = actions.SetDownBox = MagicMock()
    monkeypatch.setitem(sys.modules, 'warehouse_msgs', warehouse)
    monkeypatch.setitem(sys.modules, 'warehouse_msgs.action', actions)
    module = _import('main_ros.manipulation.real_pick_trial')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 100.0)
    trial = object.__new__(module.RealPickTrial)
    trial.stage = 'READY'
    trial.ready_at = 90.0
    trial.ready_requested = True
    trial.pick_pending_at = 100.0
    trial.has_box = False
    trial.drop_state = 'IDLE'
    trial.last_classical_scan_at = 100.0
    trial.last_detector_stamp = 100.0
    trial.measurement = object()
    trial.snapshot_valid = lambda: True
    trial.clear_measurement = MagicMock()
    trial.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_000_000_000))
    bad_frame = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=100, nanosec=0)))

    assert trial.process_image(bad_frame, force=True) is False
    assert trial.pick_pending_at == 100.0
    assert trial.stage == 'READY'
    trial.clear_measurement.assert_not_called()
