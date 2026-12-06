"""A sensor gap must not latch a false zero or hide independent vision."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

from test_wheel_odometry_calibrated import _import

from main_ros.manipulation.control_forklift.protocol import BottomSwitch, BottomSwitchD5, Status
from main_ros.manipulation.trial_dashboard_core import ZeroCoordinator


def test_zero_without_both_fresh_readings_waits_without_fault(monkeypatch):
    module = _import('main_ros.manipulation.control_forklift.operate')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 10.0)
    states = []
    node = SimpleNamespace(
        fault=None, startup_homed=False, mode='R', last_status=9.9,
        busy=False, goal_sent_at=None,
        bottom_d3_pressed=None, bottom_d5_pressed=True,
        bottom_d3_at=0.0, bottom_d5_at=9.9,
        publish_state=states.append,
    )
    module.ForkliftNode.on_target(node, SimpleNamespace(data=0.0))
    assert node.fault is None
    assert states == ['WAIT_SWITCH_DATA: esperando D3/D5 recientes']


def test_fault_does_not_stop_switch_telemetry(monkeypatch):
    module = _import('main_ros.manipulation.control_forklift.operate')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 10.0)
    monkeypatch.setattr(module, 'String', lambda data: SimpleNamespace(data=data))
    d3, d5, states = [], [], []
    publisher = lambda values: SimpleNamespace(publish=lambda msg: values.append(msg.data))
    node = SimpleNamespace(
        fault='falla previa', link=SimpleNamespace(poll=lambda: [
            BottomSwitch(True, False), BottomSwitchD5(True, True)]),
        publish_state=states.append,
        bottom_switch_pub=publisher(d3), bottom_d5_switch_pub=publisher(d5),
        bottom_d3_pressed=None, bottom_d5_pressed=None,
        bottom_d3_at=0.0, bottom_d5_at=0.0,
    )
    module.ForkliftNode.tick(node)
    assert d3 == ['LIBRE'] and d5 == ['PRESIONADO']
    assert node.bottom_d5_at == 10.0
    assert states == ['FAULT: falla previa']


def test_old_d3_warning_does_not_hide_new_switch_frames(monkeypatch):
    module = _import('main_ros.manipulation.control_forklift.operate')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 10.0)
    monkeypatch.setattr(module, 'String', lambda data: SimpleNamespace(data=data))
    d3, d5, states = [], [], []
    publisher = lambda values: SimpleNamespace(publish=lambda msg: values.append(msg.data))
    node = SimpleNamespace(
        fault=None, link=SimpleNamespace(poll=lambda: [
            Status('R', False, 1226, 0, fault_code=8),
            BottomSwitch(True, False), BottomSwitchD5(True, True)]),
        publish_state=states.append, mode='R', moving=False, busy=False,
        expected_goal=None, startup_home_requested=False, startup_homed=False,
        last_recoverable_code=0, recoverable_reason=None,
        goal_sent_at=None, ready_once=True, startup_time=0.0,
        bottom_switch_pub=publisher(d3), bottom_d5_switch_pub=publisher(d5),
        bottom_d3_pressed=None, bottom_d5_pressed=None,
        bottom_d3_at=0.0, bottom_d5_at=0.0,
    )
    module.ForkliftNode.tick(node)
    assert d3 == ['LIBRE'] and d5 == ['PRESIONADO']
    assert node.fault is None
    assert states == ['WAIT_SWITCH_DATA: lectura D3/D5 interrumpida']


def test_camera_calculates_with_faulted_lift_and_no_odometry(monkeypatch):
    warehouse = ModuleType('warehouse_msgs')
    actions = ModuleType('warehouse_msgs.action')
    actions.PickBox = actions.SetDownBox = MagicMock()
    monkeypatch.setitem(sys.modules, 'warehouse_msgs', warehouse)
    monkeypatch.setitem(sys.modules, 'warehouse_msgs.action', actions)
    module = _import('main_ros.manipulation.real_pick_trial')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 10.0)
    monkeypatch.setattr(module, 'stamp_seconds', lambda _: 10.0)
    monkeypatch.setattr(module, 'detector_frame_is_fresh', lambda *_: True)
    monkeypatch.setattr(module, 'image_to_bgr', lambda _: object())
    monkeypatch.setattr(module, 'camera_intrinsics', lambda *_: object())
    face = SimpleNamespace(forward_m=.30, lateral_m=0.0, height_mm=108.0,
                           support_z_mm=0.0)
    monkeypatch.setattr(module, 'measure_classical_face', lambda *_args, **_kw: (face, None))
    camera = SimpleNamespace(header=SimpleNamespace(frame_id='camera'),
                             width=640, height=480, d=[])
    image = SimpleNamespace(header=SimpleNamespace(frame_id='camera', stamp=None),
                            width=640, height=480)
    trial = SimpleNamespace(
        stage='WAIT_SENSORS', ready_requested=False, last_classical_scan_at=0.0,
        last_detector_stamp=-1.0, measurement=None, has_box=False,
        drop_state='IDLE', detector_image_topic='/camera/image_rect', auto_face=False,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10_000_000_000)),
        fresh=lambda key, _: camera if key == 'camera' else
              SimpleNamespace(data='FAULT') if key == 'forklift/state' else None,
        camera_pose=lambda _: object(), cfg=SimpleNamespace(), last_detail='',
    )
    assert module.RealPickTrial.process_image(trial, image) is False
    assert trial.live_face is face
    assert trial.live_face_at == 10.0
    assert trial.measurement is None


def test_zero_coordinator_reports_unaccepted_goal_promptly():
    zero = ZeroCoordinator(True)
    assert zero.update(10.0, 'READY_STOPPED', 10.0, None, None, None,
                       1, 1, True) == 'send'
    assert zero.update(10.1, 'WAIT_SWITCH_DATA: esperando D3/D5', 10.1,
                       None, None, None, 1, 1, True) == 'failed'
    assert zero.state == 'FAILED'
