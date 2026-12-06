"""A zero goal already touching D5 may finish before UART reports busy."""

from types import SimpleNamespace

from test_wheel_odometry_calibrated import _import

from main_ros.manipulation.control_forklift.protocol import (
    BottomSwitch, BottomSwitchD5, Position, Status,
)


def test_operate_confirms_fast_zero_without_busy_frame(monkeypatch):
    module = _import('main_ros.manipulation.control_forklift.operate')
    clock = [10.4]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(module, 'Float64', lambda data: SimpleNamespace(data=data))
    phases, heights = [], []
    calibration = SimpleNamespace(signed_span_counts=1226, operational_bottom_counts=0,
                                  counts_to_mm=lambda counts: counts / 10.0)
    packets = [Position(0), Position(0, 0),
               BottomSwitch(True, False), BottomSwitchD5(True, True),
               Status('R', False, 1226, 0, busy=False)]
    link = SimpleNamespace(poll=lambda: list(packets),
                           set_homed_bottom=lambda raw, relative: calibration)
    publisher = lambda values: SimpleNamespace(publish=lambda msg: values.append(msg.data))
    node = SimpleNamespace(
        fault=None, link=link, calibration=calibration, mode='R', moving=False,
        busy=False, last_status=10.0, latest_raw=None, latest_raw_at=0.0,
        latest_relative=None, latest_relative_at=0.0,
        bottom_d3_pressed=None, bottom_d5_pressed=None,
        bottom_d3_at=0.0, bottom_d5_at=0.0,
        bottom_switch_pub=publisher([]), bottom_d5_switch_pub=publisher([]),
        current_pub=publisher(heights),
        expected_goal=0, requested_mm=0.0, goal_sent_at=10.0,
        goal_acknowledged=False, stopped_since=None, settle_seconds=.6,
        arrival_tolerance_counts=20, startup_homed=False,
        startup_home_requested=True, ready_once=True,
        arrived_goal=None, drift_since=None, recoverable_reason=None,
        last_recoverable_code=0, startup_time=0.0, reference_sent_at=None,
        publish_state=phases.append,
        get_logger=lambda: SimpleNamespace(info=lambda _: None),
    )

    module.ForkliftNode.tick(node)
    assert node.goal_acknowledged
    assert phases[-1] == 'SETTLING'
    assert not node.startup_homed

    clock[0] = 11.1
    module.ForkliftNode.tick(node)
    assert node.startup_homed
    assert node.goal_sent_at is None
    assert phases[-1] == 'READY_STOPPED'

    clock[0] = 11.3
    module.ForkliftNode.tick(node)
    assert heights[-1] == 0.0
