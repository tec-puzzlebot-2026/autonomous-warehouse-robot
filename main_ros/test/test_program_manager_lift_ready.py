"""The real lift must touch a bottom switch before mission bring-up continues."""

from types import SimpleNamespace

from test_wheel_odometry_calibrated import _import


def test_ready_probe_waits_for_exact_state_and_resets_on_restart(monkeypatch):
    pm = _import('main_ros.control.program_manager')
    monkeypatch.setattr(pm, 'get_message', lambda _type: object)
    manager = object.__new__(pm.ProgramManager)
    manager._msg_probes = {}
    subscriptions = []
    destroyed = []

    def subscribe(_msg_type, topic, callback, _qos, raw):
        assert topic == '/forklift/state'
        assert raw is False
        handle = SimpleNamespace(callback=callback)
        subscriptions.append(handle)
        return handle

    manager.create_subscription = subscribe
    manager.destroy_subscription = destroyed.append
    manager._log_line = lambda _text: None
    topics = {'/forklift/state': ['std_msgs/msg/String']}
    manager._graph_snapshot = lambda: (0.0, set(), set(), topics)
    check = {'message_equals': '/forklift/state=READY_STOPPED'}

    assert not manager._check(check)
    subscriptions[-1].callback(SimpleNamespace(data='HOMING'))
    assert not manager._check(check)
    subscriptions[-1].callback(SimpleNamespace(data='READY_STOPPED'))
    assert manager._check(check)
    assert len(destroyed) == 1

    manager._drop_probe('/forklift/state', 'READY_STOPPED')
    assert not manager._check(check)
    assert len(subscriptions) == 2
