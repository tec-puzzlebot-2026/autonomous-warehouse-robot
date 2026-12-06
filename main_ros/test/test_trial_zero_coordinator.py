"""A pickup waits for the specific 0 mm goal before handing off to PickBox."""

from main_ros.manipulation.trial_dashboard_core import ZeroCoordinator


def update(zero, now, state, state_at=None, ack_at=None, height=0.0,
           height_at=None, subscribers=1, publishers=1, safe_to_start=True):
    return zero.update(now, state, state_at, ack_at, height, height_at,
                       subscribers, publishers, safe_to_start)


def test_startup_zero_waits_for_operate_and_its_own_arrival():
    zero = ZeroCoordinator(True)
    assert update(zero, 1.0, None) is None
    assert update(zero, 1.1, 'READY_STOPPED', 1.1, publishers=2) is None
    assert update(zero, 1.1, 'READY_STOPPED', 1.1, safe_to_start=False) is None
    assert update(zero, 1.2, 'READY_STOPPED', 1.2) == 'send'
    assert zero.state == 'SENT'
    assert update(zero, 1.4, 'ARRIVED', 1.4, height_at=1.4) is None
    assert update(zero, 1.5, 'ARRIVED', 1.5, ack_at=1.3,
                  height=3.0, height_at=1.5) is None
    assert update(zero, 1.6, 'ARRIVED', 1.6, ack_at=1.3,
                  height=0.4, height_at=1.6) == 'done'
    assert zero.state == 'DONE'


def test_pickup_requests_a_second_zero_and_fault_clears_request():
    zero = ZeroCoordinator(True)
    assert update(zero, 1.0, 'READY_STOPPED', 1.0) == 'send'
    assert update(zero, 1.3, 'ARRIVED', 1.3, ack_at=1.1,
                  height_at=1.3) == 'done'
    zero.request_pickup()
    assert zero.pick_pending and zero.state == 'WAITING'
    assert update(zero, 2.0, 'READY_STOPPED', 2.0) == 'send'
    assert update(zero, 2.1, 'FAULT: elevador', 2.1) == 'failed'
    assert not zero.pick_pending
    assert zero.state == 'FAILED'


def test_initial_switch_home_can_report_ready_stopped_after_ack():
    zero = ZeroCoordinator(True)
    assert update(zero, 1.0, 'READY_STOPPED', 1.0) == 'send'
    assert update(zero, 1.2, 'READY_STOPPED', 1.2,
                  height_at=1.2) is None
    assert update(zero, 1.8, 'READY_STOPPED', 1.8,
                  ack_at=1.1, height=0.0, height_at=1.8) == 'done'


def test_zero_timeout_does_not_trigger_pickup():
    zero = ZeroCoordinator(True)
    zero.request_pickup()
    assert update(zero, 1.0, 'READY_STOPPED', 1.0) == 'send'
    assert update(zero, 21.1, 'SETTLING', 21.1, ack_at=1.1) is None
    assert update(zero, 96.1, 'SETTLING', 96.1, ack_at=1.1) == 'failed'
    assert not zero.pick_pending
