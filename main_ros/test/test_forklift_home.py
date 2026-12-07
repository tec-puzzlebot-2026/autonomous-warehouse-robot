"""forklift_home follows the trial dashboard's zero sequence (ZeroCoordinator)."""
from main_ros.manipulation.trial_dashboard_core import ZeroCoordinator


def test_zero_is_sent_on_ready_stopped_and_done_at_the_switch():
    z = ZeroCoordinator(True)
    assert z.update(10.0, 'READY_STOPPED', 9.9, None, None, None, 1, 1) == 'send'
    # operate acknowledges, lowers, arrives with ~0 mm
    assert z.update(11.0, 'GOAL_SENT 0.00 mm (0 cuentas)', 11.0, 10.5, None, None, 1, 1) is None
    assert z.update(15.0, 'READY_STOPPED', 15.0, 10.5, 0.3, 15.0, 1, 1) == 'done'


def test_no_acknowledgement_fails_so_forklift_home_retries():
    z = ZeroCoordinator(True)
    z.update(10.0, 'READY_STOPPED', 9.9, None, None, None, 1, 1)
    assert z.update(13.0, 'READY_STOPPED', 13.0, None, None, None, 1, 1) == 'failed'
