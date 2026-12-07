"""A failed PickBox lowers the forks (SetDownBox) before Phase 4 backs off."""
from types import SimpleNamespace

from main_ros.restock import restock_core as RC


def test_failed_pick_lowers_the_forks_then_backs_off():
    c = RC.RestockCore.__new__(RC.RestockCore)
    c.s = RC.RestockSettings()
    c.ph, c.events, c.calls, c.dock = {}, [], [], {}
    c._event = c.events.append
    c.box = SimpleNamespace(id='box_01', picks=1)
    c._vision_mode = lambda: False
    c.p = SimpleNamespace(set_down=lambda bid, where: ('set_down', bid, where),
                          drive_straight=lambda d: ('drive', round(d, 3)))
    awaited = []

    def fake_await(job, timeout, ok, err, what):
        awaited.append((job, what))
        if what == 'lower the forks':
            ok()
    c._await = fake_await
    c._pick_failed('elevador: GOAL_NOT_REACHED')
    assert awaited[0] == (('set_down', 'box_01', 'pick_failed'), 'lower the forks')
    assert awaited[1][1] == 'back off' and awaited[1][0][0] == 'drive' and awaited[1][0][1] < 0
