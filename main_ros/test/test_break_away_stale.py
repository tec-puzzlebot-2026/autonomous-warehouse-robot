"""BreakAway: a late heading (busy computer) never raises the turn speed."""
from main_ros.restock.break_away import BreakAway


def test_no_heading_keeps_the_floor_and_never_escalates():
    ba = BreakAway(floor=0.5, max_floor=0.8)
    for t in range(0, 50):
        w = ba.command(0.0, 0.2, None, t * 0.1)
    assert w == 0.5 and ba.floor == 0.5


def test_a_real_stall_still_escalates_up_to_the_cap():
    ba = BreakAway(floor=0.5, max_floor=0.8)
    for t in range(0, 100):
        ba.command(0.0, 0.2, 1.0, t * 0.1)          # heading never changes
    assert ba.floor == 0.8
