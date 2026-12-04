"""First look at a box spotted from far away: when no box stands in the band around the
spotting ray but one box is seen steadily beside it (the spotting bearing was off), the
robot docks to that box instead of giving up; neighbours that disagree, a box too far
from the spot, or a box already handled are not taken."""
# Author: Raymundo Gomez

import math
from types import SimpleNamespace

from main_ros.restock import restock_core as RC


def core(misses, others_boxes=(), drop=None):
    c = RC.RestockCore.__new__(RC.RestockCore)
    c.s = RC.RestockSettings()
    c.box = RC.Box(id='box_02', x=1.20, y=1.20, level=1)
    c.boxes = [c.box] + list(others_boxes)
    c.world = SimpleNamespace(drop_zone=drop)
    c.dock = c._new_dock()
    # spotted from (0, 1.2) looking along +x, 1.2 m away
    c.dock['spot'] = (1.20, 1.20, 1.0, 0.0, 1.2, 0.0, 1.20)
    c._gate_misses = list(misses)
    c.events, c.gone = [], []
    c._event = c.events.append
    c._goto = lambda phase, **a: c.gone.append((phase, a))
    c.p = SimpleNamespace(slam_pose=lambda: (0.6, 1.2, 0.0))
    return c


def test_a_steady_box_beside_the_spot_is_taken():
    c = core([(0.11, 0.39), (0.09, 0.44), (0.12, 0.42), (0.10, 0.41)])
    assert c._reanchor()
    assert math.isclose(c.box.x, 1.20 + 0.105, abs_tol=0.02)
    assert math.isclose(c.box.y, 1.20 + 0.415, abs_tol=0.02)
    assert c.gone == [('BOX_LOOK', {'stage': 'far'})]
    assert c.dock['reanchors'] == 1 and c.dock['spot'][0] == c.box.x


def test_only_once():
    c = core([(0.1, 0.4)] * 4)
    assert c._reanchor()
    c._gate_misses = [(0.1, 0.4)] * 4
    assert not c._reanchor()


def test_scattered_sightings_are_not_one_box():
    c = core([(0.1, 0.40), (0.1, -0.40), (0.4, 0.10), (-0.3, 0.2)])
    assert not c._reanchor()


def test_too_far_from_the_spot():
    c = core([(0.6, 0.6)] * 4)
    assert not c._reanchor()


def test_not_a_box_already_delivered_or_in_the_drop_zone():
    done = RC.Box(id='box_01', x=1.30, y=1.61, level=1, status='delivered')
    assert not core([(0.1, 0.41)] * 4, others_boxes=[done])._reanchor()
    dz = SimpleNamespace(contains=lambda x, y: True)
    assert not core([(0.1, 0.41)] * 4, drop=dz)._reanchor()
