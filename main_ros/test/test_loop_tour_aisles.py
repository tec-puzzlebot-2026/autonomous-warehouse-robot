"""Stage 2's tour drives the aisles between racks: one loop round EACH rack (not one
round all of them, which is only a second outer loop), boxes get none, and the loop
round a rack is a plain rectangle (few waypoints).

Run:  cd main_ros && python3 -m pytest test/test_loop_tour_aisles.py -v
"""
# Author: Raymundo Gomez

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from main_ros.restock.grid import OccupancyMap  # noqa: E402
from main_ros.restock.loop_tour import LoopConfig, plan_loops  # noqa: E402

RES = 0.05


def arena(W=3.4, H=4.6):
    """Two racks side by side 0.9 m apart, a third across below them, two boxes."""
    m = 0.3
    origin = (-m, -m)
    v = np.full((int((H + 2 * m) / RES), int((W + 2 * m) / RES)), -1, np.int16)

    def fill(x0, x1, y0, y1, val):
        c0, c1 = int(round((x0 - origin[0]) / RES)), int(round((x1 - origin[0]) / RES))
        r0, r1 = int(round((y0 - origin[1]) / RES)), int(round((y1 - origin[1]) / RES))
        v[r0:r1, c0:c1] = val
    fill(0, W, 0, H, 0)
    for wall in [(-.05, W + .05, -.05, 0), (-.05, W + .05, H, H + .05),
                 (-.05, 0, -.05, H + .05), (W, W + .05, -.05, H + .05)]:
        fill(*wall, 100)
    fill(1.0, 1.1, 2.4, 3.7, 100)            # left rack
    fill(2.0, 2.1, 2.4, 3.7, 100)            # right rack
    fill(1.0, 2.2, 1.4, 1.5, 100)            # rack across
    fill(1.55, 1.65, 3.2, 3.3, 100)          # boxes
    fill(2.6, 2.7, 3.1, 3.2, 100)
    return OccupancyMap(v, origin, RES)


def test_a_loop_round_each_rack_through_the_aisle_between_them():
    grid = arena()
    goals, info = plan_loops(grid, (3.0, 3.5, 0.0), LoopConfig())
    assert info['inner_loops'] == 3                     # three racks, boxes ignored
    # the aisle between the two racks (x 1.1..2.0, y 2.4..3.7) is driven through
    aisle = [g for g in goals if 1.2 < g[0] < 1.9 and 2.3 < g[1] < 3.8]
    assert aisle
    assert len(goals) <= 45                              # still few waypoints
    clear = grid.clearance()
    for x, y, _ in goals:                                # never on a box or a rack
        r, c = grid.world_to_cell(x, y)
        assert clear[r, c] > 0.17


def test_a_lone_rack_loop_is_a_rectangle():
    grid = arena(W=3.8, H=5.0)
    goals, info = plan_loops(grid, (3.3, 3.8, 0.0), LoopConfig())
    assert info['inner_loops'] == 3
    assert len(goals) <= 36
    steps = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(goals, goals[1:])]
    assert max(steps) <= 1.5 + 0.06
