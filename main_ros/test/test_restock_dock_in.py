"""Into a trailer (DOCK_IN) without touching its side walls.

December 6 run: squared up "+2.1 deg", yet Planisferio had the robot at -6..-9 deg all
the way in (the last turn overshot after the check, and the drive held whatever heading
it started with); the fixed_logos opening was aimed 5 cm toward the right wall; the
LiDAR centering only looked beside the LiDAR, so it woke up after the box was in. The
box hit the right wall. Now:
  * the opening's middle comes from its two walls on the map (docks.mouth_center),
  * the drive waits for the base to stand still, anchors the dock's center line in the
    odometry frame from a Planisferio pose taken after that, and follows the line,
  * the wall centering looks ahead to the mouth.

Run:  cd main_ros && python3 -m pytest test/test_restock_dock_in.py -v
No ROS needed.
"""
# Author: Raymundo Gomez

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import restock_world as RW  # noqa: E402
from main_ros.restock import docks as D  # noqa: E402
from test_restock_fixed_logos import logo, opening_center, OFFSET  # noqa: E402
from test_restock_lift_port import _ports_module  # noqa: E402


# ── the opening's middle from the map ───────────────────────────────────────
def test_mouth_center_finds_the_middle_between_the_walls():
    grid = RW.make_world()
    x0, x1 = RW.DOCKS['emezon']
    for guess in (0.5 * (x0 + x1) - 0.06, 0.5 * (x0 + x1), 0.5 * (x0 + x1) + 0.05):
        # facing +y (into the top wall); left looking in = -x
        found = D.mouth_center(grid, (guess, RW.H), math.pi / 2)
        assert found is not None
        shift, width = found
        middle = guess - shift                    # left (+) is -x here
        assert abs(middle - 0.5 * (x0 + x1)) < 0.03, (guess, shift)
        assert abs(width - (x1 - x0)) < 0.06


def test_a_wrong_logo_offset_is_corrected_on_the_map(tmp_path, monkeypatch):
    import test_restock_fixed_logos as T
    monkeypatch.setattr(T, 'OFFSET', OFFSET + 0.06)          # 6 cm toward one wall
    fixed = {c: logo(c) for c in ('soriene', 'emezon', 'walnut')}
    core, _ = T.loaded(tmp_path, fixed)
    for c in fixed:
        assert abs(core.world.docks[c].entrance[0] - opening_center(c)) < 0.03, c


def test_without_the_map_check_the_offset_is_taken_as_given(tmp_path, monkeypatch):
    import test_restock_fixed_logos as T
    from main_ros.restock import restock_core as rc
    monkeypatch.setattr(T, 'OFFSET', OFFSET + 0.06)
    orig = rc.RestockSettings.__init__

    def no_map(self, *a, **k):
        orig(self, *a, **k)
        self.dock_center_from_map = False
    monkeypatch.setattr(rc.RestockSettings, '__init__', no_map)
    core, _ = T.loaded(tmp_path, {'emezon': logo('emezon')})
    assert abs(core.world.docks['emezon'].entrance[0] - opening_center('emezon')) > 0.04


# ── following the center line in ────────────────────────────────────────────
class Pub:
    def __init__(self):
        self.v = self.w = 0.0

    def publish(self, msg):
        self.v, self.w = float(msg.linear.x), float(msg.angular.z)


class Twist:
    """geometry_msgs/Twist stand-in (the ROS stub would not start at zero)."""

    def __init__(self):
        from types import SimpleNamespace
        self.linear, self.angular = SimpleNamespace(x=0.0), SimpleNamespace(z=0.0)


def ports(scan_walls=None):
    rp = _ports_module()
    rp.Twist = Twist
    p = object.__new__(rp.RestockPorts)
    p.t = 0.0
    p.clock = lambda: p.t
    p.log = lambda text: p.logs.append(text)
    p.logs = []
    p.cmd_pub = Pub()
    p.job = None
    p.drive_speed, p.turn_speed, p.v_floor, p.center_gain = 0.12, 0.5, 0.03, 6.0
    p._turn_cmd = lambda v, w: w
    p.scan, p.laser_mount = None, (0.0, 0.0, 0.0)
    p.odom, p.slam = (0.0, 0.0, 0.0), (None, -1.0)
    p._scan_points = (lambda: None) if scan_walls is None else scan_walls
    return rp, p


def simulate(p, map_pose, odom_from_map, seconds, coast=None, slam_every=0.2, slam_lag=0.1):
    """Unicycle at 20 Hz: the robot's true map pose; odometry = the same pose seen from
    another frame (rotation + offset); Planisferio poses arrive late and every 0.2 s."""
    rx, ry, rth = map_pose
    dth, ox, oy = odom_from_map
    history = []

    def to_odom(x, y, th):
        c, s = math.cos(dth), math.sin(dth)
        return (ox + c * x - s * y, oy + s * x + c * y, th + dth)
    p.odom = to_odom(rx, ry, rth)
    p.slam = (None, -1.0)
    last_slam = -1.0
    w_coast = coast or 0.0
    track = []
    while p.t < seconds:
        p._motion_tick()
        v, w = p.cmd_pub.v, p.cmd_pub.w
        if w_coast and p.t < 0.6:                 # the last turn still coasting
            w = w_coast
        rth += w * 0.05
        rx += v * 0.05 * math.cos(rth)
        ry += v * 0.05 * math.sin(rth)
        p.t += 0.05
        p.odom = to_odom(rx, ry, rth)
        history.append((p.t, (rx, ry, rth)))
        if p.t - last_slam >= slam_every:
            lagged = [h for tt, h in history if tt <= p.t - slam_lag] or [history[0][1]]
            p.slam = (lagged[-1], p.t)
            last_slam = p.t
        track.append((rx, ry, rth))
        if p.job is None:
            break
    return track


def test_the_drive_follows_the_line_not_its_starting_heading():
    rp, p = ports()
    line = (0.0, 0.0, 0.0)                                   # the dock's center line
    h = p.drive_straight(0.45, centered=True, line=line)
    track = simulate(p, (0.0, -0.04, math.radians(-7.0)), (0.6, 1.3, -2.0), 30.0)
    assert h.done() and h.result()[0]
    x, y, th = track[-1]
    assert abs(y) < 0.012, track[-1]                          # on the line at the end
    assert abs(math.degrees(th)) < 4.0
    assert max(-yy for _, yy, _ in track) < 0.05             # never drifts toward the wall
    assert any('center line' in t for t in p.logs)


def test_it_waits_for_the_base_to_stand_still_before_anchoring():
    rp, p = ports()
    p.drive_straight(0.3, centered=True, line=(0.0, 0.0, 0.0))
    # the previous turn still coasting at -0.8 rad/s for 0.6 s (about -27 deg)
    track = simulate(p, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 30.0, coast=-0.8)
    assert abs(track[-1][1]) < 0.012 and abs(math.degrees(track[-1][2])) < 4.0


def test_without_a_planisferio_pose_it_holds_its_heading():
    rp, p = ports()
    h = p.drive_straight(0.2, line=(0.0, 0.0, 0.0))
    p.odom, p.slam = (0.0, 0.0, 0.0), (None, -1.0)
    while p.t < 10 and p.job is not None:
        p._motion_tick()
        x, y, th = p.odom
        p.odom = (x + p.cmd_pub.v * 0.05, y, th)
        p.t += 0.05
    assert h.done() and h.result()[0]
    assert any('holding the heading' in t for t in p.logs)


def test_the_lidar_centering_sees_the_mouth_ahead():
    import numpy as np
    # walls 0.20 m to each side, from 0.30 m ahead (the mouth) on; robot 3 cm right
    ys = np.linspace(0.30, 0.60, 15)
    pts = np.vstack([np.column_stack([ys, np.full(15, 0.23)]),
                     np.column_stack([ys, np.full(15, -0.17)])])
    rp, p = ports(scan_walls=lambda: pts)
    off = p._centering_offset()
    assert off is not None and abs(off - (-0.03)) < 0.005       # 3 cm right of middle
    box = np.column_stack([np.full(10, 0.12), np.linspace(-0.05, 0.05, 10)])
    rp, p = ports(scan_walls=lambda: np.vstack([pts, box]))
    assert abs(p._centering_offset() - (-0.03)) < 0.005          # the carried box ignored
    rp, p = ports(scan_walls=lambda: pts[:15])                   # one wall only
    assert p._centering_offset() is None
