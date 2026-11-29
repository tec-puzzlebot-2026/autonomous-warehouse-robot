"""box_dock.py: the face from a detection's width, and the line follower (no ROS)."""
# Author: Raymundo Gomez

import math

import numpy as np
import pytest

from main_ros.restock import box_dock as BD
from main_ros.restock import geometry as G

CAM = G.Camera(528.4, 528.4, 320.0, 240.0, (0.0939, 0.0, 0.235, 0.0, 0.3054, 0.0), 0.0)
SPEC = G.BoxSpec(0.12, 0.10, 0.135, (0.0, 0.02, 0.20))
FRAME = (640, 480)


def bbox(face, normal, z):
    s = BD.silhouette(CAM, face, normal, SPEC, z, FRAME)
    return [max(s.u_min, 0.0), max(s.v_min, 0.0), min(s.u_max, 640.0), min(s.v_max, 480.0)]


@pytest.mark.parametrize('x,y,deg,level', [(0.73, 0.0, 180, 1), (0.48, 0.03, 172, 1),
                                           (0.30, -0.01, 184, 1), (0.70, 0.10, 160, 0),
                                           (0.45, -0.06, 205, 0), (0.30, 0.0, 180, 0)])
def test_the_face_is_found_from_the_boxs_left_and_right_edges(x, y, deg, level):
    z = SPEC.level_heights[level]
    n = math.radians(deg)
    f = BD.fit_face(CAM, bbox((x, y), n, z), FRAME, SPEC, z, n)
    assert f is not None and abs(f.x - x) < 1e-3 and abs(f.y - y) < 1e-3
    assert f.resid_px < 0.5 and BD.plausible(f)


def test_noise_of_2_px_moves_the_face_only_millimetres_close_up():
    rng = np.random.default_rng(3)
    n, z = math.pi, 0.02
    bb = bbox((0.48, 0.0), n, z)                       # the pre-pose (fork tips 30 cm)
    xs, ys = [], []
    for _ in range(60):
        noisy = [v + rng.normal(0, 2.0) for v in bb]
        f = BD.fit_face(CAM, noisy, FRAME, SPEC, z, n)
        xs.append(f.x)
        ys.append(f.y)
    assert np.std(xs) < 0.010 and np.std(ys) < 0.002, (np.std(xs), np.std(ys))


def test_two_boxes_seen_as_one_are_not_plausible():
    n, z = math.pi, 0.02
    a, b = bbox((0.6, 0.066), n, z), bbox((0.6, -0.066), n, z)
    merged = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    f = BD.fit_face(CAM, merged, FRAME, SPEC, z, n)
    assert f is None or not BD.plausible(f), f.height_ratio


def test_a_box_cut_by_the_image_side_gives_no_face():
    n, z = math.pi, 0.0
    bb = bbox((0.4, 0.2), n, z)
    assert bb[0] <= 6 or bb[2] >= 634 or BD.fit_face(CAM, bb, FRAME, SPEC, z, n) is not None
    cut = [0.0] + bbox((0.5, 0.0), n, z)[1:]
    assert BD.fit_face(CAM, cut, FRAME, SPEC, z, n) is None


def test_line_coordinates_and_the_pose_on_the_line():
    line = (1.0, 2.0, -math.pi / 2)                    # face looking toward -y
    p = BD.pose_on_line(line, 0.4)
    assert p == pytest.approx((1.0, 1.6, math.pi / 2))
    a, e, psi = BD.line_coords((0.97, 1.7, math.pi / 2 + 0.1), line)
    assert a == pytest.approx(0.3) and e == pytest.approx(0.03) and psi == pytest.approx(0.1)


@pytest.mark.parametrize('e0,psi0', [(0.03, 0.0), (-0.03, math.radians(6)),
                                     (0.0, math.radians(-8))])
def test_the_line_follower_straightens_out_while_rolling_in(e0, psi0):
    line = (0.0, 0.0, math.pi)                         # face at the origin, facing -x
    th = 0.0 + psi0
    x, y = -0.48, -e0                                  # e is to the left of the way in (+y)
    dt = 0.02
    for _ in range(2000):
        v, w, left = BD.follow_line((x, y, th), line, 0.30)
        if left <= 0.003:
            break
        x += v * dt * math.cos(th)
        y += v * dt * math.sin(th)
        th += w * dt
    a, e, psi = BD.line_coords((x, y, th), line)
    assert abs(a - 0.30) < 0.005 and abs(e) < 0.002 and abs(psi) < math.radians(1.0), \
        (a, e, math.degrees(psi))


def test_lidar_tells_a_panel_behind_the_box_from_the_box_itself():
    face, n = (0.5, 0.0), math.pi                      # face 0.5 m ahead, facing the robot
    panel = [(0.5 + 0.105, k) for k in np.arange(-0.17, 0.171, 0.005)]
    assert BD.lidar_check(panel, face, n)[:2] == ('behind', 0.0)
    near_panel = [(0.5 + 0.02, k) for k in np.arange(-0.17, 0.171, 0.005)]
    mode, shift, depth = BD.lidar_check(near_panel, face, n)
    assert mode == 'behind' and shift == pytest.approx(0.07, abs=1e-6)   # face 7 cm closer
    top = [(0.5 + 0.03 * (k % 3), k) for k in np.arange(-0.06, 0.061, 0.005)]  # box top
    posts = [(0.5, -0.17), (0.5, 0.17)]
    assert BD.lidar_check(top + posts + panel, face, n)[:2] == ('box', 0.0)
    nearer_box = [(0.45, k) for k in np.arange(-0.06, 0.061, 0.005)]
    mode, shift, _ = BD.lidar_check(nearer_box, face, n)
    assert mode == 'box' and shift == pytest.approx(0.05, abs=1e-6)
    assert BD.lidar_check([], face, n)[0] is None
