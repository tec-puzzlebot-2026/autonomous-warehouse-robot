"""From the real run of 2026-12-06: a rack box's face turned toward the robot that sees
it (the map alone sent Sendero round the rack), a stale pose that crashed the state
machine after a good look, boxes seen while driving placed again standing still, and a
dock found live in stage 2 kept in the mission folder."""
# Author: Raymundo Gomez

import math
import os
from types import SimpleNamespace

from main_ros.restock import mission_store as MS
from main_ros.restock import restock_core as RC
from main_ros.restock.docks import Dock


def bare_core(pose=(0.0, 0.0, 0.0), odom=(0.0, 0.0, 0.0), cam=object()):
    c = RC.RestockCore.__new__(RC.RestockCore)
    c.s = RC.RestockSettings()
    c.ph = {}
    c.events = []
    c._event = c.events.append
    c.box = SimpleNamespace(id='box_06', x=2.41, y=1.81)
    c.p = SimpleNamespace(slam_pose=lambda: pose, odom_pose=lambda: odom,
                          camera=lambda: cam,
                          pose_ages=lambda: {'SLAM pose': 1.4, 'odometry': 1.2})
    return c


def test_the_face_is_the_one_toward_the_robot():
    # box_06: seen from the lower left; the map's free side pointed up (+y)
    c = bare_core(pose=(-0.075, 0.625, 0.0))
    assert abs(c._toward_viewer(math.pi / 2, c.box) - (-math.pi / 2)) < 1e-9
    # already toward the robot: kept
    assert c._toward_viewer(-math.pi / 2, c.box) == -math.pi / 2
    # seen nearly side-on (within flip_margin_deg of square): the map's direction stays
    side = bare_core(pose=(2.41 + 1.0, 1.81 - 0.2, 0.0))
    assert side._toward_viewer(math.pi / 2, side.box) == math.pi / 2
    c.s.face_toward_viewer = False
    assert c._toward_viewer(math.pi / 2, c.box) == math.pi / 2


def test_a_stale_pose_waits_then_lets_the_caller_decide():
    c = bare_core(pose=None, odom=None)
    assert not c._poses_ready(10.0, 'measuring the box')
    assert 'SLAM pose 1.4 s old' in c.events[0]
    assert not c._poses_ready(10.0 + c.s.pose_wait_s - 0.1, 'measuring the box')
    assert c._poses_ready(10.0 + c.s.pose_wait_s, 'measuring the box')
    assert len(c.events) == 1                       # logged once
    fresh = bare_core()
    assert fresh._poses_ready(0.0, 'x') and not fresh.events


def test_no_pose_after_the_look_looks_again_instead_of_crashing():
    c = bare_core(pose=None, odom=None)
    c.dock = {'line': (1.0, 0.0, math.pi)}
    went = []
    c._goto = lambda phase, **kw: went.append((phase, kw))
    c._dock_decide('far')                           # was: TypeError on None
    assert went == [('BOX_LOOK', {'stage': 'far'})]


def test_a_dock_found_live_is_kept_when_the_final_map_misses_it(tmp_path):
    import numpy as np
    from main_ros.restock.grid import OccupancyMap  # noqa: F401
    store = MS.MissionStore(str(tmp_path / 'missions'))
    base = tmp_path / 'slam_map_x'
    img = np.full((40, 40), 128, np.uint8)        # all unknown: no dock found
    import cv2
    cv2.imwrite(str(base) + '.pgm', img)
    with open(str(base) + '.yaml', 'w') as f:
        f.write('image: slam_map_x.pgm\nresolution: 0.05\norigin: [0, 0, 0]\nnegate: 0\n'
                'occupied_thresh: 0.65\nfree_thresh: 0.25\n')
    live = Dock('soriene', (1.0, 1.5, -1.57), (1.0, 0.9, -1.57), 0.38, 0.5, (1.3, 1.2))
    landmarks = {'markers': [], 'logos': [{'id': 'soriene', 'x': 1.3, 'y': 1.2, 'yaw': 1.57}],
                 'docks': [live.to_dict()]}
    folder, info = MS.save_mission_folder(store, str(base), landmarks, {}, ['soriene', 'emezon'],
                                          [], {}, None)
    assert info['docks'] == ['soriene'] and info['docks_kept_live'] == ['soriene']
    assert info['missing_docks'] == ['emezon']
    saved = MS.read_yaml(os.path.join(folder, MS.DOCKS))
    assert saved['docks'][0]['company'] == 'soriene'
