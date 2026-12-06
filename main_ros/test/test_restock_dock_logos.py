"""Which opening a logo names: a dock's own logo hangs just LEFT of its opening (facing
it); the logo right of the opening is the next opening's. In the real run the walnut
opening also showed the emezon logo on its right, and that one was taken: the emezon
box was then carried to the wrong trailer. Also the dock squares on the map."""
# Author: Raymundo Gomez

import math
from types import SimpleNamespace

import numpy as np

from main_ros.restock import restock_core as RC
from main_ros.restock.docks import Dock, logo_offset, own_logo
from main_ros.restock.geometry import Camera

# A wall at x = 1.0 with a trailer opening 0.40 m wide centred on y = 0, facing +x.
DOCK = Dock('', (0.65, 0.0, 0.0), (1.30, 0.0, 0.0), 0.40, 0.50, (1.0, 0.30))
ROBOT = (0.30, 0.0, 0.0)
CAM = Camera(257.0, 257.0, 320.0, 240.0)


def pixel(cam, pose, x, y, z=0.30):
    """Where the map point (x, y, z above base_link) is in the image from `pose`."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = x - pose[0], y - pose[1]
    p_base = np.array([c * dx + s * dy, -s * dx + c * dy, z, 1.0])
    p_opt = np.linalg.inv(cam.T) @ p_base
    return [cam.fx * p_opt[0] / p_opt[2] + cam.cx, cam.fy * p_opt[1] / p_opt[2] + cam.cy]


def det(company, y):
    return {'company': company, 'conf': 0.9, 'center': pixel(CAM, ROBOT, 1.0, y)}


def test_offset_left_and_right_of_the_opening():
    cam_xy = (ROBOT[0] + CAM.T[0, 3], ROBOT[1] + CAM.T[1, 3])
    for y in (0.35, -0.35, 0.05):
        u, v = pixel(CAM, ROBOT, 1.0, y)
        off = logo_offset(cam_xy, CAM.bearing(u, v), DOCK)
        assert abs(off - y) < 0.03         # the mouth line sits 2.5 cm off the wall
    assert own_logo(0.35, DOCK.width) and not own_logo(-0.35, DOCK.width)
    assert not own_logo(1.2, DOCK.width)                   # the opening further left's
    assert logo_offset(cam_xy, math.pi, DOCK) is None     # looking away from the wall


def core(detections, docks=None, openings=()):
    c = RC.RestockCore.__new__(RC.RestockCore)
    c.s = RC.RestockSettings()
    c.ph = {'look_from': 0.0}
    c.events = []
    c._event = c.events.append
    c._save_docks = lambda: None
    c._show_zones = lambda now, force=False: None
    c.world = SimpleNamespace(docks=dict(docks or {}), openings=list(openings))
    c.p = SimpleNamespace(camera=lambda: CAM, slam_pose=lambda: ROBOT,
                          messages=lambda stream, since: [(1.0, {'detections': detections})])
    return c


def test_only_the_logo_left_of_the_opening_names_it():
    c = core([det('walnut', 0.33)] * 3 + [det('emezon', -0.33)] * 5)
    own, right, placed = c._logo_reads(DOCK)
    assert placed and own == {'walnut': 3} and right == {'emezon': 5}


def test_without_a_place_every_logo_counts_as_before():
    c = core([{'company': 'walnut', 'conf': 0.9}, {'company': 'emezon', 'conf': 0.9}])
    own, right, placed = c._logo_reads(DOCK)
    assert not placed and own == {'walnut': 1, 'emezon': 1} and not right


def test_a_dock_named_from_its_own_logo_corrects_stage_2():
    wrong = Dock('emezon', DOCK.entrance, DOCK.inside, DOCK.width, DOCK.depth, DOCK.logo)
    elsewhere = Dock('walnut', (0.65, 1.0, 0.0), (1.3, 1.0, 0.0), 0.4, 0.5, (1.0, 1.3))
    c = core([], docks={'emezon': wrong, 'walnut': elsewhere})
    c._name_dock(wrong, 'walnut')                 # its left logo reads walnut
    assert c.world.docks == {'walnut': wrong} and wrong.company == 'walnut'
    assert c.world.openings == [elsewhere] and elsewhere.company == ''
    assert any('shows the walnut logo on its left' in e for e in c.events)


class _Deep(SimpleNamespace):
    def __getattr__(self, name):
        v = _Deep()
        setattr(self, name, v)
        return v


class _Marker(SimpleNamespace):
    ADD, DELETEALL, CUBE, LINE_STRIP, TEXT_VIEW_FACING = 0, 3, 1, 4, 9

    def __init__(self):
        super().__init__(points=[], text='', header=_Deep(), pose=_Deep(), scale=_Deep(),
                         color=_Deep())


class _MarkerArray(SimpleNamespace):
    def __init__(self):
        super().__init__(markers=[])


def _zone_viz(monkeypatch):
    """zone_viz with plain stand-ins for the ROS messages (ROS may be missing, or stubbed
    by another test)."""
    import sys
    import types
    for name in ('geometry_msgs', 'geometry_msgs.msg', 'visualization_msgs',
                 'visualization_msgs.msg'):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for mod, attrs in (('geometry_msgs.msg', {'Point': lambda **kw: SimpleNamespace(**kw)}),
                       ('visualization_msgs.msg', {'Marker': _Marker,
                                                   'MarkerArray': _MarkerArray})):
        for k, v in attrs.items():
            if not hasattr(sys.modules[mod], k):
                monkeypatch.setattr(sys.modules[mod], k, v, raising=False)
    from main_ros.restock import zone_viz as zv
    monkeypatch.setattr(zv, 'Marker', _Marker)
    monkeypatch.setattr(zv, 'MarkerArray', _MarkerArray)
    monkeypatch.setattr(zv, 'Point', lambda **kw: SimpleNamespace(**kw))
    return zv


def test_dock_squares_one_colour_per_company(monkeypatch):
    zv = _zone_viz(monkeypatch)
    named = Dock('walnut', DOCK.entrance, DOCK.inside, DOCK.width, DOCK.depth, DOCK.logo)
    arr = zv.zone_markers([], None, docks=[named], openings=[DOCK])
    texts = [m.text for m in arr.markers if getattr(m, 'text', '')]
    assert 'WALNUT dock' in texts and '?' in texts
    center, yaw, side = zv.dock_square(named)
    assert abs(side - 0.40) < 1e-9 and center[0] > 0.975         # inside the mouth
