"""pick_back's IR carry check (carry_sensor "ir_cover"): while the robot backs out, the
box on the forks keeps the IR sensors covered; a box left on the shelf uncovers them.
No ROS needed: the node object is built without __init__ and fed messages directly."""
# Author: Raymundo Gomez

import importlib
import importlib.abc
import importlib.machinery
import sys
import types
from unittest import mock

ROS = ('rclpy', 'geometry_msgs', 'sensor_msgs', 'std_msgs', 'std_srvs', 'nav_msgs',
       'cv_bridge', 'tf2_ros', 'rcl_interfaces', 'builtin_interfaces')


class _Node:
    pass


class _Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Empty ROS modules, only where ROS is not installed (this test needs none of it)."""

    def find_spec(self, name, path, target=None):
        if name.split('.')[0] in ROS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = mock.MagicMock()
        m.__path__, m.__spec__ = [], spec
        if spec.name == 'rclpy.node':
            m.Node = _Node
        return m

    def exec_module(self, module):
        pass


def _pick_back():
    name = 'main_ros.manipulation.control_forklift.pick_back'
    try:
        return importlib.import_module(name)
    except ImportError:
        stubs = _Stubs()
        sys.meta_path.insert(0, stubs)
        try:
            return importlib.import_module(name)
        finally:
            sys.meta_path.remove(stubs)
            for mod in [m for m in sys.modules if m.split('.')[0] in ROS]:
                del sys.modules[mod]


class Msg:
    def __init__(self, data):
        self.data = data


def node():
    pb = _pick_back()
    o = object.__new__(pb.PhysicalPickBack)
    clock = {'t': 100.0}
    o._now = lambda: clock['t']
    o.samples, o.arrivals = {}, {}
    o.seq, o.arrival_seq, o.lift_sent_seq, o.last_ir1_seq = 0, {}, 0, 0
    o.lift_goal, o.lift_ack = None, False
    o.cfg = types.SimpleNamespace(carry_sensor='ir_cover', ir_cover_mm=0.0)
    o.carry_hits = o.static_hits = 0
    o.load_confirmed, o.last_carry_echo = False, 0.0
    o.ir_seen = {1: 0, 2: 0}
    o.phase, o.aborted = 'regresando', None
    o.abort = lambda reason: setattr(o, 'aborted', reason)
    return o, clock


def feed(o, clock, n, state, mm=None):
    clock['t'] += 0.05
    if mm is not None:
        o.receive(f'ir{n}', Msg(float(mm)))
    o.receive(f'ir{n}_state', Msg(state))


def test_the_box_on_the_forks_keeps_the_ir_covered_while_backing_out():
    o, clock = node()
    for k in range(6):
        backed = 0.06 + 0.02 * k
        feed(o, clock, 1, 'MENOR_12_CM')
        feed(o, clock, 2, 'MENOR_12_CM')
        o.carry_check(backed, None, None)
    assert o.load_confirmed and o.aborted is None


def test_a_box_left_on_the_shelf_uncovers_the_ir_and_aborts():
    o, clock = node()
    for k in range(6):
        backed = 0.06 + 0.03 * k
        mm = 1000 * backed + 60           # the face it left behind, moving away
        state = 'OK' if mm >= 120 else 'MENOR_12_CM'
        feed(o, clock, 1, state, mm if state == 'OK' else None)
        feed(o, clock, 2, state, mm if state == 'OK' else None)
        o.carry_check(backed, None, None)
    assert not o.load_confirmed
    assert o.aborted and 'quedó en su lugar' in o.aborted


def test_one_covered_sensor_is_enough():
    """The box can sit a little to one side: one covered sensor confirms it."""
    o, clock = node()
    for k in range(4):
        feed(o, clock, 1, 'MENOR_12_CM')
        feed(o, clock, 2, 'OK', 420.0)    # the other one sees past the box
        o.carry_check(0.06 + 0.02 * k, None, None)
    assert o.load_confirmed and o.aborted is None


def test_no_new_readings_decide_nothing():
    o, clock = node()
    feed(o, clock, 1, 'MENOR_12_CM')
    for _ in range(5):
        o.carry_check(0.10, None, None)   # the same reading, again and again
    assert o.carry_hits == 1 and not o.load_confirmed
