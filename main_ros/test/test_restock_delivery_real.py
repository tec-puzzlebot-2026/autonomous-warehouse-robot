"""Phase 4 delivery on the real arena: deeper drop-off, a 'full' trailer still takes
the box, and a box with no dock goes to the fallback company's dock (walnut)."""
import math
from types import SimpleNamespace

from main_ros.restock import restock_core as RC
from main_ros.restock.docks import Dock


def core(**settings):
    c = RC.RestockCore.__new__(RC.RestockCore)
    c.s = RC.RestockSettings(**settings)
    c.spec = c.s.spec
    c.ph, c.events, c.calls = {}, [], []
    c._event = c.events.append
    c._fallback_for = None
    # emezon trailer opening down (-y): entrance at y=1.5, inside 0.6 m further in
    dock = Dock('emezon', (1.0, 1.5, -math.pi / 2), (1.0, 0.9, -math.pi / 2), 0.4, 0.5, (1.3, 1.6))
    walnut = Dock('walnut', (2.0, 1.5, -math.pi / 2), (2.0, 0.9, -math.pi / 2), 0.4, 0.5, (2.3, 1.6))
    c.world = SimpleNamespace(docks={'emezon': dock, 'walnut': walnut}, openings=[],
                              drop_zone=None)
    c.boxes = []
    c.box = SimpleNamespace(id='box_09', company='emezon', dock=None, status='carried')
    c._goto = lambda phase, **kw: c.calls.append((phase, kw))
    return c


def delivered(c, n, dock='emezon'):
    c.boxes = [SimpleNamespace(id=f'b{i}', dock=dock, status='delivered') for i in range(n)]


def test_the_first_box_goes_deeper_by_dock_extra_in_m():
    (x0, y0), _, _ = core()._dock_slot('emezon')
    (x1, y1), _, _ = core(dock_extra_in_m=0.20)._dock_slot('emezon')
    assert abs(x1 - x0) < 1e-9 and abs((y0 - y1) - 0.20) < 1e-9   # 20 cm further in (-y)


def test_a_full_trailer_still_takes_the_box_just_past_the_mouth():
    c = core(dock_overflow=True, dock_overflow_in_m=0.10)
    delivered(c, 9)
    (x, y), k, fits = c._dock_slot('emezon')
    assert k == 9 and not fits
    # entrance 1.5 -> mouth 0.35 in (1.15) -> box center 0.10 + half a box further
    assert abs(y - (1.5 - (0.35 + c.spec.depth / 2 + 0.10))) < 1e-9
    c._enter_DOCK_ALIGN.__func__  # the align no longer sends it to the floor:
    c.p = SimpleNamespace(slam_pose=lambda: None)
    c.detail = ''
    c._enter_DOCK_ALIGN(dock='emezon')
    assert c.calls[-1][0] == 'DOCK_IN' and any('looks full' in e for e in c.events)


def test_without_overflow_a_full_trailer_goes_to_the_floor():
    c = core()
    delivered(c, 9)
    c.p = SimpleNamespace(slam_pose=lambda: None)
    c.detail = ''
    c._enter_DOCK_ALIGN(dock='emezon')
    assert c.calls[-1][0] == 'FLOOR_GO'


def test_no_dock_goes_to_walnut_once_then_the_floor():
    c = core(fallback_dock='walnut')
    c.box.company = 'acme'
    c._no_dock('no dock known for acme')
    assert c.calls[-1] == ('DELIVER_GO', {'dock': 'walnut'})
    c._no_dock('no dock shows the walnut logo')          # walnut failed too
    assert c.calls[-1][0] == 'FLOOR_GO'


def test_no_fallback_configured_keeps_the_drop_zone():
    c = core()
    c._no_dock('data missing')
    assert c.calls[-1][0] == 'FLOOR_GO'


def test_deliver_go_with_the_fallback_dock_drives_to_walnut():
    c = core(fallback_dock='walnut')
    c.box.company = 'acme'
    c.world.openings = ['an unnamed opening']        # must not send it searching again
    navs = []
    c._vision = lambda: None
    c._start_look = lambda *a: None
    c.p = SimpleNamespace(now=lambda: 0.0)
    c._nav = lambda goal, *a: navs.append(goal)
    c.detail = ''
    c._enter_DELIVER_GO(dock='walnut')
    assert navs == [c.world.docks['walnut'].entrance] and not c.calls
