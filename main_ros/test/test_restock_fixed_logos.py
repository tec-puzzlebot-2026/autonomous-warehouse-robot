"""fixed_logos (restock.yaml): logos placed by hand on the map, so restocking always
knows every company's dock (the opening to the logo's right), whatever stage 2 saw or
saved wrongly, and never checks the logo on site.

Run:  cd main_ros && python3 -m pytest test/test_restock_fixed_logos.py -v
"""
# Author: Raymundo Gomez

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import restock_world as RW  # noqa: E402
from main_ros.restock import mission_store as MS  # noqa: E402
from main_ros.restock import restock_core as rc  # noqa: E402
from test_restock_core import SimPorts, box_on_rack, make_core, make_folder, run  # noqa: E402

# the test arena: logo 0.15 m left of a 0.40 m opening -> its center 0.35 m to the right
OFFSET = 0.35


def logo(company):
    x, y = RW.logo_positions(with_view=False)[company]
    return [x, y]


def opening_center(company):
    x0, x1 = RW.DOCKS[company]
    return 0.5 * (x0 + x1)


def loaded(tmp_path, fixed, drop_dock=None, swap=False):
    folder, docks = make_folder(tmp_path, drop_dock=drop_dock)
    if swap:                                  # stage 2 named the emezon opening walnut
        d = docks['emezon'].to_dict()
        d['company'] = 'walnut'
        saved = [x.to_dict() for c, x in docks.items() if c not in ('walnut', 'emezon')]
        MS.write_yaml(os.path.join(folder, MS.DOCKS), {'docks': saved + [d]})
    ports = SimPorts(folder, [])
    s = rc.RestockSettings(approach_mode='sendero', survey=False, fixed_logos=fixed,
                           fixed_dock_offset_m=OFFSET)
    core = rc.RestockCore(ports, s, 'full')
    core.start()
    for _ in range(5):
        core.tick()
        ports.t += 0.1
    return core, ports


def test_every_fixed_logo_gives_its_dock_even_one_stage_2_missed(tmp_path):
    fixed = {c: logo(c) for c in ('soriene', 'emezon', 'walnut')}
    core, ports = loaded(tmp_path, fixed, drop_dock='soriene')
    for c in fixed:
        d = core.world.docks[c]
        assert abs(d.entrance[0] - opening_center(c)) < 0.03, (c, d.entrance)
        assert abs(d.entrance[1] - (RW.H - 0.35)) < 0.05             # facing the wall (+y)
        assert abs(d.entrance[2] - 1.5708) < 0.05
        assert d.depth > 0.4                                          # measured on the map
    assert core.fixed_docks == set(fixed)
    assert not any('NO dock' in m for m in ports.logs)
    saved = MS.read_yaml(os.path.join(core.folder, MS.DOCKS))['docks']
    assert sorted(x['company'] for x in saved) == sorted(fixed)


def test_a_fixed_logo_wins_over_a_wrong_saved_dock(tmp_path):
    fixed = {c: logo(c) for c in ('soriene', 'emezon', 'walnut')}
    core, _ports = loaded(tmp_path, fixed, swap=True)
    for c in fixed:
        assert abs(core.world.docks[c].entrance[0] - opening_center(c)) < 0.03


def test_an_explicit_facing_is_used_as_given(tmp_path):
    x, y = logo('walnut')
    core, _ports = loaded(tmp_path, {'walnut': [x, y, 90.0]})
    assert abs(core.world.docks['walnut'].entrance[0] - opening_center('walnut')) < 0.03


def test_a_fixed_dock_is_entered_without_checking_its_logo(tmp_path):
    # the emezon trailer shows the walnut logo: a checked dock would be refused
    s = rc.RestockSettings(approach_mode='sendero', look_settle_s=0.2, look_s=0.5, read_s=0.5,
                           acquire_s=0.4, logo_look_s=0.4, survey=False,
                           inspect_other_faces=True, no_qr_company='', require_logo=True,
                           fixed_logos={c: logo(c) for c in ('soriene', 'emezon', 'walnut')},
                           fixed_dock_offset_m=OFFSET)
    b = box_on_rack('emezon')
    core, ports = make_core(tmp_path, [b], settings=s, dock_logos={'emezon': 'walnut'})
    run(core, ports)
    assert core.done and core.outcome.startswith('COMPLETE'), core.outcome
    assert b.state == 'dock'
    assert ports.world_docks['emezon'].contains(b.x, b.y)
    assert not any('CONFIRM_LOGO' in m or 'reads' in m for m in ports.logs)
