"""fixed_logos (restock.yaml): logos placed by hand on the map, so restocking always
knows every company's dock, whatever stage 2 saw (or saved wrongly).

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
from test_restock_core import SimPorts, make_folder  # noqa: E402


def loaded(tmp_path, fixed, drop_dock=None, swap=False):
    folder, docks = make_folder(tmp_path, drop_dock=drop_dock)
    if swap:                                  # stage 2 named the emezon opening walnut
        d = docks['emezon'].to_dict()
        d['company'] = 'walnut'
        saved = [x.to_dict() for c, x in docks.items() if c not in ('walnut', 'emezon')]
        MS.write_yaml(os.path.join(folder, MS.DOCKS), {'docks': saved + [d]})
    ports = SimPorts(folder, [])
    s = rc.RestockSettings(approach_mode='sendero', survey=False, fixed_logos=fixed)
    core = rc.RestockCore(ports, s, 'full')
    core.start()
    for _ in range(5):
        core.tick()
        ports.t += 0.1
    return core, ports, docks


def logo(company):
    x, y = RW.logo_positions(with_view=False)[company]
    return [x, y]


def test_a_dock_stage_2_missed_is_known_from_its_fixed_logo(tmp_path):
    core, ports, _ = loaded(tmp_path, {'emezon': logo('emezon')}, drop_dock='emezon')
    d = core.world.docks['emezon']
    x0, x1 = RW.DOCKS['emezon']
    assert abs(d.entrance[0] - 0.5 * (x0 + x1)) < 0.06
    assert not any('NO dock' in m for m in ports.logs)
    saved = MS.read_yaml(os.path.join(core.folder, MS.DOCKS))['docks']
    assert 'emezon' in [x['company'] for x in saved]


def test_a_fixed_logo_wins_over_a_wrong_saved_dock(tmp_path):
    fixed = {c: logo(c) for c in ('soriene', 'emezon', 'walnut')}
    core, _ports, docks = loaded(tmp_path, fixed, swap=True)
    for c in fixed:
        assert abs(core.world.docks[c].entrance[0] - docks[c].entrance[0]) < 0.06


def test_a_fixed_logo_with_no_opening_by_it_changes_nothing(tmp_path):
    core, ports, docks = loaded(tmp_path, {'walnut': [4.5, 0.3]})
    assert abs(core.world.docks['walnut'].entrance[0] - docks['walnut'].entrance[0]) < 0.06
    assert any('fixed_logos: no dock opening' in m for m in ports.logs)
