"""The real dock wall (2026-12-06): three trailers side by side, D4 / D3 / D2, a logo on
each thin post to the LEFT of its trailer (soriene, emezon, walnut), D1 closed. Each
logo sits on a post whose long sides the map shows as walls: the search from a single
logo took the post for the wall and found no opening for emezon and walnut. The wall's
direction now comes from the row of logos."""
# Author: Raymundo Gomez

import math
import os

import yaml

from main_ros.restock.docks import find_docks, logo_row_normal
from main_ros.restock.grid import OccupancyMap

HERE = os.path.join(os.path.dirname(__file__), 'fixtures', 'dock_wall_20261206')


def load():
    grid = OccupancyMap.from_files(os.path.join(HERE, 'map.yaml'))
    with open(os.path.join(HERE, 'logos.yaml')) as f:
        logos = {lg['id']: (lg['x'], lg['y'], lg['yaw']) for lg in yaml.safe_load(f)['logos']}
    return grid, logos


def test_the_wall_faces_the_arena():
    _, logos = load()
    assert abs(math.degrees(logo_row_normal(logos)) - 90.0) < 1e-6


def test_each_logo_gets_the_trailer_on_its_right():
    grid, logos = load()
    docks = find_docks(grid, logos)
    assert set(docks) == {'soriene', 'emezon', 'walnut'}
    # trailers on the map (x of their openings): D2 1.45-1.80, D3 1.90-2.30, D4 2.45-2.85
    for company, (lo, hi) in {'walnut': (1.45, 1.80), 'emezon': (1.90, 2.30),
                              'soriene': (2.45, 2.85)}.items():
        d = docks[company]
        assert lo < d.entrance[0] < hi, (company, d.entrance)
        assert abs(d.entrance[2] + math.pi / 2) < 1e-6        # facing into the trailer
        assert d.entrance[0] < logos[company][0]               # right of its logo


def test_a_single_logo_or_a_scatter_gives_no_row():
    assert logo_row_normal({'walnut': (1.8, -0.9, 2.5)}) is None
    assert logo_row_normal({'a': (0.0, 0.0, 1.0), 'b': (1.0, 1.0, 1.0),
                            'c': (2.0, -0.5, 1.0)}) is None
