"""pick_sim.json against the simulated assets: the forks must enter the pallet pockets
with room on every side, or the tips stop at the box face (the full-mission stall of
December 5: tips 3 mm past the face, six pushes without moving).

Measured from the USD assets in simulation/assets/forklift (usd-core, collider
bounds in the robot's root frame, floor at z = 0, lift at 0):
  puzzlebot_forklift.usdc  forklift_fork_carriage_link/collisions/mesh_1, mesh_2:
                           tines x 0.1319..0.2319, |y| 0.020..0.030, z 0.000..0.010
  cargo.usdc               Colliders/patin_1..3 (runners): x 0..10, 55..65, 110..120 mm,
                           z 0..17 mm; travesano_1..5 (crossbars): z 17..20 mm
  rack_two_levels.usda     Shelf_0 top at 20 mm (the first level)
The sim lift reports the sum of both slide joints: the tine bottom sits at that height.
If one of those assets changes, measure it again and update the numbers here.
No ROS needed."""
# Author: Raymundo Gomez

from pathlib import Path

from test_pick_back_ir import _pick_back  # noqa: F401  (stubs ROS where it is missing)

from main_ros.manipulation.control_forklift.pick_geometry import PickConfig

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'forklift'

TINE_THICKNESS_MM = 10.0
TINE_BOTTOM_AT_ZERO_MM = 0.0
TINE_INNER_Y_MM, TINE_OUTER_Y_MM = 20.0, 30.0
SHELF_TOP_MM = 20.0
RUNNER_HEIGHT_MM = 17.0
CENTER_RUNNER_HALF_MM = 5.0             # patin_2: 55..65 mm of a 120 mm pallet
POCKET_OUTER_MM = 50.0                  # patin_1 / patin_3 inner faces from the center
BOX_SETTLE_MM = (0.0, 1.0)              # pallet bottom above the shelf (resting .. 1 mm gap)
MIN_ROOM_MM = 3.0


def sim():
    return PickConfig.load(CONFIG / 'pick_sim.json')


def test_the_sim_config_states_the_simulated_tine_thickness():
    assert sim().fork_thickness_mm == TINE_THICKNESS_MM


def test_the_insertion_height_leaves_room_above_and_below_the_tines():
    cfg = sim()
    goal = cfg.insert_height_mm(cfg.first_level_mm)
    bottom = goal + TINE_BOTTOM_AT_ZERO_MM
    top = bottom + TINE_THICKNESS_MM
    assert bottom - SHELF_TOP_MM >= MIN_ROOM_MM, (goal, bottom)
    for settle in BOX_SETTLE_MM:
        crossbar = SHELF_TOP_MM + settle + RUNNER_HEIGHT_MM
        assert crossbar - top >= MIN_ROOM_MM, (goal, top, crossbar)


def test_the_insertion_height_matches_the_measured_bench():
    # the teammate's bench (forklift_bench/config/pick.json: clearance 3, tip -0.6)
    # and the real robot (pick_real.json) both insert at 23.6 mm
    cfg = sim()
    assert abs(cfg.insert_height_mm(cfg.first_level_mm) - 23.6) < 1e-9
    real = PickConfig.load(CONFIG / 'pick_real.json')
    assert abs(real.insert_height_mm(real.first_level_mm) - 23.6) < 1e-9


def test_the_lateral_gate_keeps_the_tines_clear_of_the_runners():
    cfg = sim()
    gate_mm = 1000 * cfg.max_lateral_error_m
    assert TINE_INNER_Y_MM - gate_mm - CENTER_RUNNER_HALF_MM >= MIN_ROOM_MM
    assert POCKET_OUTER_MM - (TINE_OUTER_Y_MM + gate_mm) >= MIN_ROOM_MM
