"""wheel_odometry with Chris's motion model (motion_model.yaml): a radius per wheel,
the calibrated wheelbase, the pose covariance grown from the measured noise. And the
Program Manager runs exactly one odometry (odom_source: wheels | laser).
No ROS needed: the nodes are built without __init__."""
# Author: Raymundo Gomez

import importlib
import math
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_pick_back_ir import ROS, _Stubs  # noqa: E402

from main_ros.navigation.motion_config import motion_model_path  # noqa: E402
from main_ros.navigation.motion_model import MotionModel  # noqa: E402

CONFIG = pathlib.Path(__file__).resolve().parents[1] / 'config'


def _import(name):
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


def odometry(mm=None, r=0.05, L=0.17):
    wo = _import('main_ros.navigation.wheel_odometry')
    o = object.__new__(wo.WheelOdometry)
    o.x = o.y = o.theta = 0.0
    o.left_sign = o.right_sign = 1.0
    o.mm = mm
    o.r_right = mm.r_right if mm else r
    o.r_left = mm.r_left if mm else r
    o.separation = mm.L if mm else L
    o.P = np.zeros((3, 3))
    o.last_log_time = float('inf')
    o.published = []
    o.publish = lambda stamp, v, w: o.published.append((v, w))
    return o


def test_the_calibration_file_is_there_with_two_wheel_radii():
    mm = MotionModel.load(motion_model_path())
    assert 0.045 < mm.r_right < 0.06 and 0.045 < mm.r_left < 0.06
    assert 0.15 < mm.L < 0.20


def test_straight_driving_uses_each_wheels_radius_and_grows_the_covariance():
    mm = MotionModel(0.05, 0.17, wheel_radius_right=0.0515, wheel_radius_left=0.0505,
                     a_ss=4e-5, a_ts=7e-4, a_tt=3e-5)
    o = odometry(mm)
    for _ in range(100):                       # 1 s, both wheels at 10 rad/s
        o.integrate(0.1, 0.1, 0.01, None)
    # the right wheel is bigger: it goes further, the robot turns left
    assert o.theta > 0
    assert abs(o.x - 0.5 * (0.0515 + 0.0505) * 10) < 0.01
    assert abs(o.theta - (0.0515 - 0.0505) * 10 / 0.17) < 1e-3
    assert o.P[0, 0] > 0 and o.P[2, 2] > 0


def test_standing_still_does_not_grow_the_covariance():
    mm = MotionModel(0.05, 0.17, a_ss=4e-5, a_ts=7e-4, a_tt=3e-5)
    o = odometry(mm)
    for _ in range(50):
        o.integrate(0.0, 0.0, 0.01, None)
    assert np.allclose(o.P, 0.0)


def test_without_a_motion_model_it_is_the_plain_model():
    o = odometry(None, r=0.05, L=0.17)
    for _ in range(20):
        o.integrate(-0.1, 0.1, 0.01, None)    # turn in place, 0.2 s at 10 rad/s
    assert abs(o.theta - 2 * 0.05 * 10 * 0.2 / 0.17) < 1e-6 and abs(o.x) < 1e-9


def _steps(mode, odom_source=None, forklift=None, debug_tools=None):
    pm = _import('main_ros.control.program_manager')
    o = object.__new__(pm.ProgramManager)
    o.cfg = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))
    o.mode = mode
    o.placeholders = dict(o.cfg['modes'][mode].get('placeholders') or {})
    if odom_source:
        o.placeholders['odom_source'] = odom_source
    if forklift:
        o.placeholders['forklift'] = forklift
    if debug_tools:
        o.placeholders['debug_tools'] = debug_tools
    o.placeholders.update(mode=mode, config_dir='', use_sim_time='false', maps_dir='',
                          mission_dir='', slam_args='', models_dir='', log_dir='')
    return [s.name for s in o._load_steps()]


def test_the_real_robot_runs_the_wheels_by_default_and_rf2o_as_the_backup():
    names = _steps('real')
    assert 'wheel_odometry' in names and 'laser_odometry' not in names
    names = _steps('real', 'laser')
    assert 'laser_odometry' in names and 'wheel_odometry' not in names
    names = _steps('sim')
    assert 'wheel_odometry' in names and 'laser_odometry' not in names


def test_the_real_wheels_read_the_calibration():
    real = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))['modes']['real']
    args = real['placeholders']['odom_args']
    assert 'input:=encoders' in args and 'motion_model:=calibrated' in args
    assert 'wheel_radius' not in args


def test_covariance_is_published_from_P():
    mm = MotionModel(0.05, 0.17, a_ss=4e-5, a_ts=7e-4, a_tt=3e-5)
    o = odometry(mm)
    for _ in range(100):
        o.integrate(0.1, 0.1, 0.01, None)
    assert math.isfinite(o.P.sum())


def test_the_real_robot_starts_the_lift_and_the_bridge_with_the_real_pick_config():
    for names in (_steps('real'), _steps('real', forklift='real')):   # real is the default
        assert names.index('forklift_controller') < names.index('forklift_operate') \
            < names.index('forklift')
        assert names.index('forklift_support_case') < names.index('forklift')
        assert 'forklift_diag' not in names            # a debugging script: debug:=true
        assert names.index('forklift_operate') < names.index('forklift_home') \
            < names.index('forklift')
    assert 'sim_forklift' not in _steps('real') and 'sim_forklift' in _steps('sim')
    dbg = _steps('real', debug_tools='on')
    assert dbg.index('forklift_diag') < dbg.index('forklift_controller')
    real = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))['modes']['real']
    assert real['placeholders']['forklift'] == 'real'
    cmd = real['placeholders']['forklift_cmd']
    assert 'forklift_bridge' in cmd and 'pick_real_10cm_classical_trial.json' in cmd
    steps = {s['name']: s for s in yaml.safe_load(
        open(CONFIG / 'program_manager.yaml'))['steps']}
    assert 'forklift_operate_when_ready' in steps['forklift_operate']['cmd']


def test_forklift_nofork_skips_the_lift_scripts():
    # program_manager maps forklift:=nofork to placeholder before the steps load
    names = _steps('real', forklift='placeholder')
    assert 'forklift' in names
    assert not {'forklift_controller', 'forklift_operate', 'forklift_diag', 'forklift_home',
                'forklift_support_case'} & set(names)
    real = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))['modes']['real']
    cmd = real['placeholders']['forklift_placeholder_cmd']
    assert 'forklift_placeholder' in cmd and 'pick_duration_s:=2.0' in cmd


def test_the_real_pick_config_loads_and_drives_on_its_own_topic():
    from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
    real = PickConfig.load(CONFIG / 'forklift' / 'pick_real.json')
    sim = PickConfig.load(CONFIG / 'forklift' / 'pick_sim.json')
    assert real.carry_sensor == 'ir_cover'
    assert real.cmd_vel_topic not in ('/cmd_vel', '/cmd_vel_in')
    for k in ('fork_reach_m', 'fork_tip_height_at_zero_mm', 'ir1_forward_offset_m',
              'rear_overhang_m', 'first_level_mm', 'lift_max_height_mm'):
        assert getattr(real, k) == getattr(sim, k), k       # the same CAD
    assert 'camera_optical_frame' in real.static_transforms


def test_real_vision_thresholds_and_closest_box_only_on_the_real_robot():
    cfg = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))
    real = cfg['modes']['real']
    assert float(real['placeholders']['vision_conf']) == 0.80
    assert real['placeholders']['box_target_select'] == 'closest'
    assert real['restock_overrides'] == {'logo_min_conf': 0.80, 'min_far_conf': 0.80,
                                         'fixed_logos': {}, 'max_far_range': 1.5,
                                         'dock_extra_in_m': 0.20, 'dock_overflow': True,
                                         'dock_overflow_in_m': 0.10,
                                         'fallback_dock': 'walnut'}
    assert 'restock_overrides' not in cfg['modes']['sim']
    step = next(s for s in cfg['steps'] if s['name'] == 'vision_gpu')
    for key in ('logo_detector.conf={vision_conf}', 'box_far.min_conf={vision_conf}',
                'box_target.min_conf={vision_conf}', 'box_target.select={box_target_select}'):
        assert key in step['cmd']
    sim_near = next(s for s in cfg['steps'] if s['name'] == 'box_target')
    assert 'min_conf:=0.45' in sim_near['cmd']                  # the sim keeps its own


def test_closest_box_ignores_a_bigger_neighbour():
    from main_ros.vision.boxes.near_box import select_target
    ahead = {'box': [250, 200, 390, 400], 'conf': 0.9}
    side = {'box': [400, 180, 600, 410], 'conf': 0.9}         # bigger, off to the side
    cut = {'box': [0, 150, 120, 470], 'conf': 0.9}            # cut by the image edge
    assert select_target([ahead, side, cut], 60)['box'] == side['box']      # largest
    assert select_target([ahead, side, cut], 60, mode='closest')['box'] == ahead['box']
    # locked on: a slightly closer-looking neighbour does not steal it
    nb = {'box': [380, 205, 520, 412], 'conf': 0.9}
    assert select_target([ahead, nb], 60, prev_box=ahead['box'],
                         mode='closest')['box'] == ahead['box']
