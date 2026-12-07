"""The 2 GB Jetson kept light (run of 2026-12-07: RAM full, 1 GB in swap, four cores at
100 %): no `ros2 run` / `ros2 launch` process left next to a script, the debugging
scripts only with debug:=true, forklift_home a oneshot that exits, and a look whose
measurement outlasted pose_max_age still places the face line."""
# Author: Raymundo Gomez

import math
import os
import stat
import sys
from pathlib import Path

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from main_ros.control import mission_core as mc  # noqa: E402
from main_ros.control.direct_exec import direct_command, find_executable, run_argv  # noqa: E402
from main_ros.utils import direct_nodes as DN  # noqa: E402

import test_mission_core as TMC  # noqa: E402
import test_wheel_odometry_calibrated as TWO  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / 'config'


def _prefix(tmp_path, pkg, exe):
    d = tmp_path / 'install' / pkg / 'lib' / pkg
    d.mkdir(parents=True)
    f = d / exe
    f.write_text('#!/bin/sh\n')
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return str(tmp_path / 'install' / pkg), str(f)


# ── no ros2 run wrapper ────────────────────────────────────────────────────
def test_ros2_run_becomes_the_executable_itself(tmp_path):
    prefix, exe = _prefix(tmp_path, 'main_ros', 'qr_reader')
    env = {'AMENT_PREFIX_PATH': os.pathsep.join(['/nope', prefix])}
    assert find_executable('main_ros', 'qr_reader', env) == exe
    cmd = 'ros2 run main_ros qr_reader --ros-args -p image_topic:=/camera/image_raw'
    assert direct_command(cmd, env) == f'exec {exe} --ros-args -p image_topic:=/camera/image_raw'
    # not found, a launch, or a shell pipeline: unchanged / no exec
    assert direct_command('ros2 run main_ros nothing -x', env) == 'ros2 run main_ros nothing -x'
    assert direct_command('ros2 launch main_ros a.launch.py', env).startswith('ros2 launch')
    piped = direct_command('ros2 run main_ros qr_reader | tee x', env)
    assert piped == f'{exe} | tee x'
    assert run_argv('main_ros', 'qr_reader', ['-a'], env) == [exe, '-a']
    assert run_argv('main_ros', 'other', ['-a'], env) == ['ros2', 'run', 'main_ros', 'other', '-a']


def test_the_old_stale_patterns_still_match_the_direct_commands():
    import re
    cfg = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))
    pats = [re.compile(p) for p in cfg['stale_process_patterns']]
    for line in ('/usr/bin/python3 /ws/install/main_ros/lib/main_ros/forklift_home --attempts 3',
                 '/ws/install/main_ros_cpp/lib/main_ros_cpp/csi_camera --ros-args',
                 '/usr/bin/python3 /ws/install/main_ros/lib/main_ros/camera_direct --framerate 10',
                 '/opt/ros/humble/lib/robot_state_publisher/robot_state_publisher --ros-args'):
        assert any(p.search(line) for p in pats), line


# ── debugging scripts off on the robot ─────────────────────────────────────
def _names(mode, **ph):
    pm = TWO._import('main_ros.control.program_manager')
    o = object.__new__(pm.ProgramManager)
    o.cfg = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))
    o.mode = mode
    o.placeholders = dict(o.cfg['modes'][mode].get('placeholders') or {})
    o.placeholders.update(ph)
    o.placeholders.update(mode=mode, config_dir='', use_sim_time='false', maps_dir='',
                          mission_dir='', slam_args='', models_dir='', log_dir='')
    return {s.name: s for s in o._load_steps()}


def test_debug_scripts_only_with_debug_on_the_real_robot():
    real = _names('real')
    assert 'forklift_diag' not in real
    assert {'camera', 'vision_gpu', 'vision_overlay', 'qr_reader', 'forklift_controller',
            'forklift_operate', 'forklift_home', 'forklift_support_case', 'forklift'} <= set(real)
    assert 'forklift_diag' in _names('real', debug_tools='on')
    assert 'vision_overlay' in _names('sim')


def test_the_overlay_stays_on_but_slower_on_the_real_robot():
    cfg = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))
    assert float(cfg['modes']['real']['placeholders']['overlay_rate_hz']) == 5.0
    assert float(cfg['modes']['sim']['placeholders']['overlay_rate_hz']) == 15.0
    assert '{overlay_rate_hz}' in _names('real')['vision_overlay'].cmd


def test_no_launch_process_and_slower_camera_and_qr_on_the_real_robot():
    real = _names('real')
    cam = real['camera'].cmd
    assert cam.startswith('ros2 run main_ros camera_direct') and '{camera_fps}' in cam
    assert '--on-demand' in real['forklift_support_case'].cmd
    assert 'robot_description_direct' in real['robot_description'].cmd
    cfg = yaml.safe_load(open(CONFIG / 'program_manager.yaml'))
    real_cfg = cfg['modes']['real']
    assert 'max_rate_hz:=2.0' in real_cfg['placeholders']['qr_args']
    top = next(c for c in real_cfg['perf_capture'] if c['name'] == 'perf_top')
    assert top.get('debug_only') is True
    home = real['forklift_home']
    assert home.oneshot and home.ready == []


def test_direct_nodes_give_the_launch_files_arguments():
    class A:
        width, height, framerate, flip_method, threads = 640, 480, 10, 0, 2
        jpeg_quality, compressed_rate_hz = 60, 15.0
    argv = DN.camera_argv(A, '/tmp/t.bin')
    assert '__node:=camera_node' in argv and '__ns:=/camera' in argv
    assert 'framerate:=10' in argv and 'tables_file:=/tmp/t.bin' in argv
    urdf = '<?xml version="1.0"?>\n<robot name="p">\n  <link name="base_link"/>\n</robot>\n'
    params = yaml.safe_load(yaml.safe_dump(DN.description_params(urdf, False)))
    assert params['/**']['ros__parameters'] == {'robot_description': urdf,
                                                'use_sim_time': False}


# ── forklift_home: a oneshot step ──────────────────────────────────────────
class OneshotPorts(TMC.FakePorts):
    """'home' exits after 2 s with exit_after's code."""

    def __init__(self, code):
        super().__init__()
        self.code = code
        self.codes = {}

    def _tick_exits(self):
        t0 = self.running.get('home')
        if t0 is not None and self.t - t0 >= 2.0:
            del self.running['home']
            self.codes['home'] = self.code

    def alive(self, step):
        self._tick_exits()
        return super().alive(step)

    def exit_code(self, step):
        self._tick_exits()
        if step.name in self.running:
            return None
        return self.codes.get(step.name, 1)

    def ready(self, step):
        return step.name != 'home' and super().ready(step)


STEPS = [s for s in TMC.STEPS if s.stage == 'core'] + [
    mc.Step('home', 'ros2 run main_ros forklift_home', [], 10.0, oneshot=True)]


def test_a_oneshot_that_exits_0_is_ready_and_no_crash():
    p = OneshotPorts(0)
    core = mc.MissionCore(STEPS, p)
    assert core.command('S')[0]
    TMC.run(core, p, 12)
    assert core.state == mc.READY, core.detail
    assert 'home' not in p.running and core.finished(STEPS[-1])
    n = len(p.launched)
    TMC.run(core, p, 5)                       # not restarted, not a crash
    assert core.state == mc.READY and len(p.launched) == n
    assert not any('home stopped' in e for e in p.logs)


def test_a_oneshot_that_fails_stops_the_bringup():
    p = OneshotPorts(1)
    core = mc.MissionCore(STEPS, p)
    assert core.command('S')[0]
    TMC.run(core, p, 12)
    assert core.state != mc.READY
    assert 'home exited during start-up (code 1)' in core.detail or \
        any('home exited during start-up (code 1)' in x for x in p.logs + [core.detail])


# ── the look's measurement took longer than pose_max_age ───────────────────
def _look_core(odom_after):
    import test_restock_real_run3 as R3
    c = R3.bare_core()
    state = {'odom': (0.0, 0.0, 0.0)}
    c.p.odom_pose = lambda: state['odom']
    c.p.slam_pose = lambda: state['odom']
    c.ph = {'look_until': 0.0, 'stage': 'far', 'extended': False}
    c.dock = {}

    def measure(stage):
        state['odom'] = odom_after            # the measurement outlasted pose_max_age
        return {'text': 'look', 'line': (1.0, 0.0, math.pi), 'line_map': None,
                'spread': 0.0}
    c._measure = measure
    decided = []
    c._dock_decide = lambda stage: decided.append((stage, c._odom()))
    return c, state, decided


def test_a_slow_measurement_waits_for_fresh_odometry_then_decides():
    c, state, decided = _look_core(None)
    c._tick_BOX_LOOK(1.0)
    assert decided == [] and c.dock['line'] == (1.0, 0.0, math.pi)   # not decided on None
    c._tick_BOX_LOOK(1.1)
    assert decided == []
    state['odom'] = (0.0, 0.0, 0.0)                                   # callbacks caught up
    c._tick_BOX_LOOK(1.2)
    assert decided == [('far', (0.0, 0.0, 0.0))]


def test_no_odometry_for_pose_wait_s_hands_over_to_look_again():
    c, state, decided = _look_core(None)
    c._tick_BOX_LOOK(1.0)
    c._tick_BOX_LOOK(1.0 + c.s.pose_wait_s)
    assert decided == [('far', None)]          # _dock_decide then looks again (run3 test)


def test_a_fast_measurement_decides_right_away():
    c, state, decided = _look_core((0.0, 0.0, 0.0))
    c._tick_BOX_LOOK(1.0)
    assert decided == [('far', (0.0, 0.0, 0.0))]


# ── a NEEDS_ODOM phase entered while the odometry is stale (run of 2026-12-07) ──
def _phase_core(odom):
    from main_ros.restock import restock_core as RC
    import test_restock_real_run3 as R3
    c = R3.bare_core()
    state = {'odom': odom}
    c.p.odom_pose = lambda: state['odom']
    c.p.slam_pose = lambda: state['odom']
    c.p.now = lambda: state.get('t', 0.0)
    c.phase, c.wait = 'BOX_LOOK', None
    c.paused = c.error = c.done = False
    entered, looks = [], []
    c._enter_BOX_ROLL = lambda a_goal, then='pick': entered.append((a_goal, c._odom()))
    c._enter_BOX_LOOK = lambda stage='far', extended=False: looks.append(stage)
    c._crosscheck = c._watch_drop_zone = c._show_zones = lambda *a, **k: None
    return RC, c, state, entered, looks


def test_box_roll_waits_for_fresh_odometry_instead_of_crashing():
    RC, c, state, entered, looks = _phase_core(None)
    c._goto('BOX_ROLL', a_goal=0.30)              # was: TypeError on None
    assert entered == [] and c.phase == 'BOX_ROLL'
    state['t'] = 1.0
    c.tick()
    assert entered == []
    state['odom'] = (0.0, 0.0, 0.0)               # the callbacks caught up
    state['t'] = 1.5
    c.tick()
    assert entered == [(0.30, (0.0, 0.0, 0.0))]


def test_box_roll_without_odometry_for_pose_wait_s_looks_again():
    RC, c, state, entered, looks = _phase_core(None)
    c._goto('BOX_ROLL', a_goal=0.30)
    state['t'] = c.s.pose_wait_s + 0.1
    c.tick()
    assert entered == [] and c.phase == 'BOX_LOOK' and looks == ['near']
    assert any('no fresh odometry for BOX_ROLL' in e for e in c.events)


# ── stuck going into the trailer (run of 2026-12-07: a back wheel caught) ──
def _dock_core(start, now):
    import test_restock_real_run3 as R3
    from types import SimpleNamespace
    c = R3.bare_core()
    poses = {'odom': now}
    c.p.odom_pose = lambda: poses['odom']
    c.p.send_velocity = lambda v, w: None
    drives = []
    c.p.drive_straight = lambda d, **k: drives.append(d) or 'handle'
    c.ph = {'start': start}
    c.box = SimpleNamespace(id='box_01')
    went, held, awaited = [], [], []
    c._goto = lambda phase, **kw: went.append((phase, kw))
    c._hold_error = lambda why, phase, **kw: held.append((why, phase))
    c._await = lambda h, t, ok, fail, what, nav=False: awaited.append((ok, fail, what))
    return c, went, held, awaited, drives


def test_stuck_far_enough_in_the_trailer_sets_the_box_down_there():
    c, went, held, awaited, drives = _dock_core((0.0, 0.0, 0.0), (0.0, -0.40, 0.0))
    c._dock_in_failed('into the trailer: timed out', 'soriene', 0.55, 0)
    assert went and went[0][0] == 'SET_DOWN'
    assert abs(went[0][1]['dist'] - 0.40) < 1e-9 and went[0][1]['dock'] == 'soriene'
    assert not held


def test_stuck_near_the_entrance_backs_out_before_waiting():
    c, went, held, awaited, drives = _dock_core((0.0, 0.0, 0.0), (0.10, 0.0, 0.0))
    c._dock_in_failed('into the trailer: timed out', 'soriene', 0.55, 0)
    assert not went and drives == [-0.10] and awaited[0][2] == 'out of the trailer'
    awaited[0][0]()                                   # backed out: now wait (DELIVER_GO)
    assert held and held[0][1] == 'DELIVER_GO'


def test_a_lift_fault_stops_the_pick_retries_for_the_operator():
    c, went, held, awaited, drives = _dock_core(None, None)
    c._pick_failed('box_01 PickBox: lift FAULT: Falla FPGA: encoder=-1438')
    assert held and 'FAULT' in held[0][0] and held[0][1] == 'BOX_LOOK' and not awaited


def test_overlay_on_by_default_and_off_with_overlay_false():
    assert 'vision_overlay' in _names('real') and 'vision_overlay' in _names('sim')
    assert 'vision_overlay' not in _names('real', overlay='off')


# ── forks always down before a pick and after a box task (run of 2026-12-07) ──
def _forks_core(height):
    c, went, held, awaited, drives = _dock_core(None, None)
    c.p.lift_height = height
    downs = []
    c.p.set_down = lambda box_id, where: downs.append(where) or 'handle'
    c.phase = 'PICK'
    return c, went, held, awaited, downs


def test_raised_forks_are_lowered_before_the_pick():
    c, went, held, awaited, downs = _forks_core(48.0)
    started = []
    c._start_pick = lambda: started.append(True)
    c.ph = {}
    c._enter_PICK()
    assert downs == ['forks_down'] and not started
    awaited[0][0]()                                   # lowered: now the pick
    assert started == [True]
    c2, _, _, _, downs2 = _forks_core(0.4)            # already down: straight to the pick
    started2 = []
    c2._start_pick = lambda: started2.append(True)
    c2.ph = {}
    c2._enter_PICK()
    assert downs2 == [] and started2 == [True]


def test_a_failed_box_task_lowers_the_forks_before_the_next_box():
    c, went, held, awaited, downs = _forks_core(52.0)
    c.box.status, c.box.notes = 'seen', []
    c.log = None
    c._vision = lambda *a: None
    c._box_end('failed', 'PickBox failed 2 times')
    assert downs == ['forks_down'] and not went
    awaited[0][0]()
    assert went == [('RESUME_GO', {})]


def test_the_qr_reader_stays_off_once_the_company_is_known():
    c, *_ = _dock_core(None, None)
    c.box.company = None
    assert c._qr_if_needed() == ('qr',)
    c.box.company = 'walnut'
    assert c._qr_if_needed() == ()
