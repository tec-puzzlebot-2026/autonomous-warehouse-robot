"""Motion tests to measure noise for the prediction model.

Speed sweep(encoder noise vs. commanded speed):
    ros2 run main_ros motion_noise_test sweep
    ros2 run main_ros motion_noise_test sweep --only turn       # only in-place rotations
Validation against a tape measure (consistency of Q and calibration of r and L):
    ros2 run main_ros motion_noise_test straight --distance 1.0 --speed 0.15
    ros2 run main_ros motion_noise_test straight --distance 1.0 --speed -0.15     # backwards
    ros2 run main_ros motion_noise_test turn --angle 360 --speed 1.0              # CCW
    ros2 run main_ros motion_noise_test turn --angle 90 --speed -1.0              # CW
    ros2 run main_ros motion_noise_test square --side 1.0 --dir ccw
Motion profile (default off = old step command): --accel 0.3 --crawl 0.06 for straights,
--ang-accel 2.0 --ang-crawl 0.6 for turns. Each run starts from --crawl, ramps up at
--accel, and ramps down to --crawl before the target, so it never commands a wheel speed
below the stiction threshold and does not stop abruptly.
--out DIR keeps a calibration campaign (runs.csv + runs/) separate from older data.

Publishes to /cmd_vel (geometry_msgs/Twist) and records /cmd_vel and the encoder data
(/VelocityEncR, /VelocityEncL; std_msgs/Float32 in rad/s) to a CSV file located in
<calib_dir>/motion/. 

You can also record a rosbag while the test is running:
    ros2 bag record -o sweep_01/cmd_vel/VelocityEncR/VelocityEncL

Safety: Pressing Ctrl+C stops the robot (by pubishing a zero-velocity command multiple times).
For straight-line segments, the robot moves out and back (+v followed by -v) so that it returns to
its strarting point; the duration of each segment is at most max_distance/|v|.
"""
import argparse
import csv
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32

from main_ros.navigation.motion_model import wrap
from main_ros.navigation.motion_config import (RUNS_COLUMNS, expand, load_config,
                                               load_motion_model, motion_dir)


class OdomIntegrator:
    """Dead reckoning updated on every encoder message (same rule as dead_reckon:
    the interval uses the speed measured at its start; gaps <= 0 or > 0.5 s are skipped)."""

    def __init__(self, model):
        self.model = model
        self.s = [0.0, 0.0, 0.0]
        self.dist = 0.0         # signed, integrated
        self.turn = 0.0         # signed, unwrapped [rad]
        self.t = None
        self.w = None

    def update(self, t, wR, wL):
        if self.t is not None and self.w is not None:
            dt = t - self.t
            if 0.0 < dt <= 0.5:
                v, w = self.model.wheels_to_twist(*self.w)
                self.s[0] += dt * v * math.cos(self.s[2])
                self.s[1] += dt * v * math.sin(self.s[2])
                self.s[2] = wrap(self.s[2] + dt * w)
                self.dist += dt * v
                self.turn += dt * w
        self.t = t
        self.w = (wR, wL)

    def snapshot(self):
        return list(self.s), {'dist': self.dist, 'turn': self.turn}


def profile_speed(cruise, accel, crawl, elapsed, remaining):
    """Speed magnitude for a trapezoidal profile, or None when the target is reached.

    accel <= 0 reproduces the old behaviour (constant speed, then stop)."""
    if remaining <= 0.0:
        return None
    cruise = abs(cruise)
    if accel <= 0.0:
        return cruise
    crawl = min(abs(crawl), cruise)
    up = crawl + accel * elapsed
    down = math.sqrt(2.0 * accel * remaining)
    return max(min(cruise, up, down), crawl)

class Runner(Node):
    def __init__(self, robot_cfg):
        super().__init__('motion_noise_test')
        rc = robot_cfg
        self.sign_R = float(rc.get('enc_right_sign', 1.0))
        self.sign_L = float(rc.get('enc_left_sign', 1.0))
        self.cmd_topic = rc.get('cmd_vel_topic', '/cmd_vel')
        self.pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.create_subscription(Float32, rc.get('enc_right_topic', '/VelocityEncR'), self.on_R, qos_profile_sensor_data)
        self.create_subscription(Float32, rc.get('enc_left_topic', '/VelocityEncL'), self.on_L, qos_profile_sensor_data)
        self.rows = []
        self.last_R = self.last_L = None
        self.n_R = self.n_L = 0
        self.integ = None       # OdomIntegrator, fed from on_R

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_R(self, msg):
        self.last_R = self.sign_R * float(msg.data)
        self.n_R += 1
        t = self.now()
        self.rows.append((t, 'encR', self.last_R, ''))
        if self.integ is not None and self.last_L is not None:
            self.integ.update(t, self.last_R, self.last_L)

    def on_L(self, msg):
        self.last_L = self.sign_L * float(msg.data)
        self.n_L += 1
        t = self.now()
        self.rows.append((t, 'encL', self.last_L, ''))
        # Integrate on both topics so a stale value of the other wheel is never used for a
        # whole encoder period (that alone fakes ~0.5 deg of heading per acceleration).
        if self.integ is not None and self.last_R is not None:
            self.integ.update(t, self.last_R, self.last_L)

    def send(self, v, w):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.pub.publish(msg)
        self.rows.append((self.now(), 'cmd', float(v), float(w)))

    def hold(self, v, w, seconds, rate=20.0, stop_fn=None):
        """Publishes (v, w) at 'rate' Hz during 'seconds' or until stop_fn() is True."""
        end = time.monotonic() + seconds
        period = 1.0 / rate
        nxt = time.monotonic()
        while time.monotonic() < end and rclpy.ok():
            if time.monotonic() >= nxt:
                self.send(v, w)
                nxt += period
            rclpy.spin_once(self, timeout_sec=0.005)
            if stop_fn is not None and stop_fn():
                return True
        return False

    def stop(self, seconds=1.0):
        self.hold(0.0, 0.0, seconds)

    def check_other_publishers(self, force=False):
        """Abort if another node publishes on our command topic (two sources fight)."""
        end = time.monotonic() + 1.5                 # DDS discovery
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        n = self.count_publishers(self.cmd_topic) - 1  # minus ourselves
        if n > 0:
            msg = ('%d other node(s) publish on %s. The differential_drive relay publishes '
                   'zeros at 20 Hz on /cmd_vel, and teleop publishes on /cmd_vel_in; two '
                   'sources would fight over the robot.' % (n, self.cmd_topic))
            if not force:
                sys.exit(msg + ' Close them (or use --force if the other node is idle).')
            print('WARNING: ' + msg)

    def wait_encoders(self, timeout=5.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end and (self.n_R == 0 or self.n_L == 0):
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.n_R > 0 and self.n_L > 0
    
    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(path), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'topic', 'a', 'b'])
            w.writerows(self.rows)
        return path

LIMITS = {'v': None, 'w': None}     # puzzlebot.yaml  max_linear_speed / max_angular_speed

def wheel_limit_ok(model, v, w, max_wheel):
    """True if no wheel exceeds the limits of the differential_drive controller
    and (v, ω) do not exceed the robot's limits."""
    if LIMITS['v'] and abs(v) > LIMITS['v'] + 1e-9:
        return False
    if LIMITS['w'] and abs(w) > LIMITS['w'] + 1e-9:
        return False
    if not max_wheel:
        return True
    wR, wL = model.twist_to_wheels(v, w)
    return max(abs(wR), abs(wL)) <= max_wheel + 1e-9

def build_plan(test, only=None, model=None, max_wheel=None):
    """(description, v, w, seconds) list. Omit speeds that the controller would trim."""
    if model is not None and max_wheel:
        dropped = [x for x in test.get('straight_speeds', [])
                    if not wheel_limit_ok(model, x, 0.0, max_wheel)]
        dropped_w = [x for x in test.get('turn_speeds', [])
                        if not wheel_limit_ok(model, 0.0, x, max_wheel)]
        test = dict(test)
        test['straight_speeds'] = [x for x in test.get('straight_speeds', []) if x not in dropped]
        test['turn_speeds'] = [x for x in test.get('turn_speeds', []) if x not in dropped_w]
        if dropped or dropped_w:
            print('NOTICE: max_wheel_speed = %.2f rad/s -> wheel limit v = %.3f m/s, ω = %.2f rad/s '
                    '(plus max_linear/angular_speed). '
                    'Straight segments %s and turns %s are omitted. To measure them, raise the limits in '
                    'puzzlebot.yaml AND the relay (max_linear / max_angular) together.' % (
                        max_wheel, max_wheel * model.r, 2 * max_wheel * model.r / model.L,
                        dropped, dropped_w))
    seg_time = float(test.get('segment_time', 15.0))
    max_dist = float(test.get('max_distance', 1.5))
    repeats = int(test.get('repeats', 1))
    plan = []
    if only in (None, 'straight'):
        for v in test.get('straight_speeds', []):
            dur = min(seg_time, max_dist / max(abs(v), 1e-6))
            for _ in range(repeats):
                plan.append(('straight forward v=%.2f m/s' % v, v, 0.0, dur))
                plan.append(('straight turn v=%.2f m/s' % v, -v, 0.0, dur))
    if only in (None, 'turn'):
        for w in test.get('turn_speeds', []):
            for _ in range(repeats):
                plan.append(('counterclockwise turn w=%.2f rad/s' % w, 0.0, w, seg_time))
                plan.append(('clockwise turn w=%.2f rad/s' % w, 0.0, -w, seg_time))
    return plan

def run_sweep(node, test, only, confirm, model=None, max_wheel=None):
    plan = build_plan(test, only, model, max_wheel)
    if not plan:
        sys.exit('None of the speeds in the plan fit within max_wheel_speed; check puzzlebot.yaml.')
    pause = float(test.get('pause_time', 2.0))
    total = sum(p[3] + pause for p in plan)
    print('Sweep: %d sections, ~%.1f min. Let ~%.1f m free in front and back.' % (len(plan), total / 60.0, float(test.get('max_distance', 1.5))))
    for i, (desc, v, w, dur) in enumerate(plan):
        if confirm:
            input('[%d/%d] %s, %.1f s. Enter to start (Ctrl+C abort) ' % (i + 1, len(plan), desc, dur))
        else:
            print('[%d/%d] %s, %.1f s' % (i + 1, len(plan), desc, dur))
        node.hold(v, w, dur)
        node.stop(pause)

def drive_segment(node, integ, kind, target, speed, accel, crawl, rate=50.0):
    """Drive until the odometry reaches 'target'.

    straight: target = distance [m] from where the segment starts, sign of speed = direction.
    turn:     target = ABSOLUTE unwrapped odometry heading [rad]; sign of speed = direction.
    Returns True if reached before the timeout."""
    sgn = 1.0 if speed >= 0 else -1.0
    d0 = integ.dist
    if kind == 'straight':
        span = abs(target)
    else:
        span = abs(target - integ.turn)
    timeout = 3.0 * span / max(abs(speed), 1e-3) + 5.0
    t_start = time.monotonic()
    period = 1.0 / rate
    nxt = t_start
    while rclpy.ok() and time.monotonic() - t_start < timeout:
        if kind == 'straight':
            remaining = abs(target) - abs(integ.dist - d0)
        else:
            remaining = (target - integ.turn) * sgn
        mag = profile_speed(speed, accel, crawl, time.monotonic() - t_start, remaining)
        if mag is None:
            return True
        if time.monotonic() >= nxt:
            if kind == 'straight':
                node.send(sgn * mag, 0.0)
            else:
                node.send(0.0, sgn * mag)
            nxt += period
        rclpy.spin_once(node, timeout_sec=0.002)
    return False


def run_validation(node, model, kind, target, speed, accel=0.0, crawl=0.0):
    """Advance or turn until the odometry says 'target'; returns the odometry pose
    at the stop command. Integration continues during braking (it is in the CSV)."""
    integ = node.integ = OdomIntegrator(model)
    if kind == 'straight':
        reached = drive_segment(node, integ, 'straight', target, speed, accel, crawl)
    else:
        goal = math.copysign(math.radians(target), speed)
        reached = drive_segment(node, integ, 'turn', goal, speed, accel, crawl)
    s, state = integ.snapshot()
    node.stop(1.5)
    if not reached:
        print('WARNING: The objective couldn\'t be reached; revise the encoders and signs.')
    return s, state


def run_square(node, model, side, direction, v, w, accel, crawl, ang_accel, ang_crawl,
               pause=1.0):
    """UMBmark-style square: 4 x (straight 'side', turn 90 deg). Each turn ends at an
    absolute odometry heading k*90 deg, so a previous overshoot is compensated."""
    integ = node.integ = OdomIntegrator(model)
    sgn = 1.0 if direction == 'ccw' else -1.0
    reached = True
    for k in range(1, 5):
        print('  leg %d/4: straight %.2f m' % (k, side))
        reached &= drive_segment(node, integ, 'straight', side, abs(v), accel, crawl)
        node.stop(pause)
        print('  leg %d/4: turn to %+.0f deg' % (k, sgn * 90 * k))
        reached &= drive_segment(node, integ, 'turn', sgn * k * math.pi / 2, sgn * abs(w),
                                 ang_accel, ang_crawl)
        node.stop(pause)
    s, state = integ.snapshot()
    if not reached:
        print('WARNING: a leg timed out; check encoders and signs.')
    return s, state


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--ros-args' in argv:
        argv = argv[:argv.index('--ros-args')]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['sweep', 'straight', 'turn', 'square'])
    p.add_argument('--only', choices=['straight', 'turn'], default=None)
    p.add_argument('--yes', action='store_true', help='do not press Enter before each segment')
    p.add_argument('--distance', type=float, default=1.0, help='m (straight)')
    p.add_argument('--angle', type=float, default=360.0, help='degrees (turn)')
    p.add_argument('--speed', type=float, default=None, help='m/s or rad/s')
    p.add_argument('--config', default=None)
    p.add_argument('--note', default='')
    p.add_argument('--force', action='store_true', help='run even if another node publishes on the command topic')
    p.add_argument('--out', default=None, help='campaign directory (default <calib_dir>/motion)')
    p.add_argument('--side', type=float, default=1.0, help='m (square)')
    p.add_argument('--dir', choices=['ccw', 'cw'], default='ccw', help='square direction')
    p.add_argument('--turn-speed', type=float, default=None, help='rad/s for the square turns')
    p.add_argument('--accel', type=float, default=0.0, help='m/s^2 ramp for straights (0 = step)')
    p.add_argument('--crawl', type=float, default=0.06, help='m/s start/end speed of a ramp')
    p.add_argument('--ang-accel', type=float, default=0.0, help='rad/s^2 ramp for turns (0 = step)')
    p.add_argument('--ang-crawl', type=float, default=0.6, help='rad/s start/end speed of a ramp')
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    model, model_src = load_motion_model(cfg['robot'])
    print('Model: r_R = %.5f m, r_L = %.5f m, L = %.4f m (%s)' % (
        model.r_right, model.r_left, model.L, model_src))
    max_wheel = float(cfg['robot'].get('max_wheel_speed', 0.0) or 0.0)
    LIMITS['v'] = float(cfg['robot'].get('max_linear_speed', 0.0) or 0.0) or None
    LIMITS['w'] = float(cfg['robot'].get('max_angular_speed', 0.0) or 0.0) or None
    out_dir = expand(a.out) if a.out else motion_dir()
    stamp = time.strftime('%Y%m%d_%H%M%S')

    rclpy.init()
    node = Runner(cfg['robot'])
    try:
        node.check_other_publishers(a.force)
        if not node.wait_encoders():
            seen = sorted(n for n, _ in node.get_topic_names_and_types()
                          if n not in ('/parameter_events', '/rosout'))
            sys.exit('No data is being received from the encoders (%s, %s).\n'
                     'Topics visible from here: %s\n'
                     '  - empty list: the micro-ROS agent is not running or this machine cannot see it.\n'
                     '  - /cmd_vel listed but no encoder topic: this firmware uses other names;\n'
                     '    set enc_right_topic / enc_left_topic in puzzlebot.yaml.' % (
                         cfg['robot'].get('enc_right_topic'),
                         cfg['robot'].get('enc_left_topic'), seen or 'none'))
        if a.mode == 'sweep':
            run_sweep(node, cfg['test'], a.only, confirm=not a.yes, model=model,
                      max_wheel=max_wheel)
            path = node.save(out_dir / ('sweep_%s.csv' % stamp))
            print('\nSaved %s \nAnalyze with: ros2 run main_ros motion_noise_analysis' % path)
            return
        v_def = min(0.15, 0.8 * max_wheel * model.r) if max_wheel else 0.15
        w_def = min(1.0, 0.8 * 2 * max_wheel * model.r / model.L) if max_wheel else 1.0
        if a.speed is not None:
            speed = a.speed
        else:
            speed = w_def if a.mode == 'turn' else v_def
        w_sq = a.turn_speed if a.turn_speed is not None else w_def
        checks = {'straight': [(speed, 0.0)], 'turn': [(0.0, speed)],
                  'square': [(speed, 0.0), (0.0, w_sq)]}[a.mode]
        for v_chk, w_chk in checks:
            if not wheel_limit_ok(model, v_chk, w_chk, max_wheel):
                sys.exit('Speed (v=%.3f, w=%.3f) exceeds max_wheel_speed (%.2f rad/s) or the '
                         'robot limits in puzzlebot.yaml.' % (v_chk, w_chk, max_wheel))
        prof = 'accel=%g;crawl=%g;ang_accel=%g;ang_crawl=%g' % (
            a.accel, a.crawl, a.ang_accel, a.ang_crawl)
        input('Place the robot on the start patch, mark the start pointers L and R on the floor '
              '(or record the start pose), step back, and press Enter to start ')
        if a.mode == 'square':
            target = a.side
            s, st = run_square(node, model, a.side, a.dir, speed, w_sq, a.accel, a.crawl,
                               a.ang_accel, a.ang_crawl)
            run_type = 'square_' + a.dir
        else:
            target = a.distance if a.mode == 'straight' else a.angle
            acc, crw = (a.accel, a.crawl) if a.mode == 'straight' else (a.ang_accel, a.ang_crawl)
            s, st = run_validation(node, model, a.mode, target, speed, acc, crw)
            run_type = a.mode
        runs_csv = out_dir / 'runs.csv'
        try:
            with open(str(runs_csv), newline='') as f:
                n_run = sum(1 for _ in csv.DictReader(f))
        except FileNotFoundError:
            n_run = 0
        path = node.save(out_dir / 'runs' / ('run_%03d.csv' % n_run))
        new = not runs_csv.is_file()
        with open(str(runs_csv), 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=RUNS_COLUMNS)
            if new:
                w.writeheader()
            w.writerow({'run': n_run, 'type': run_type, 'target': target, 'speed': speed,
                        'csv': path.name, 'odom_x': '%.4f' % s[0], 'odom_y': '%.4f' % s[1],
                        'odom_theta_deg': '%.2f' % math.degrees(s[2]),
                        'odom_dist': '%.4f' % st['dist'],
                        'odom_turn_deg': '%.2f' % math.degrees(st['turn']),
                        'real_x': '', 'real_y': '', 'real_theta_deg': '',
                        'note': (a.note + ';' if a.note else '') + prof})
        print('\nRun %d: odometry x=%.3f m, y=%.3f m, θ=%.1f°' % (
            n_run, s[0], s[1], math.degrees(s[2])))
        print('Mark the end pointers F and B on the floor and enter both start and end points '
              'for run %d in measurements.csv (see two_point_pose).' % n_run)
    except KeyboardInterrupt:
        print('\nAborted.')
    finally:
        try:
            for _ in range(5):
                node.send(0.0, 0.0)
                time.sleep(0.02)
        except Exception:
            pass
        if a.mode == 'sweep' and node.rows and not (out_dir / ('sweep_%s.csv' % stamp)).exists():
            print('Partial data in %s' % node.save(out_dir / ('sweep_%s_partial.csv' % stamp)))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()