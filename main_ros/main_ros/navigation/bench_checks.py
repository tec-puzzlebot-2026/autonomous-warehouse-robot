"""Bench checks of the wheels and encoders (Step 2 of the odometry guide).

    ros2 run main_ros bench_checks revs --revs 10        # wheels in the air, turned by hand
    ros2 run main_ros bench_checks push --distance-mm 2000   # robot pushed along a guide
    python3 -m main_ros.navigation.bench_checks caliper caliper.csv   # offline
    python3 -m main_ros.navigation.bench_checks summary              # offline, bench.csv

revs   : integrates /VelocityEncR and /VelocityEncL between two Enter presses. Turn a wheel
         exactly N revolutions by hand; the integrated angle should be N·2π. A different
         scale per wheel means an encoder/gear-ratio constant error in the firmware.
push   : the robot is pushed by hand, motors idle, along a straight guide for a measured
         distance D. Each wheel rolls freely, so its effective radius under load is
         r_i = D / φ_i. This is the most direct measurement of r_R and r_L.
caliper: per-wheel mean diameter from caliper readings (unloaded geometric radius).
summary: mean ± standard error of every revs/push trial stored in bench.csv.
Results are appended to <calib>/motion/bench/bench.csv.
"""

import argparse
import csv
import math
import sys
import threading
import time

import numpy as np

from main_ros.navigation.motion_config import expand, load_config, load_motion_model, motion_dir

BENCH_COLUMNS = ['time', 'test', 'trial', 'expected', 'phi_R_rad', 'phi_L_rad', 'n_R', 'n_L',
                 'note']


def bench_csv(out=None):
    return (expand(out) if out else motion_dir() / 'bench') / 'bench.csv'


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with open(str(path), 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=BENCH_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


class AngleIntegrator:
    """phi += omega_prev * dt for every message of one wheel (gaps > 0.5 s are skipped)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.phi, self.t, self.w, self.n = 0.0, None, None, 0

    def add(self, t, w):
        with self.lock:
            if self.t is not None:
                dt = t - self.t
                if 0.0 < dt <= 0.5:
                    self.phi += self.w * dt
            self.t, self.w = t, w
            self.n += 1

    def read(self):
        with self.lock:
            return self.phi, self.n


def ros_session(cfg):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import Float32

    rc = cfg['robot']
    sR, sL = float(rc.get('enc_right_sign', 1.0)), float(rc.get('enc_left_sign', 1.0))
    iR, iL = AngleIntegrator(), AngleIntegrator()
    rclpy.init()
    node = Node('bench_checks')

    def now():
        return node.get_clock().now().nanoseconds * 1e-9
    node.create_subscription(Float32, rc.get('enc_right_topic', '/VelocityEncR'),
                             lambda m: iR.add(now(), sR * float(m.data)), qos_profile_sensor_data)
    node.create_subscription(Float32, rc.get('enc_left_topic', '/VelocityEncL'),
                             lambda m: iL.add(now(), sL * float(m.data)), qos_profile_sensor_data)
    th = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    th.start()
    t_end = time.monotonic() + 5.0
    while time.monotonic() < t_end and (iR.read()[1] == 0 or iL.read()[1] == 0):
        time.sleep(0.05)
    if iR.read()[1] == 0 or iL.read()[1] == 0:
        sys.exit('No encoder messages. Is the micro-ROS agent running? (ros2 topic hz %s)'
                 % rc.get('enc_right_topic', '/VelocityEncR'))
    cmd_topic = rc.get('cmd_vel_topic', '/cmd_vel')
    n_pub = node.count_publishers(cmd_topic)
    if n_pub:
        print('NOTE: %d node(s) publish on %s. For the push test nothing may command the '
              'motors; stop the relay/teleop first.' % (n_pub, cmd_topic))
    return rclpy, node, iR, iL


def trial(iR, iL, prompt_start, prompt_stop):
    input(prompt_start)
    iR.reset()
    iL.reset()
    input(prompt_stop)
    time.sleep(0.2)                      # let the last messages arrive
    (pR, nR), (pL, nL) = iR.read(), iL.read()
    return pR, pL, nR, nL


def cmd_revs(a, cfg):
    rclpy, node, iR, iL = ros_session(cfg)
    path = bench_csv(a.out)
    try:
        k = 0
        while True:
            k += 1
            pR, pL, nR, nL = trial(
                iR, iL, '\n[%d] Mark the tyres, press Enter, then turn the wheel(s) exactly %g '
                'revolutions (Ctrl+C to finish) ' % (k, a.revs), '    ... press Enter when done ')
            exp = 2 * math.pi * a.revs
            for name, p in (('R', pR), ('L', pL)):
                if abs(p) > 0.5:
                    print('    %s: %.3f rad = %.4f rev -> scale %.4f (%+.2f %%)' % (
                        name, p, p / (2 * math.pi), abs(p) / exp, 100 * (abs(p) / exp - 1)))
            append(path, {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'test': 'revs', 'trial': k,
                          'expected': a.revs, 'phi_R_rad': '%.5f' % pR, 'phi_L_rad': '%.5f' % pL,
                          'n_R': nR, 'n_L': nL, 'note': a.note})
    except (KeyboardInterrupt, EOFError):
        print('\nSaved to %s' % path)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def cmd_push(a, cfg):
    rclpy, node, iR, iL = ros_session(cfg)
    model, _ = load_motion_model(cfg['robot'])
    path = bench_csv(a.out)
    try:
        k = 0
        while True:
            k += 1
            pR, pL, nR, nL = trial(
                iR, iL, '\n[%d] Rear pointer on the START mark, robot against the guide. Press '
                'Enter, push slowly (~0.1 m/s) to the END mark (Ctrl+C to finish) ' % k,
                '    ... press Enter when the pointer is on the end mark ')
            d = a.distance_mm
            if not d:
                d = float(input('    measured distance travelled [mm]: '))
            D = d / 1000.0
            rR, rL = D / max(abs(pR), 1e-9), D / max(abs(pL), 1e-9)
            dth = math.degrees((model.r * (abs(pR) - abs(pL))) / model.L)
            print('    r_R = %.5f m, r_L = %.5f m, r_R/r_L = %.5f; odometry with the current '
                  'mean radius would say a heading change of %+.2f deg on this straight line' % (
                      rR, rL, rR / rL, dth))
            append(path, {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'test': 'push', 'trial': k,
                          'expected': d, 'phi_R_rad': '%.5f' % pR, 'phi_L_rad': '%.5f' % pL,
                          'n_R': nR, 'n_L': nL, 'note': a.note})
    except (KeyboardInterrupt, EOFError):
        print('\nSaved to %s' % path)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def mean_se(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else
                             float('nan'))


def cmd_caliper(a, cfg):
    """caliper.csv: wheel,angle_deg,D_mm   (wheel = R or L)."""
    rows = {}
    with open(str(expand(a.file)), newline='') as f:
        for r in csv.DictReader(f):
            rows.setdefault(r['wheel'].strip().upper(), []).append(float(r['D_mm']))
    print('| wheel | n | mean D mm | ± SE mm | radius m | spread mm |')
    print('|---|---|---|---|---|---|')
    res = {}
    for w in sorted(rows):
        m, se = mean_se(rows[w])
        res[w] = m / 2000.0
        print('| %s | %d | %.3f | %.3f | %.5f | %.2f |' % (
            w, len(rows[w]), m, se, m / 2000.0, np.ptp(rows[w])))
    if 'R' in res and 'L' in res:
        print('\nGeometric r_R - r_L = %+.3f mm (r_R/r_L = %.5f). Rolling radius under load is '
              'smaller; use the push test for the values that go into the model.' % (
                  1000 * (res['R'] - res['L']), res['R'] / res['L']))


def cmd_summary(a, cfg):
    path = bench_csv(a.out)
    rows = list(csv.DictReader(open(str(path), newline='')))
    revs = [r for r in rows if r['test'] == 'revs']
    push = [r for r in rows if r['test'] == 'push']
    if revs:
        print('Revolution test (scale = integrated / expected):')
        for key in ('phi_R_rad', 'phi_L_rad'):
            sc = [abs(float(r[key])) / (2 * math.pi * float(r['expected'])) for r in revs
                  if abs(float(r[key])) > 0.5]
            if sc:
                m, se = mean_se(sc)
                print('  %s: %.4f ± %.4f (n=%d) -> %+.2f %%' % (
                    key[4], m, se, len(sc), 100 * (m - 1)))
    if push:
        rR = [float(r['expected']) / 1000 / abs(float(r['phi_R_rad'])) for r in push]
        rL = [float(r['expected']) / 1000 / abs(float(r['phi_L_rad'])) for r in push]
        (mR, sR), (mL, sL) = mean_se(rR), mean_se(rL)
        ratio = [x / y for x, y in zip(rR, rL)]
        mq, sq = mean_se(ratio)
        print('Push test (n=%d): r_R = %.5f ± %.5f m, r_L = %.5f ± %.5f m, r_R/r_L = %.5f ± %.5f'
              % (len(push), mR, sR, mL, sL, mq, sq))
        print('Starting values for Step 4:  wheel_radius_right: %.5f  wheel_radius_left: %.5f'
              % (mR, mL))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['revs', 'push', 'caliper', 'summary'])
    p.add_argument('file', nargs='?', help='caliper.csv for "caliper"')
    p.add_argument('--revs', type=float, default=10.0)
    p.add_argument('--distance-mm', type=float, default=None)
    p.add_argument('--config', default=None)
    p.add_argument('--out', default=None, help='directory for bench.csv')
    p.add_argument('--note', default='')
    argv = sys.argv[1:] if argv is None else argv
    if '--ros-args' in argv:
        argv = argv[:argv.index('--ros-args')]
    a = p.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except (OSError, TypeError, AttributeError):
        cfg = {'robot': {}}
    {'revs': cmd_revs, 'push': cmd_push, 'caliper': cmd_caliper,
     'summary': cmd_summary}[a.cmd](a, cfg)


if __name__ == '__main__':
    main()