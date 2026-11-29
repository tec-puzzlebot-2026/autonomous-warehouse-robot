"""Ground-truth robot poses from two floor marks, without a protractor (no ROS needed).

Two marks are the robot's own left (L) and right (R) wheel ground-contact points,
at left_mm and right_mm from the wheel axle centre (normally equal, half the
wheelbase). At the start and at the end of each run you dot the floor under both
wheels and measure the dots. Because L and R sit on the axle line (perpendicular
to the direction of travel, not fore-aft), heading is the direction R->L rotated
-90 degrees, and the axle centre lies on the R-L line, so

    theta = atan2(Ly - Ry, Lx - Rx) - 90 deg,   C = R + right/(left + right) * (L - R)

The end pose is expressed in the START frame of the same run, so the placement of
the robot at the start does not matter and constant mark offsets cancel out.

measurements.csv (long format, one row per measured dot per repetition, millimetres):

    run,phase,point,rep,x_mm,y_mm          # grid method: coordinates on the tape grid
    run,phase,point,rep,dA_mm,dB_mm        # or trilateration from reference marks A and B

    phase = start | end,   point = L | R,   rep = 1, 2, ... (independent re-measurements)

Usage:
    python3 -m main_ros.navigation.two_point_pose CAMPAIGN_DIR --left-mm 89.55 --right-mm 89.55
    python3 -m main_ros.navigation.two_point_pose CAMPAIGN_DIR --left-mm 89.55 --right-mm 89.55 \
        --baseline-mm 2000 --update-runs

Writes CAMPAIGN_DIR/ground_truth.csv (pose in m and deg + 3x3 covariance in m and rad) and,
with --update-runs, fills real_x, real_y, real_theta_deg in CAMPAIGN_DIR/runs.csv.
"""

import argparse
import csv
import math
import pathlib
import sys

import numpy as np

GT_COLUMNS = ['run', 'real_x', 'real_y', 'real_theta_deg',
              'cov_xx', 'cov_xy', 'cov_xt', 'cov_yy', 'cov_yt', 'cov_tt',
              'sep_err_start_mm', 'sep_err_end_mm', 'n_reps']
KEYS = [('start', 'L'), ('start', 'R'), ('end', 'L'), ('end', 'R')]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def trilaterate(dA, dB, baseline, side=1.0):
    """Point from its distances to A = (0, 0) and B = (baseline, 0), on the 'side' of AB."""
    x = (dA * dA - dB * dB + baseline * baseline) / (2.0 * baseline)
    h2 = dA * dA - x * x
    if h2 < 0:
        raise ValueError('distances %.1f, %.1f are inconsistent with the baseline' % (dA, dB))
    return x, side * math.sqrt(h2)


def pose_from_points(L, R, left, right):
    L, R = np.asarray(L, float), np.asarray(R, float)
    d = L - R
    th = wrap(math.atan2(d[1], d[0]) - math.pi / 2)
    C = R + right / (left + right) * d
    return C, th


def relative_pose(raw, left, right, to_xy):
    """raw = 8 numbers (start L, start R, end L, end R; two each) -> end pose in start frame."""
    pts = [to_xy(raw[2 * i], raw[2 * i + 1]) for i in range(4)]
    C0, th0 = pose_from_points(pts[0], pts[1], left, right)
    C1, th1 = pose_from_points(pts[2], pts[3], left, right)
    c, s = math.cos(th0), math.sin(th0)
    dx, dy = C1 - C0
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(th1 - th0)]), pts


def read_measurements(path):
    groups = {}
    mode = None
    with open(str(path), newline='') as f:
        for row in csv.DictReader(f):
            if not row.get('run'):
                continue
            if row.get('x_mm') not in (None, ''):
                m, vals = 'xy', (float(row['x_mm']), float(row['y_mm']))
            else:
                m, vals = 'tri', (float(row['dA_mm']), float(row['dB_mm']))
            if mode is None:
                mode = m
            elif mode != m:
                sys.exit('Mixing x_mm/y_mm and dA_mm/dB_mm rows in one file is not supported.')
            key = (int(row['run']), row['phase'].strip().lower(), row['point'].strip().upper())
            groups.setdefault(key, []).append(vals)
    return groups, mode


def repeatability(groups):
    """Pooled std of one raw reading [mm] from repeated measurements of the same dot."""
    ss, dof = 0.0, 0
    for vals in groups.values():
        if len(vals) > 1:
            a = np.array(vals)
            ss += float(np.sum((a - a.mean(axis=0)) ** 2))
            dof += 2 * (len(vals) - 1)
    return (math.sqrt(ss / dof), dof) if dof else (float('nan'), 0)


def compute(groups, mode, left, right, baseline=None, side=1.0, sigma_mm=1.0):
    if mode == 'tri':
        if not baseline:
            sys.exit('Trilateration rows need --baseline-mm.')

        def to_xy(a, b):
            return trilaterate(a, b, baseline, side)
    else:
        def to_xy(a, b):
            return a, b
    out, problems = [], []
    for run in sorted({k[0] for k in groups}):
        if not all((run, ph, pt) in groups for ph, pt in KEYS):
            problems.append('run %d: needs start L, start R, end L, end R' % run)
            continue
        means = [np.mean(groups[(run, ph, pt)], axis=0) for ph, pt in KEYS]
        nrep = min(len(groups[(run, ph, pt)]) for ph, pt in KEYS)
        raw = np.concatenate(means)
        pose, pts = relative_pose(raw, left, right, to_xy)
        # covariance by numerical Jacobian w.r.t. the 8 raw readings
        J = np.zeros((3, 8))
        for j in range(8):
            h = np.zeros(8)
            h[j] = 0.01
            J[:, j] = (relative_pose(raw + h, left, right, to_xy)[0]
                       - relative_pose(raw - h, left, right, to_xy)[0]) / 0.02
        var = sigma_mm ** 2 / nrep
        P_mm = J @ (var * np.eye(8)) @ J.T                    # mm, mm, rad
        S = np.diag([1e-3, 1e-3, 1.0])
        P = S @ P_mm @ S                                       # m, m, rad
        sep = [float(np.hypot(*(np.subtract(pts[0], pts[1])))) - (left + right),
               float(np.hypot(*(np.subtract(pts[2], pts[3])))) - (left + right)]
        out.append({'run': run, 'real_x': pose[0] / 1000.0, 'real_y': pose[1] / 1000.0,
                    'real_theta_deg': math.degrees(pose[2]),
                    'cov_xx': P[0, 0], 'cov_xy': P[0, 1], 'cov_xt': P[0, 2],
                    'cov_yy': P[1, 1], 'cov_yt': P[1, 2], 'cov_tt': P[2, 2],
                    'sep_err_start_mm': sep[0], 'sep_err_end_mm': sep[1], 'n_reps': nrep})
    return out, problems


def load_ground_truth(path):
    """{run: (pose [m, m, rad], 3x3 covariance)} from ground_truth.csv."""
    gt = {}
    with open(str(path), newline='') as f:
        for r in csv.DictReader(f):
            P = np.array([[float(r['cov_xx']), float(r['cov_xy']), float(r['cov_xt'])],
                          [float(r['cov_xy']), float(r['cov_yy']), float(r['cov_yt'])],
                          [float(r['cov_xt']), float(r['cov_yt']), float(r['cov_tt'])]])
            gt[int(r['run'])] = (np.array([float(r['real_x']), float(r['real_y']),
                                           math.radians(float(r['real_theta_deg']))]), P)
    return gt


def update_runs(runs_csv, results):
    rows, fields = [], None
    with open(str(runs_csv), newline='') as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = list(rd)
    by_run = {r['run']: r for r in results}
    for row in rows:
        r = by_run.get(int(row['run']))
        if r:
            row['real_x'] = '%.4f' % r['real_x']
            row['real_y'] = '%.4f' % r['real_y']
            row['real_theta_deg'] = '%.2f' % r['real_theta_deg']
    with open(str(runs_csv), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('campaign', help='directory with measurements.csv (and runs.csv)')
    p.add_argument('--left-mm', type=float, required=True, help='left wheel contact from axle')
    p.add_argument('--right-mm', type=float, required=True, help='right wheel contact from axle')
    p.add_argument('--baseline-mm', type=float, default=None, help='A-B distance (trilateration)')
    p.add_argument('--side', type=float, default=1.0, help='+1 or -1: side of AB the dots are on')
    p.add_argument('--sigma-mm', type=float, default=None,
                   help='std of one reading; default = measured repeatability, at least 0.7 mm')
    p.add_argument('--update-runs', action='store_true', help='fill real_* in runs.csv')
    a = p.parse_args(argv)

    camp = pathlib.Path(a.campaign).expanduser()
    groups, mode = read_measurements(camp / 'measurements.csv')
    s_rep, dof = repeatability(groups)
    print('Measurement method: %s. Repeatability of one reading: %.2f mm (%d dof).' % (
        'grid x/y' if mode == 'xy' else 'trilateration', s_rep, dof))
    sigma = a.sigma_mm if a.sigma_mm else max(s_rep if math.isfinite(s_rep) else 1.0, 0.7)
    res, problems = compute(groups, mode, a.left_mm, a.right_mm, a.baseline_mm, a.side, sigma)
    for msg in problems:
        print('SKIPPED ' + msg)
    print('\n| run | x m | y m | θ ° | σx mm | σy mm | σθ ° | sep err start/end mm |')
    print('|---|---|---|---|---|---|---|---|')
    for r in res:
        worst = max(abs(r['sep_err_start_mm']), abs(r['sep_err_end_mm']))
        flag = ' **CHECK**' if worst > 3.0 else ''
        print('| %d | %+.4f | %+.4f | %+.2f | %.1f | %.1f | %.2f | %+.1f / %+.1f%s |' % (
            r['run'], r['real_x'], r['real_y'], r['real_theta_deg'],
            1e3 * math.sqrt(r['cov_xx']), 1e3 * math.sqrt(r['cov_yy']),
            math.degrees(math.sqrt(r['cov_tt'])), r['sep_err_start_mm'], r['sep_err_end_mm'],
            flag))
    with open(str(camp / 'ground_truth.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=GT_COLUMNS)
        w.writeheader()
        for r in res:
            w.writerow({k: ('%.6g' % v if isinstance(v, float) else v) for k, v in r.items()})
    print('\nSaved %s (sigma per reading = %.2f mm)' % (camp / 'ground_truth.csv', sigma))
    if a.update_runs and (camp / 'runs.csv').is_file():
        update_runs(camp / 'runs.csv', res)
        print('Updated real_x, real_y, real_theta_deg in %s' % (camp / 'runs.csv'))


if __name__ == '__main__':
    main()