"""Odometry calibration from measured runs (no ROS needed).

    python3 -m main_ros.navigation.odom_calibrate bias  CAMPAIGN [--apply]   # r_R, r_L, L
    python3 -m main_ros.navigation.odom_calibrate noise CAMPAIGN [--apply]   # a_ss, a_ts, a_tt
    python3 -m main_ros.navigation.odom_calibrate nees  CAMPAIGN             # acceptance test

CAMPAIGN is a directory written by `motion_noise_test ... --out CAMPAIGN`: runs.csv,
runs/run_NNN.csv (raw wheel speeds) and, from two_point_pose, ground_truth.csv (end pose
in the start frame + its covariance). Without ground_truth.csv the real_* columns of
runs.csv are used with --gt-sigma-mm / --gt-sigma-deg and a start-placement uncertainty
(--start-sigma-mm / --start-sigma-deg), so the old campaign can be re-analysed too.

bias  : least squares over ALL runs together. Each run is dead-reckoned again from its raw
        wheel speeds with trial values of (r_R, r_L, L) until the predicted end poses match
        the measured ones. Forward/backward straights separate a radius split from a
        heading bias of the measurement, turns fix L, squares amplify both.
noise : maximum likelihood fit of the increment noise model on the residuals that remain
        after `bias --apply`; P is linear in a_*, so each run is propagated once per term.
nees  : NEES = e^T (P + R_gt)^-1 e per run on an INDEPENDENT campaign, mean NEES and its
        chi-square band, share of runs above chi2_3(95 %) = 7.81, per-axis z-scores.
"""

import argparse
import csv
import math
import sys

import numpy as np

from main_ros.navigation import motion_noise as mn
from main_ros.navigation.motion_config import (expand, load_config, load_motion_model,
                                               merge_motion_model, motion_model_path)
from main_ros.navigation.motion_model import wrap

CHI2_3_95 = 7.815
TERMS = ('a_ss', 'a_st', 'a_ts', 'a_tt')
DEFAULT_A = {'a_ss': 2e-5, 'a_st': 0.0, 'a_ts': 1.1e-3, 'a_tt': 1.7e-3}


def robot_cfg(path):
    """puzzlebot.yaml robot block, or {} when it cannot be found (offline laptop use)."""
    try:
        return load_config(path)['robot']
    except (OSError, TypeError, AttributeError):
        return {}


# --------------------------------------------------------------------------- data
class Run:
    def __init__(self, row, t, wR, wL, gt, R, P0):
        self.row = row
        self.id = int(row['run'])
        self.type = row['type']
        self.speed = float(row['speed'] or 0.0)
        self.t, self.wR, self.wL = t, wR, wL
        self.gt, self.R, self.P0 = gt, R, P0

    @property
    def group(self):
        if self.type == 'straight':
            return 'straight_fwd' if self.speed >= 0 else 'straight_back'
        if self.type == 'turn':
            return 'turn_ccw' if self.speed >= 0 else 'turn_cw'
        return self.type


def load_campaign(camp, a):
    camp = expand(camp)
    gt_file = camp / 'ground_truth.csv'
    gt_all = {}
    if gt_file.is_file():
        from main_ros.navigation.two_point_pose import load_ground_truth
        gt_all = load_ground_truth(gt_file)
    sxy, sth = a.gt_sigma_mm * 1e-3, math.radians(a.gt_sigma_deg)
    P0_default = np.diag([(a.start_sigma_mm * 1e-3) ** 2] * 2
                         + [math.radians(a.start_sigma_deg) ** 2])
    runs, skipped = [], []
    with open(str(camp / 'runs.csv'), newline='') as f:
        for row in csv.DictReader(f):
            rid = int(row['run'])
            if a.runs and rid not in a.runs:
                continue
            if rid in gt_all:
                gt, R = gt_all[rid]
                P0 = np.zeros((3, 3))            # start measured: its error is inside R
            else:
                try:
                    gt = np.array([float(row['real_x']), float(row['real_y']),
                                   math.radians(float(row['real_theta_deg']))])
                except (TypeError, ValueError):
                    skipped.append('%d (no measurement)' % rid)
                    continue
                R = np.diag([sxy ** 2, sxy ** 2, sth ** 2])
                P0 = P0_default
            try:
                d = mn.load_log(camp / 'runs' / row['csv'])
            except FileNotFoundError:
                skipped.append('%d (missing runs/%s)' % (rid, row['csv']))
                continue
            eR, eL = d['encR'], d['encL']
            if len(eR) < 10 or len(eL) < 10:
                skipped.append('%d (too few encoder samples)' % rid)
                continue
            t = eR[:, 0]
            runs.append(Run(row, t, eR[:, 1], np.interp(t, eL[:, 0], eL[:, 1]), gt, R, P0))
    if skipped:
        print('Skipped runs: ' + ', '.join(skipped))
    if not runs:
        sys.exit('No usable runs in %s.' % camp)
    return camp, runs


# ------------------------------------------------------------------ kinematics
def increments(t, wR, wL, rR, rL, L):
    """Per-step (ds, dth, valid dt) with the same rule as motion_model.dead_reckon."""
    dt = np.diff(t)
    ok = (dt > 0) & (dt <= 0.5)
    dt = np.where(ok, dt, 0.0)
    vR, vL = rR * wR[:-1], rL * wL[:-1]
    return 0.5 * (vR + vL) * dt, (vR - vL) / L * dt, ok


def end_pose(run, rR, rL, L):
    """Vectorised Euler dead reckoning, identical to dead_reckon's mean."""
    ds, dth, _ = increments(run.t, run.wR, run.wL, rR, rL, L)
    th_prev = np.concatenate([[0.0], np.cumsum(dth)[:-1]])
    return np.array([np.sum(ds * np.cos(th_prev)), np.sum(ds * np.sin(th_prev)),
                     wrap(float(np.sum(dth)))])


def error(run, rR, rL, L):
    s = end_pose(run, rR, rL, L)
    return np.array([run.gt[0] - s[0], run.gt[1] - s[1], wrap(run.gt[2] - s[2])])


def propagate_bases(run, model, per_stop=False):
    """P at the end of the run for each noise term with coefficient 1 (+ the start term).

    Returns dict term -> 3x3. P is linear in the coefficients, so
    P(a) = sum_j a_j * B_j + B_start."""
    rR, rL, L = model.r_right, model.r_left, model.L
    ds, dth, _ = increments(run.t, run.wR, run.wL, rR, rL, L)
    names = list(TERMS) + ['start'] + (['stop'] if per_stop else [])
    P = np.zeros((len(names), 3, 3))
    P[names.index('start')] = run.P0
    th = 0.0
    speed = np.abs(run.wR[:-1]) + np.abs(run.wL[:-1])
    moving = False
    e3 = np.zeros((3, 3))
    e3[2, 2] = 1.0
    for k in range(len(ds)):
        c, s = math.cos(th), math.sin(th)
        H = np.array([[1.0, 0.0, -ds[k] * s], [0.0, 1.0, ds[k] * c], [0.0, 0.0, 1.0]])
        B = np.array([[c, 0.0], [s, 0.0], [0.0, 1.0]])
        a_s, a_t = abs(ds[k]), abs(dth[k])
        Q = {'a_ss': a_s * np.outer(B[:, 0], B[:, 0]), 'a_st': a_t * np.outer(B[:, 0], B[:, 0]),
             'a_ts': a_s * np.outer(B[:, 1], B[:, 1]), 'a_tt': a_t * np.outer(B[:, 1], B[:, 1])}
        P = H @ P @ H.T
        for j, nm in enumerate(TERMS):
            P[j] += Q[nm]
        if per_stop:
            if moving and speed[k] < 0.05:
                P[names.index('stop')] += e3
            moving = speed[k] > 0.5 if not moving else speed[k] >= 0.05
        th += dth[k]
    return {nm: P[i] for i, nm in enumerate(names)}


# -------------------------------------------------------------------- numerics
def nelder_mead(f, x0, step=0.5, iters=600, tol=1e-9):
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        cen = np.mean(pts[:-1], axis=0)
        xr = cen + (cen - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = cen + 2 * (cen - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = cen + 0.5 * (pts[-1] - cen)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def chi2_quantile(p, k):
    """Wilson-Hilferty approximation (error < 1 % for k >= 10)."""
    z = {0.025: -1.959964, 0.975: 1.959964, 0.95: 1.644854, 0.05: -1.644854}[p]
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


def nominal_weights(runs, model):
    """W_i = R_i + P_i with the current (or default) noise: used to weight the bias fit."""
    a = {nm: getattr(model, nm) for nm in TERMS} if model.noise_model == 'increment' \
        else dict(DEFAULT_A)
    W = []
    for r in runs:
        B = propagate_bases(r, model)
        P = sum(a[nm] * B[nm] for nm in TERMS) + B['start'] + r.R
        W.append(np.linalg.inv(np.linalg.cholesky(P + 1e-12 * np.eye(3))))
    return W


# ------------------------------------------------------------------------ bias
def cmd_bias(a):
    camp, runs = load_campaign(a.campaign, a)
    model, src = load_motion_model(robot_cfg(a.config), a.model)
    lines = ['# Systematic calibration (bias) - %s' % camp, '',
             'Start model: r_R = %.5f m, r_L = %.5f m, L = %.4f m (%s)' % (
                 model.r_right, model.r_left, model.L, src), '']

    def table(title, rR, rL, L):
        lines.extend(['## ' + title, '', '| run | group | e_x mm | e_y mm | e_θ ° |',
                      '|---|---|---|---|---|'])
        groups = {}
        for r in runs:
            e = error(r, rR, rL, L)
            groups.setdefault(r.group, []).append(e)
            lines.append('| %d | %s | %+.1f | %+.1f | %+.2f |' % (
                r.id, r.group, 1e3 * e[0], 1e3 * e[1], math.degrees(e[2])))
        lines.extend(['', '| group | n | mean e_x mm | mean e_y mm | mean e_θ ° | std e_θ ° |',
                      '|---|---|---|---|---|---|'])
        for g, es in sorted(groups.items()):
            es = np.array(es)
            sd = math.degrees(es[:, 2].std(ddof=1)) if len(es) > 1 else float('nan')
            lines.append('| %s | %d | %+.1f | %+.1f | %+.2f | %.2f |' % (
                g, len(es), 1e3 * es[:, 0].mean(), 1e3 * es[:, 1].mean(),
                math.degrees(es[:, 2].mean()), sd))
        lines.append('')
        return groups

    groups = table('Errors with the start model', model.r_right, model.r_left, model.L)

    # Diagnosis: radius split flips sign with driving direction, a measurement bias does not
    if 'straight_fwd' in groups and 'straight_back' in groups:
        f = math.degrees(np.mean(np.array(groups['straight_fwd'])[:, 2]))
        b = math.degrees(np.mean(np.array(groups['straight_back'])[:, 2]))
        odd, even = 0.5 * (f - b), 0.5 * (f + b)
        lines.append('Straight heading error: forward %+.2f°, backward %+.2f°. Part that flips '
                     'with direction (radius split): %+.2f°; part that does not '
                     '(start/measurement/braking bias): %+.2f°.' % (f, b, odd, even))
        lines.append('')

    names = ['r_R', 'r_L', 'L']
    p0 = np.array([model.r_right, model.r_left, model.L])
    free = [i for i, n in enumerate(names) if n not in (a.fix or [])]
    types = {r.group for r in runs}
    if not any(t.startswith('turn') or t.startswith('square') for t in types) and 2 in free:
        free.remove(2)
        lines.append('No turns or squares: L is not identifiable and is kept fixed.')
    if not free:
        report = camp / 'bias_report.md'
        report.write_text('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        print('All parameters fixed: errors reported, nothing fitted. Saved %s' % report)
        return
    W = nominal_weights(runs, model)

    def resid(p):
        return np.concatenate([Wi @ error(r, *p) for r, Wi in zip(runs, W)])

    p = p0.copy()
    lam = 1e-3
    cost = float(resid(p) @ resid(p))
    for _ in range(50):
        r0 = resid(p)
        J = np.zeros((len(r0), len(free)))
        for j, i in enumerate(free):
            h = np.zeros(3)
            h[i] = 1e-6 * p[i]
            J[:, j] = (resid(p + h) - resid(p - h)) / (2 * h[i])
        A = J.T @ J
        g = J.T @ r0
        step = np.linalg.solve(A + lam * np.diag(np.diag(A)), -g)
        trial = p.copy()
        trial[free] += step
        c_new = float(resid(trial) @ resid(trial))
        if c_new < cost:
            p, cost, lam = trial, c_new, lam * 0.3
            if np.max(np.abs(step / p[free])) < 1e-9:
                break
        else:
            lam *= 10
    dof = max(1, 3 * len(runs) - len(free))
    cov = np.linalg.inv(J.T @ J)
    scale = max(1.0, cost / dof)          # inflate when residuals exceed the assumed noise
    sd = np.zeros(3)
    sd[free] = np.sqrt(np.diag(cov) * scale)
    lines.extend(['## Fit', '', '| parameter | start | fitted | ± 1σ | change |',
                  '|---|---|---|---|---|'])
    for i, n in enumerate(names):
        lines.append('| %s | %.5f | %.5f | %s | %+.3f %% |' % (
            n, p0[i], p[i], ('%.5f' % sd[i]) if i in free else 'fixed',
            100 * (p[i] / p0[i] - 1)))
    Ed, Eb = p[0] / p[1], p[2] / p0[2]
    lines.extend(['', 'E_d = r_R/r_L = %.5f (%+.2f %%), E_b = L/L_start = %.5f. '
                  'Weighted cost %.1f for %d dof (≈ dof means the assumed noise fits).' % (
                      Ed, 100 * (Ed - 1), Eb, cost, dof), ''])
    table('Errors with the fitted model', *p)
    report = camp / 'bias_report.md'
    report.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('Saved %s' % report)
    if a.apply:
        path = merge_motion_model(motion_model_path(a.model), {
            'wheel_radius': float(0.5 * (p[0] + p[1])), 'wheelbase': float(p[2]),
            'wheel_radius_right': float(p[0]), 'wheel_radius_left': float(p[1])})
        print('Applied to %s. For puzzlebot.yaml (if the EKF reads r, L there):\n'
              '    wheel_radius: %.5f\n    wheelbase: %.4f' % (path, 0.5 * (p[0] + p[1]), p[2]))


# ----------------------------------------------------------------------- noise
def cmd_noise(a):
    camp, runs = load_campaign(a.campaign, a)
    model, src = load_motion_model(robot_cfg(a.config), a.model)
    fit = [t for t in a.terms]
    bases = [propagate_bases(r, model, a.per_stop) for r in runs]
    errs = [error(r, model.r_right, model.r_left, model.L) for r in runs]
    if a.per_stop:
        fit = fit + ['stop']

    def P_of(x, i):
        coef = dict(zip(fit, np.exp(x)))
        P = bases[i]['start'] + runs[i].R
        for nm, c in coef.items():
            P = P + c * bases[i][nm]
        return P

    def nll(x):
        tot = 0.0
        for i, e in enumerate(errs):
            P = P_of(x, i)
            sign, logdet = np.linalg.slogdet(P)
            if sign <= 0:
                return 1e12
            tot += 0.5 * (logdet + float(e @ np.linalg.solve(P, e)))
        return tot

    x0 = np.log([DEFAULT_A.get(n, 1e-4) or 1e-6 for n in fit])
    x, v = nelder_mead(nll, x0)
    x, v = nelder_mead(nll, x, step=0.2)
    coef = dict(zip(fit, np.exp(x)))
    nees = [float(e @ np.linalg.solve(P_of(x, i), e)) for i, e in enumerate(errs)]
    aic = 2 * v + 2 * len(fit)
    lines = ['# Random-error fit (noise) - %s' % camp, '',
             'Geometry: r_R = %.5f, r_L = %.5f, L = %.4f (%s). %d runs.' % (
                 model.r_right, model.r_left, model.L, src, len(runs)), '',
             '| term | value | unit | meaning |', '|---|---|---|---|']
    units = {'a_ss': ('m²/m', 'along-track variance per metre'),
             'a_st': ('m²/rad', 'along-track variance per radian turned'),
             'a_ts': ('rad²/m', 'heading variance per metre'),
             'a_tt': ('rad²/rad', 'heading variance per radian turned'),
             'stop': ('rad²', 'heading variance added at each stop')}
    for nm, c in coef.items():
        lines.append('| %s | %.3e | %s | %s |' % (nm, c, *units[nm]))
    lines.extend(['', 'In-sample mean NEES = %.2f (should be ≈ 3 by construction; '
                  'the real test is `nees` on new runs). -log L = %.2f, AIC = %.2f '
                  '(compare with and without --per-stop: lower wins by > 2).' % (
                      np.mean(nees), v, aic), '',
                  '| run | group | e_θ ° | σθ pred ° | NEES |', '|---|---|---|---|---|'])
    for i, r in enumerate(runs):
        P = P_of(x, i)
        lines.append('| %d | %s | %+.2f | %.2f | %.1f |' % (
            r.id, r.group, math.degrees(errs[i][2]), math.degrees(math.sqrt(P[2, 2])), nees[i]))
    if 'a_ts' in coef:
        lines.append('')
        lines.append('Meaning: after 1 m straight σθ = %.2f°; after a 90° turn σθ = %.2f°%s.' % (
            math.degrees(math.sqrt(coef['a_ts'])),
            math.degrees(math.sqrt(coef.get('a_tt', 0) * math.pi / 2 + coef.get('stop', 0))),
            ' (stop term included)' if 'stop' in coef else ''))
    report = camp / 'noise_report.md'
    report.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('Saved %s' % report)
    if a.apply:
        upd = {nm: float(coef.get(nm, 0.0)) for nm in TERMS}
        upd['alpha'] = 1.0
        if 'stop' in coef:
            upd['stop_var_theta'] = float(coef['stop'])
        path = merge_motion_model(motion_model_path(a.model), upd)
        print('Applied a_* and alpha = 1 to %s' % path)


# ------------------------------------------------------------------------ nees
def cmd_nees(a):
    camp, runs = load_campaign(a.campaign, a)
    model, src = load_motion_model(robot_cfg(a.config), a.model)
    if model.noise_model != 'increment':
        print('WARNING: %s has no a_* terms; using the legacy per-step Q.' % src)
    rows, nees, z = [], [], []
    for r in runs:
        e = error(r, model.r_right, model.r_left, model.L)
        if model.noise_model == 'increment':
            B = propagate_bases(r, model)
            P = model.alpha * sum(getattr(model, nm) * B[nm] for nm in TERMS) + B['start']
        else:
            from main_ros.navigation.motion_model import dead_reckon
            _, P, _ = dead_reckon(model, r.t, r.wR, r.wL, P0=r.P0)
        S = P + r.R
        n = float(e @ np.linalg.solve(S, e))
        nees.append(n)
        z.append(e / np.sqrt(np.diag(S)))
        rows.append('| %d | %s | %+.1f | %+.1f | %+.2f | %.1f | %.1f | %.2f | %.1f |' % (
            r.id, r.group, 1e3 * e[0], 1e3 * e[1], math.degrees(e[2]),
            1e3 * math.sqrt(S[0, 0]), 1e3 * math.sqrt(S[1, 1]),
            math.degrees(math.sqrt(S[2, 2])), n))
    N = len(nees)
    k = 3 * N
    lo, hi = chi2_quantile(0.025, k) / N, chi2_quantile(0.975, k) / N
    m = float(np.mean(nees))
    frac = float(np.mean(np.array(nees) > CHI2_3_95))
    z = np.array(z)
    ok_mean = lo <= m <= hi
    ok_frac = frac <= max(0.10, 2.0 / N)
    lines = ['# NEES acceptance - %s' % camp, '',
             'Model %s: r_R = %.5f, r_L = %.5f, L = %.4f, a_ts = %.2e, a_tt = %.2e, α = %.2f' % (
                 src, model.r_right, model.r_left, model.L, model.a_ts, model.a_tt, model.alpha),
             '', '| run | group | e_x mm | e_y mm | e_θ ° | σx mm | σy mm | σθ ° | NEES |',
             '|---|---|---|---|---|---|---|---|---|'] + rows + [
             '', 'N = %d runs. Mean NEES = %.2f, 95 %% band for N runs = [%.2f, %.2f] -> %s.' % (
                 N, m, lo, hi, 'PASS' if ok_mean else 'FAIL'),
             'Runs above χ²₃(95 %%) = 7.81: %.0f %% (expect ≈ 5 %%, accept ≤ %.0f %%) -> %s.' % (
                 100 * frac, 100 * max(0.10, 2.0 / N), 'PASS' if ok_frac else 'FAIL'),
             'Per-axis z = e/σ: mean (%+.2f, %+.2f, %+.2f), std (%.2f, %.2f, %.2f). '
             'A |mean| > %.2f is a leftover bias; std >> 1 means that axis is overconfident.' % (
                 *z.mean(axis=0), *z.std(axis=0, ddof=1), 2.0 / math.sqrt(N)),
             '', 'VERDICT: %s' % ('ACCEPT' if ok_mean and ok_frac else 'REJECT')]
    if N < 20:
        lines.append('Note: fewer than 20 runs, so the band is wide; collect more before '
                     'accepting.')
    report = camp / 'nees_report.md'
    report.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('Saved %s' % report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['bias', 'noise', 'nees'])
    p.add_argument('campaign')
    p.add_argument('--model', default=None, help='motion_model.yaml (default <calib>/motion/)')
    p.add_argument('--config', default=None, help='puzzlebot.yaml')
    p.add_argument('--runs', type=int, nargs='*', default=None, help='only these run numbers')
    p.add_argument('--apply', action='store_true', help='write the result into motion_model.yaml')
    p.add_argument('--fix', nargs='*', choices=['r_R', 'r_L', 'L'], help='bias: keep fixed')
    p.add_argument('--terms', nargs='*', default=['a_ss', 'a_ts', 'a_tt'], choices=list(TERMS))
    p.add_argument('--per-stop', action='store_true', help='noise: add a heading term per stop')
    p.add_argument('--gt-sigma-mm', type=float, default=3.0, help='only without ground_truth.csv')
    p.add_argument('--gt-sigma-deg', type=float, default=2.0, help='only without ground_truth.csv')
    p.add_argument('--start-sigma-mm', type=float, default=3.0, help='only without ground_truth')
    p.add_argument('--start-sigma-deg', type=float, default=1.0, help='only without ground_truth')
    a = p.parse_args(argv)
    {'bias': cmd_bias, 'noise': cmd_noise, 'nees': cmd_nees}[a.cmd](a)


if __name__ == '__main__':
    main()