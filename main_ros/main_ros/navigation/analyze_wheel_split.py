#!/usr/bin/env python3
"""
Fit a per-wheel radius split (r_R, r_L) from straight-line validation runs.

An in-place turn has theta_dot = 2*w*r_mean/L, so it carries no information about
the difference between the wheels.  The only measurement that does is the heading
drift accumulated while driving nominally straight:

    dtheta/dD = (r_R - r_L) / (r_mean * L)
    =>  r_R - r_L = dtheta * r_mean * L / D

Usage:
    python3 analyze_wheel_split.py runs.csv [--r 0.0511] [--L 0.1791]
"""
import argparse, csv, math, statistics as st


def t_crit_95(df):
    # two-sided 95% critical values, df 1..30 then normal approx
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
             7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
             13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
             19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}
    if df in table:
        return table[df]
    if df < 1:
        return float('nan')
    keys = sorted(table)
    for k in keys:
        if df < k:
            return table[k]
    return 1.96


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs_csv')
    ap.add_argument('--r', type=float, default=0.0511, help='current mean wheel radius (m)')
    ap.add_argument('--L', type=float, default=0.1791, help='current wheelbase (m)')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.runs_csv)))
    S = [r for r in rows if r['type'] == 'straight']
    if len(S) < 2:
        raise SystemExit('need at least 2 straight runs')

    r_mean, L = a.r, a.L

    print(f'Straight runs: {len(S)}   r_mean={r_mean:.5f} m   L={L:.4f} m\n')
    print(f"{'run':>4} {'D cmd':>7} {'dtheta deg':>11} {'r_R-r_L mm':>12} {'real_y m':>10}")
    dr, dth, ys, Ds = [], [], [], []
    for r in S:
        D = float(r['target'])
        th = math.radians(float(r['real_theta_deg']))
        d = th * r_mean * L / D          # r_R - r_L, metres
        dr.append(d); dth.append(th); Ds.append(D)
        y = float(r['real_y']) if r.get('real_y') not in (None, '') else float('nan')
        ys.append(y)
        print(f"{r['run']:>4} {D:7.2f} {math.degrees(th):11.2f} {d*1000:12.4f} {y:10.4f}")

    n = len(dr)
    m = st.mean(dr)
    sd = st.stdev(dr) if n > 1 else float('nan')
    se = sd / math.sqrt(n)
    tc = t_crit_95(n - 1)
    t = m / se if se else float('nan')

    rR = r_mean + m / 2.0
    rL = r_mean - m / 2.0

    print(f'\n--- Radius difference (r_R - r_L) ---')
    print(f'  mean      : {m*1000:+.4f} mm   ({m/r_mean*100:+.3f} % of r_mean)')
    print(f'  std / SE  : {sd*1000:.4f} / {se*1000:.4f} mm')
    print(f'  95% CI    : [{(m-tc*se)*1000:+.4f}, {(m+tc*se)*1000:+.4f}] mm')
    print(f'  t({n-1})     : {t:+.2f}   (95% needs |t| > {tc:.3f})')
    sig = abs(t) > tc
    print(f'  verdict   : {"SIGNIFICANT - apply the split" if sig else "NOT significant - suggestive only"}')
    if not sig:
        need = (tc * sd / abs(m)) ** 2 if m else float('nan')
        print(f'              at this effect size you would need ~{math.ceil(need)} runs to clear 95%')

    print(f'\n--- Suggested values ---')
    print(f'  wheel_radius_right: {rR:.6f}')
    print(f'  wheel_radius_left:  {rL:.6f}')
    print(f'  (mean preserved at {(rR+rL)/2:.6f}, wheelbase unchanged at {L:.4f})')

    # consistency check: does the lateral offset match a curving robot or a mis-set start heading?
    good = [(d, y, D) for d, y, D in zip(dth, ys, Ds) if not math.isnan(y)]
    if len(good) >= 3:
        num = sum(d * y for d, y, _ in good)
        den = sum(d * d for d, _, _ in good)
        slope = num / den if den else float('nan')
        Dm = st.mean([D for _, _, D in good])
        print(f'\n--- Consistency check: real_y vs heading ---')
        print(f'  observed slope dY/dtheta : {slope:+.4f} m/rad')
        print(f'  curving robot predicts   : {Dm/2:+.4f}  (y = D*theta/2)')
        print(f'  mis-set start heading    : {Dm:+.4f}  (y = D*theta)')
        d_curve = abs(slope - Dm / 2)
        d_off = abs(slope - Dm)
        if d_curve < d_off:
            print('  => consistent with a REAL curve (wheel mismatch). Split is the right fix.')
        else:
            print('  => looks more like a start-heading offset. Check your start alignment')
            print('     procedure before changing the model.')


if __name__ == '__main__':
    main()