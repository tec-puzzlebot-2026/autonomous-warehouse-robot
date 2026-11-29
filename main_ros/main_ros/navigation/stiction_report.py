"""Lowest wheel speed that moves cleanly, from sweep logs (no ROS needed).

    python3 -m main_ros.navigation.stiction_report                     # all sweep_*.csv
    python3 -m main_ros.navigation.stiction_report path/to/sweep.csv --skip 2.0

For every constant-command segment it compares, per wheel, the commanded wheel speed with
the measured one after the first --skip seconds:
    zero %   share of samples that read exactly 0 (the wheel stuck)
    ratio    |measured mean| / |commanded|  (1.0 = tracks the command)
    cv       std / |mean| of the measured speed (stick-slip shows as a large cv)
A segment is CLEAN when zero % <= 2, 0.9 <= ratio <= 1.1 and cv <= 0.35 for both wheels.
The report gives the lowest commanded |wheel speed| above which every segment was clean,
and converts it into robot limits:  v_min = r·ω_min  and  w_min = 2·r·ω_min / L.
"""

import argparse
import glob

import numpy as np

from main_ros.navigation import motion_noise as mn
from main_ros.navigation.motion_config import load_config, load_motion_model, motion_dir


def segment_stats(d, seg, model, skip):
    t0, t1, v, w = seg
    cR, cL = model.twist_to_wheels(v, w)
    out = {'v': v, 'w': w, 'cmd': (cR, cL), 'wheels': []}
    for key, c in (('encR', cR), ('encL', cL)):
        e = d[key]
        m = (e[:, 0] >= t0 + skip) & (e[:, 0] <= t1)
        x = e[m, 1]
        if len(x) < 10:
            out['wheels'].append(None)
            continue
        mean = float(x.mean())
        out['wheels'].append({
            'zero': 100.0 * float(np.mean(np.abs(x) < 1e-6)),
            'ratio': abs(mean) / max(abs(c), 1e-9),
            'cv': float(x.std()) / max(abs(mean), 1e-9)})
    ok = all(wh is not None and wh['zero'] <= 2.0 and 0.9 <= wh['ratio'] <= 1.1
             and wh['cv'] <= 0.35 for wh in out['wheels'])
    out['clean'] = ok
    out['wheel_cmd'] = min(abs(cR), abs(cL))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('csv', nargs='*', help='sweep logs (default: <calib>/motion/sweep_*.csv)')
    p.add_argument('--skip', type=float, default=2.0, help='s ignored after each command change')
    p.add_argument('--config', default=None)
    a = p.parse_args(argv)
    try:
        rc = load_config(a.config)['robot']
    except (OSError, TypeError, AttributeError):
        rc = {}
    model, src = load_motion_model(rc)
    files = a.csv or sorted(f for f in glob.glob(str(motion_dir() / 'sweep_*.csv'))
                            if not f.endswith('_partial.csv'))
    rows = []
    for f in files:
        d = mn.load_log(f)
        for seg in mn.segments(d['cmd']):
            r = segment_stats(d, seg, model, a.skip)
            r['file'] = f.split('/')[-1]
            rows.append(r)
    print('Geometry: r_R = %.5f, r_L = %.5f, L = %.4f (%s)\n' % (
        model.r_right, model.r_left, model.L, src))
    print('| file | v m/s | ω rad/s | wheel cmd rad/s | R zero %% | R ratio | R cv '
          '| L zero %% | L ratio | L cv | clean |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in sorted(rows, key=lambda r: r['wheel_cmd']):
        cells = []
        for wh in r['wheels']:
            cells += (['-'] * 3 if wh is None else
                      ['%.0f' % wh['zero'], '%.2f' % wh['ratio'], '%.2f' % wh['cv']])
        print('| %s | %+.2f | %+.2f | %.2f | %s | %s |' % (
            r['file'], r['v'], r['w'], r['wheel_cmd'], ' | '.join(cells),
            'yes' if r['clean'] else '**NO**'))
    bad = [r['wheel_cmd'] for r in rows if not r['clean']]
    good = [r['wheel_cmd'] for r in rows if r['clean']]
    if not good:
        print('\nNo clean segment at all.')
        return
    worst_bad = max(bad) if bad else 0.0
    above = [g for g in good if g > worst_bad]
    if not above:
        print('\nEvery tested speed had at least one bad segment; test higher speeds.')
        return
    w_min = min(above)
    print('\nHighest commanded wheel speed with a bad segment: %.2f rad/s. Lowest speed above it '
          'that was always clean: %.2f rad/s.' % (worst_bad, w_min))
    print('Use a minimum wheel speed of %.2f rad/s (add ~10 %% margin: %.2f rad/s):' % (
        w_min, 1.1 * w_min))
    print('    v_min (straight)  = r·ω   = %.3f m/s' % (model.r * 1.1 * w_min))
    print('    w_min (in place)  = 2rω/L = %.2f rad/s' % (2 * model.r * 1.1 * w_min / model.L))
    if worst_bad and w_min - worst_bad > 0.2:
        print('Gap between %.2f and %.2f rad/s was not tested: sweep that range to tighten it.' % (
            worst_bad, w_min))


if __name__ == '__main__':
    main()