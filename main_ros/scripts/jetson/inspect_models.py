#!/usr/bin/env python3
"""Load vision models exactly as the robot does and report what they are and how fast.

    main_ros/scripts/jetson/inspect_models.py                       # every model in vision/models
    main_ros/scripts/jetson/inspect_models.py /path/a.engine b.onnx # any files

For each file: the runtime it loads with (TensorRT / onnxruntime / ultralytics), its
input size, its outputs and what they imply (detector or segmenter, number of classes),
and the time per inference (first call, then the mean of --runs calls) on a grey frame.
A file that does not load says why - e.g. an engine built on another machine or another
TensorRT version, or with a dynamic input size.

Run it with the robot stack stopped, so the timings are not disturbed.
"""
# Author: Raymundo Gomez

import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..')))      # the main_ros package
from main_ros.vision.boxes import near_box as nb  # noqa: E402

MODELS_DIR = os.path.normpath(os.path.join(HERE, '..', '..', 'main_ros', 'vision', 'models'))


def describe(outs):
    o0 = outs[0].shape
    rows = o0[1] if len(o0) == 3 else None
    if len(outs) >= 2 and rows is not None:
        return f'segmentation, {rows - 4 - outs[1].shape[1]} classes, {o0[2]} candidates'
    if rows is not None:
        return f'detection, {rows - 4} classes, {o0[2]} candidates'
    return 'unknown output layout'


def inspect(path, runs):
    if not os.path.isfile(path):
        print(f'\n{path}\n  NOT FOUND')
        return
    print(f'\n{path}  ({os.path.getsize(path) / 1e6:.1f} MB, '
          f'{time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))})')
    try:
        be = nb.make_backend(path)
    except BaseException as e:  # noqa: BLE001 - report every failure, keep going
        print(f'  DOES NOT LOAD: {type(e).__name__}: {e}')
        return
    net = getattr(be, 'net', None) or [640, 640]
    blob = np.full((1, 3, net[1], net[0]), 0.45, np.float16 if be.fp16 else np.float32)
    t0 = time.perf_counter()
    outs = be(blob)
    first = 1e3 * (time.perf_counter() - t0)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        be(blob)
        times.append(1e3 * (time.perf_counter() - t0))
    print(f'  runtime  {be.name}')
    print(f'  input    {net[0]} x {net[1]} (w x h), {"fp16" if be.fp16 else "fp32"}')
    print(f'  outputs  {[tuple(o.shape) for o in outs]} -> {describe(outs)}')
    print(f'  time     first {first:.0f} ms, then {np.mean(times):.1f} ms mean '
          f'({np.min(times):.1f}-{np.max(times):.1f}) over {runs} runs')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*')
    ap.add_argument('--runs', type=int, default=20)
    a = ap.parse_args()
    files = a.files or sorted(glob.glob(os.path.join(MODELS_DIR, '*.engine')) +
                              glob.glob(os.path.join(MODELS_DIR, '*.onnx')))
    if not files:
        print(f'no models given and none in {MODELS_DIR}')
        return 1
    for f in files:
        inspect(os.path.abspath(os.path.expanduser(f)), a.runs)
    return 0


if __name__ == '__main__':
    sys.exit(main())
