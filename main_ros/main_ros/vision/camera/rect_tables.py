"""rect_tables.py - the C++ camera node's colour + rectification tables, from the calibration.

The C++ node (main_ros_cpp csi_camera) does colour correction and rectification in one
integer pass, but reads no YAML or .npz itself: at launch this module loads the very same
calibration files image_processing_node.py uses (calib_io), computes where every output
pixel comes from and its colour gain, and writes them to one small binary file.

    python3 -m main_ros.vision.camera.rect_tables /tmp/tables.bin --width 640 --height 480

Output pixel = gain(output pixel) x bilinear(raw image at map(output pixel)): the gains,
measured on the raw image, are carried to the output geometry once here (they vary
smoothly, so this equals correcting before rectifying to within a grey level).

File layout: see main_ros_cpp/src/rect_tables.cpp.
"""
# Author: Raymundo Gomez

import argparse
import struct

import cv2
import numpy as np

from main_ros.vision.camera.calibration import calib_io


def _camera_info(calib_dir, info_file, width, height):
    """camera_info.yaml as camera_node.py publishes it (uncalibrated if missing)."""
    path = calib_io.resolve(calib_dir, info_file, calib_io.CAMERA_INFO_FILE)
    if not path.is_file():
        return {'width': width, 'height': height, 'distortion_model': 'plumb_bob',
                'D': np.zeros(0), 'K': np.zeros(9), 'R': np.zeros(9), 'P': np.zeros(12)}, \
            f'no calibration at {path}: uncalibrated camera_info'
    c = calib_io.read_camera_info_yaml(path)
    note = f'camera_info from {path}'
    if (c['width'], c['height']) != (width, height):
        note += f' (WARNING: calibrated at {c["width"]}x{c["height"]}, camera gives {width}x{height})'
    return c, note


def build(width, height, calib_dir, color_file='', intrinsics_file='', info_file='',
          alpha=-1.0, apply_color=True, apply_rectify=True):
    """-> (map_x, map_y, gains or None, camera_info dict, [notes])"""
    notes = []
    size = (int(width), int(height))
    ys, xs = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
    map_x, map_y = xs, ys                                    # identity (no rectification)
    if apply_rectify:
        path = calib_io.resolve(calib_dir, intrinsics_file, calib_io.CAMERA_INFO_FILE)
        try:
            c = calib_io.load_intrinsics(path)
            if (c['width'], c['height']) != size:
                raise ValueError(f'intrinsics are for {c["width"]}x{c["height"]}, '
                                 f'images are {size[0]}x{size[1]} - recalibrate')
            use_alpha = None if (alpha < 0 and c['P'] is not None) else max(alpha, 0.0)
            m1, m2, newK = calib_io.build_rectify_maps(c['K'], c['D'], size, c['R'], c['P'],
                                                       use_alpha)
            map_x, map_y = cv2.convertMaps(m1, m2, cv2.CV_32FC1)   # exactly what remap used
            notes.append(f'rectification from {path}, new fx={newK[0, 0]:.1f}')
        except Exception as e:  # noqa: BLE001 - same fallback as image_processing_node
            notes.append(f'rectification DISABLED: {e}')
    gains = None
    if apply_color:
        path = calib_io.resolve(calib_dir, color_file, calib_io.COLOR_NPZ_FILE)
        try:
            g = calib_io.load_color_gains(path)
            if g.shape[:2] != (size[1], size[0]):
                raise ValueError(f'gains are {g.shape[1]}x{g.shape[0]}, images '
                                 f'{size[0]}x{size[1]} - redo the colour calibration')
            gains = cv2.remap(g, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
            notes.append(f'colour gains from {path}')
        except Exception as e:  # noqa: BLE001
            notes.append(f'colour correction OFF: {e}')
    info, note = _camera_info(calib_dir, info_file, *size)
    notes.append(note)
    return map_x, map_y, gains, info, notes


def write(path, map_x, map_y, gains, info):
    h, w = map_x.shape
    d = np.asarray(info['D'], np.float64).ravel()
    model = str(info.get('distortion_model', 'plumb_bob')).encode()[:32].ljust(32, b'\0')
    with open(str(path), 'wb') as f:
        f.write(b'MRCT' + struct.pack('<4I', 1, w, h, 1 if gains is not None else 0))
        f.write(struct.pack('<2I', int(info['width']), int(info['height'])) + model)
        f.write(struct.pack('<I', len(d)) + d.astype('<f8').tobytes())
        for key, n in (('K', 9), ('R', 9), ('P', 12)):
            f.write(np.asarray(info[key], np.float64).ravel()[:n].astype('<f8').tobytes())
        f.write(np.ascontiguousarray(map_x, '<f4').tobytes())
        f.write(np.ascontiguousarray(map_y, '<f4').tobytes())
        if gains is not None:
            f.write(np.ascontiguousarray(gains, '<f4').tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--calib-dir', default=calib_io.DEFAULT_CAMERA_CALIB_DIR)
    ap.add_argument('--alpha', type=float, default=-1.0)
    ap.add_argument('--no-color', action='store_true')
    ap.add_argument('--no-rectify', action='store_true')
    a = ap.parse_args()
    mx, my, g, info, notes = build(a.width, a.height, a.calib_dir, alpha=a.alpha,
                                   apply_color=not a.no_color, apply_rectify=not a.no_rectify)
    write(a.out, mx, my, g, info)
    print('\n'.join(notes + [f'wrote {a.out}']))


if __name__ == '__main__':
    main()
