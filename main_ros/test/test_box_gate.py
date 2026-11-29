"""The box detectors' gate (no model needed): a confident detection whose middle is
carton-coloured is a box; a white wall or an ArUco marker is not.

Run:  cd main_ros && python3 -m pytest test/test_box_gate.py -v
"""
# Author: Raymundo Gomez

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from main_ros.vision.boxes import near_box as nb  # noqa: E402

CARTON = (60, 140, 200)          # BGR: cardboard brown


def frame():
    img = np.full((480, 640, 3), 245, np.uint8)               # white wall
    img[200:340, 100:220] = CARTON                            # the box
    img[240:280, 140:180] = 0                                 # its QR code (black)
    img[100:180, 400:480] = 255                               # an ArUco: white ...
    img[115:165, 415:465] = 0                                 # ... and black
    return img


def detector(**s):
    det = nb.NearBoxDetector.__new__(nb.NearBoxDetector)
    det.s = dict(nb.DEFAULTS, **s)
    return det


def test_only_the_carton_passes_the_colour_gate():
    img = frame()
    dets = [{'cls': 0, 'conf': 0.95, 'box': [100, 200, 220, 340]},     # box (QR in the middle)
            {'cls': 0, 'conf': 0.95, 'box': [300, 50, 620, 460]},      # white wall
            {'cls': 0, 'conf': 0.95, 'box': [400, 100, 480, 180]}]     # ArUco
    kept = detector(min_color_fraction=0.15)._gate(img, dets)
    assert [d['box'][0] for d in kept] == [100]


def test_low_confidence_is_dropped_and_the_gate_can_be_off():
    img = frame()
    dets = [{'cls': 0, 'conf': 0.5, 'box': [100, 200, 220, 340]},
            {'cls': 0, 'conf': 0.95, 'box': [300, 50, 620, 460]}]
    assert detector(conf=0.9, min_color_fraction=0.15)._gate(img, dets) == []
    assert len(detector(conf=0.4, min_color_fraction=0.0)._gate(img, dets)) == 2


def test_low_confidence_detections_are_listed_as_weak_with_the_best_conf():
    """A box the model sees at 45 % (under conf 0.6): not a box, but listed apart as a
    weak one, and the frame's best_conf says how close the model came."""
    img = frame()
    det = detector(conf=0.6, low_conf=0.3, min_color_fraction=0.15)
    dets = [{'cls': 0, 'conf': 0.45, 'box': [100, 200, 220, 340]}]
    assert det._gate(img, dets) == []
    assert [b[:4] for b in det.weak_boxes] == [[100, 200, 220, 340]]
    assert det.weak_boxes[0][4] == 0.45
    assert det.dropped['best_conf'] == 0.45 and det.dropped['low_conf'] == 1
    assert nb.conf_floor(det.s) == 0.3


def test_a_big_camera_image_is_shrunk_by_averaging():
    """1920 x 1440 into the 640 net: INTER_AREA (no aliasing), as a 640 camera would see."""
    import cv2
    rng = np.random.default_rng(0)
    big = rng.integers(0, 255, (1440, 1920, 3), dtype=np.uint8)
    s = dict(nb.DEFAULTS, roi=[0, 0, 640, 480], frame=[640, 480], net=[640, 640])
    blob, meta = nb.preprocess(big, s)
    area = cv2.resize(big, (640, 480), interpolation=cv2.INTER_AREA)
    top = int(meta['pad'][1])
    got = (blob[0].transpose(1, 2, 0)[top:top + 480, :, ::-1] * 255.0).round().astype(np.uint8)
    assert np.abs(got.astype(int) - area.astype(int)).max() <= 1
