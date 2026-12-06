"""The real robot's QR codes: frames of its 640x480 image_raw (a WALNUT-04 box on the
rack, near, mid-way and far), decoded with pyzbar alone, as on the Jetson, where
zxing-cpp does not build and OpenCV 4.2 has no QR decoder. Also the move of the
corners from the raw image into image_rect's pixels."""
# Author: Raymundo Gomez

from pathlib import Path

import cv2
import numpy as np
import pytest

from main_ros.vision.qr import decode as D

FIXTURES = Path(__file__).parent / 'fixtures'
FRAMES = ('qr_real_raw_near.png', 'qr_real_raw_mid.png', 'qr_real_raw_far.png')
COMPANIES = {'WALNUT-04': 'walnut'}


@pytest.mark.skipif(D.pyzbar is None, reason='pyzbar not installed')
@pytest.mark.parametrize('name', FRAMES)
def test_pyzbar_alone_reads_the_real_codes(name, monkeypatch):
    monkeypatch.setattr(D, 'zxingcpp', None)            # the Jetson
    frame = cv2.imread(str(FIXTURES / name))
    assert frame is not None, f'{name} missing (git-ignored png?)'
    codes = D.decode_qr(frame, D.make_detectors(), companies=COMPANIES)
    assert [c['raw'] for c in codes] == ['WALNUT-04']
    corners = np.asarray(codes[0]['corners'])
    side = np.linalg.norm(corners[1] - corners[0])
    assert 15 < side < 120                               # px: the code, not the frame
    # zxing's winding (top-left, top-right, bottom-right, bottom-left), which qr_face's
    # IPPE_SQUARE needs: left of the second corner, above the fourth
    assert corners[0][0] < corners[1][0] and corners[0][1] < corners[3][1]
    assert corners[2][0] > corners[3][0] and corners[2][1] > corners[1][1]


def test_clockwise_order_from_any_start():
    square = [[10, 10], [10, 50], [50, 50], [50, 10]]    # pyzbar: counter-clockwise
    for k in range(4):
        out = D._clockwise(np.roll(square, k, axis=0))
        assert out.tolist() == [[10, 10], [50, 10], [50, 50], [10, 50]]


@pytest.mark.skipif(D.pyzbar is None, reason='pyzbar not installed')
def test_the_old_pyzbar_scales_alone_missed_them(monkeypatch):
    """Plain gray at x1-x3 (the reader before the ladder) reads at most one frame."""
    monkeypatch.setattr(D, 'zxingcpp', None)
    plain = tuple((s, 0, 'gray') for s in (1, 2, 3))
    read = 0
    for name in FRAMES:
        gray = cv2.cvtColor(cv2.imread(str(FIXTURES / name)), cv2.COLOR_BGR2GRAY)
        read += bool(D._zbar([gray], ladder=plain))
    assert read <= 1


def test_raw_corners_land_where_the_rectified_image_shows_them():
    k = np.array([[300., 0, 320], [0, 300., 240], [0, 0, 1]])
    d = np.array([-0.30, 0.09, 0.0, 0.0, -0.01])
    p = np.array([[257., 0, 322, 0], [0, 257., 238, 0], [0, 0, 1, 0]])
    rect = np.array([[100., 80], [160, 82], [158, 140], [98, 138]])
    # where those rectified pixels sit in the distorted raw image
    rays = np.c_[(rect[:, 0] - 322) / 257., (rect[:, 1] - 238) / 257., np.ones(4)]
    raw, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), k, d)
    back = D.raw_to_rect(raw.reshape(-1, 2).tolist(), k.ravel(), d, np.zeros(9), p.ravel())
    assert np.allclose(back, rect, atol=0.2)
    assert D.raw_to_rect([], k.ravel(), d, np.eye(3).ravel(), p.ravel()) == []
