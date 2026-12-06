"""Actual robot-camera frames of the red rack with a QR on the box face."""

from pathlib import Path

import cv2
import pytest

from main_ros.manipulation.control_forklift.classical_face import (
    measure_classical_face, qr_rack_face,
)
from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
from main_ros.manipulation.real_pick_trial_core import classify_trial_support
from test_classical_face import CONFIG, INTRINSICS, camera_pose


FIXTURES = Path(__file__).parent / 'fixtures'


@pytest.mark.parametrize('name', (
    'face_rack_qr_near_real.png',
    'face_rack_qr_offset_real.png',
))
def test_rack_qr_and_lower_red_rail_select_fixed_20_mm(name):
    image = cv2.imread(str(FIXTURES / name))
    cfg = PickConfig.load(CONFIG)
    assert qr_rack_face(image) is not None
    measured, _ = measure_classical_face(image, INTRINSICS, camera_pose(cfg), cfg)
    assert 15 <= measured.support_z_mm <= 25
    assert measured.support_visual == 'red_line'
    assert classify_trial_support(measured.support_z_mm, measured.support_visual) == (
        'rack', 20.0)


def test_rack_far_frame_does_not_create_pick_goal():
    image = cv2.imread(str(FIXTURES / 'face_rack_qr_far_real.png'))
    cfg = PickConfig.load(CONFIG)
    assert qr_rack_face(image) is None
    with pytest.raises(ValueError):
        measure_classical_face(image, INTRINSICS, camera_pose(cfg), cfg)


def test_qr_without_lower_red_rail_cannot_select_rack():
    image = cv2.imread(str(FIXTURES / 'face_rack_qr_near_real.png'))
    image[362:380, :] = (90, 90, 90)
    cfg = PickConfig.load(CONFIG)
    with pytest.raises(ValueError, match='línea roja'):
        measure_classical_face(image, INTRINSICS, camera_pose(cfg), cfg)


def test_qr_and_rail_without_blue_pallet_cannot_select_rack():
    image = cv2.imread(str(FIXTURES / 'face_rack_qr_near_real.png'))
    image[352:366, 260:390] = (90, 90, 90)
    cfg = PickConfig.load(CONFIG)
    with pytest.raises(ValueError, match='patas azules'):
        measure_classical_face(image, INTRINSICS, camera_pose(cfg), cfg)
