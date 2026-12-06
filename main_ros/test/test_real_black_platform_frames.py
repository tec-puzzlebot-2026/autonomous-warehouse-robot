"""Robot-camera frames of the black platform against white and gray floors."""

from pathlib import Path

import cv2
import pytest

from main_ros.manipulation.control_forklift.classical_face import (
    black_platform_visible, find_front_face,
)
from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
from main_ros.manipulation.real_pick_trial_core import classify_trial_support
from test_classical_face import CONFIG, measure


FIXTURES = Path(__file__).parent / 'fixtures'


@pytest.mark.parametrize('name', (
    'face_black_white_real.png',
    'face_black_grey_far_real.png',
    'face_black_grey_near_real.png',
))
def test_real_black_platform_reaches_fixed_50_mm_support(name):
    image = cv2.imread(str(FIXTURES / name))
    cfg = PickConfig.load(CONFIG)
    assert black_platform_visible(image, find_front_face(image, cfg))
    measured, _ = measure(image)
    assert 45 <= measured.support_z_mm <= 55
    assert measured.support_visual == 'black_base'
    assert classify_trial_support(measured.support_z_mm, measured.support_visual) == (
        'black_base', 50.0)


def test_real_floor_frame_stays_at_zero_without_platform():
    image = cv2.imread(str(FIXTURES / 'face_floor_white_real.png'))
    cfg = PickConfig.load(CONFIG)
    assert not black_platform_visible(image, find_front_face(image, cfg))
    measured, _ = measure(image)
    assert abs(measured.support_z_mm) <= 5
    assert classify_trial_support(measured.support_z_mm, measured.support_visual) == (
        'floor', 0.0)


def test_gray_floor_below_real_floor_pallet_does_not_look_like_platform():
    image = cv2.imread(str(FIXTURES / 'face_floor_white_real.png'))
    image[410:, :] = (80, 80, 80)
    cfg = PickConfig.load(CONFIG)
    assert not black_platform_visible(image, find_front_face(image, cfg))
    measured, _ = measure(image)
    assert classify_trial_support(measured.support_z_mm, measured.support_visual) == (
        'floor', 0.0)


def test_red_line_cannot_become_black_platform_when_blue_feet_are_occluded():
    image = cv2.imread(str(FIXTURES / 'face_black_grey_near_real.png'))
    image[370:375, 230:390] = (0, 0, 220)
    cfg = PickConfig.load(CONFIG)
    assert not black_platform_visible(image, find_front_face(image, cfg))
