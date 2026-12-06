"""Regression checks for the measured blue pallet on the floor."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from main_ros.manipulation.control_forklift.classical_face import (
    find_front_face, measure_classical_face,
)
from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
from main_ros.manipulation.real_pick_trial_core import (classical_support_level,
                                                        floor_face_plausible, floor_support_valid,
                                                        verified_insert_level_mm)


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "config" / "forklift" / "pick_real_10cm_classical_trial.json"
IMAGE = Path(__file__).parent / "fixtures" / "face_floor.png"
CURRENT_IMAGE = Path(__file__).parent / "fixtures" / "face_floor_current.png"
CLOSE_IMAGE = Path(__file__).parent / "fixtures" / "face_floor_close.png"
INTRINSICS = (256.978, 256.97833, 314.76299, 224.37)


def camera_pose(cfg):
    x, y, z, w = cfg.static_transforms["camera_optical_frame"]["rotation"]
    pose = np.eye(4)
    pose[:3, :3] = [
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ]
    pose[:3, 3] = cfg.static_transforms["camera_optical_frame"]["translation"]
    return pose


def floor_image():
    image = cv2.imread(str(IMAGE))
    assert image is not None
    return image


def measure(image):
    cfg = PickConfig.load(CONFIG)
    return measure_classical_face(image, INTRINSICS, camera_pose(cfg), cfg)


@pytest.mark.parametrize("image_path", (IMAGE, CURRENT_IMAGE))
def test_measured_floor_face_matches_tape_distance_and_support_height(image_path):
    image = cv2.imread(str(image_path))
    assert image is not None
    measured, edges = measure(image)
    # Tip-to-face 15.5 cm + measured 17.991809 cm fork reach.
    assert abs(measured.forward_m - .33491809) < .01
    assert 0 <= measured.support_z_mm <= 2
    assert floor_support_valid(measured.support_z_mm)
    cfg = PickConfig.load(CONFIG)
    assert cfg.insert_height_mm(
        verified_insert_level_mm(measured.support_z_mm, 0.0)) == 0.0
    assert abs(measured.height_mm - 120) < 25
    assert edges.right - edges.left >= 110


def test_raised_support_changes_height_without_changing_box_width():
    original = floor_image()
    cfg = PickConfig.load(CONFIG)
    pose = camera_pose(cfg)
    base_forward = measure(original)[0].forward_m
    fx, fy, cx, cy = INTRINSICS

    def lift_pixel(u, v):
        ray = pose[:3, :3] @ np.array([(u - cx) / fx, (v - cy) / fy, 1.])
        point = pose[:3, 3] + (base_forward - pose[0, 3]) * ray / ray[0]
        point[2] += .020
        optical = pose[:3, :3].T @ (point - pose[:3, 3])
        return [fx * optical[0] / optical[2] + cx,
                fy * optical[1] / optical[2] + cy]

    source = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]])
    destination = np.float32([lift_pixel(u, v) for u, v in source])
    image = cv2.warpPerspective(original,
                                cv2.getPerspectiveTransform(source, destination),
                                (640, 480), borderMode=cv2.BORDER_REPLICATE)
    measured, _ = measure(image)
    on_floor, _ = measure(original)
    assert 18 < measured.support_z_mm - on_floor.support_z_mm < 22
    assert abs(measured.width_m - on_floor.width_m) < .004
    assert not floor_support_valid(measured.support_z_mm)
    assert classical_support_level(measured.support_z_mm, cfg.first_level_mm) == 'first'
    assert cfg.insert_height_mm(measured.support_z_mm) > measured.support_z_mm
    face_only, _ = measure_classical_face(image, INTRINSICS, pose, cfg, require_feet=False)
    assert not floor_face_plausible(face_only, cfg.pallet_height_mm)


def test_close_floor_image_measures_connected_blue_base_below_wide_lid():
    image = cv2.imread(str(CLOSE_IMAGE))
    assert image is not None
    measured, edges = measure(image)
    assert edges.right < 380  # Lid projects farther right than the front face.
    assert abs(measured.support_z_mm) <= 5
    assert abs(measured.forward_m - .313) < .01
    assert measured.support_visual is None


def test_solid_blue_base_across_all_three_zones_measures_floor():
    image = cv2.imread(str(CLOSE_IMAGE))
    assert image is not None
    # A pallet can be one continuous blue piece all the way to its lower edge.
    cv2.rectangle(image, (262, 363), (370, 375), (69, 34, 29), -1)
    measured, _ = measure(image)
    assert abs(measured.support_z_mm) <= 5
    assert abs(measured.forward_m - .313) < .01


def test_missing_center_blue_zone_rejects_measurement():
    image = floor_image()
    image[351:370, 300:318] = (145, 145, 145)
    with pytest.raises(ValueError, match="tres zonas"):
        measure(image)


def test_latched_floor_can_recheck_face_when_blue_base_is_hidden():
    image = floor_image()
    image[351:370, 300:318] = (145, 145, 145)
    cfg = PickConfig.load(CONFIG)
    measured, _ = measure_classical_face(image, INTRINSICS, camera_pose(cfg), cfg,
                                         require_feet=False)
    assert measured.support_z_mm is None
    assert .32 < measured.forward_m < .34
    assert floor_face_plausible(measured, cfg.pallet_height_mm)


def test_front_edge_excludes_lid_and_stripe_insets():
    edges = find_front_face(floor_image(), PickConfig.load(CONFIG))
    assert edges.top >= 268
    assert edges.bottom >= 352
    assert edges.left <= 253 and edges.right >= 364


def test_missing_face_and_invalid_camera_reject_measurement():
    blank = np.full((480, 640, 3), 105, np.uint8)
    with pytest.raises(ValueError):
        measure(blank)
    cfg = PickConfig.load(CONFIG)
    with pytest.raises(ValueError, match="Calibración"):
        measure_classical_face(floor_image(), (0, *INTRINSICS[1:]),
                               camera_pose(cfg), cfg)


def test_floor_insertion_is_at_zero():
    cfg = PickConfig.load(CONFIG)
    assert cfg.insert_height_mm(cfg.floor_level_mm) == 0
    assert cfg.insert_height_mm(cfg.floor_level_mm) + cfg.lift_travel_mm == 31
    assert cfg.insertion_depth_m == .0999


def test_measured_support_uses_clearance_only_above_the_floor():
    cfg = PickConfig.load(CONFIG)
    assert cfg.insert_height_mm(0) == 0
    assert cfg.insert_height_mm(80) == pytest.approx(83.6)
    assert cfg.insert_height_mm(80) + cfg.lift_travel_mm == pytest.approx(114.6)
    assert cfg.insert_height_mm(211.4) + cfg.lift_travel_mm == pytest.approx(246.0)
    with pytest.raises(ValueError, match='carrera'):
        cfg.insert_height_mm(212)
