"""The physical trial uses fixed levels and refuses conflicting visual evidence."""

import cv2
import numpy as np
import pytest
from pathlib import Path

from main_ros.manipulation.control_forklift.classical_face import (
    FaceEdges, detect_support_visual,
)
from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
from main_ros.manipulation.real_pick_trial_core import (
    BoxMeasure, StableClassicalFace, classify_trial_support,
    valid_trial_goal_support, verified_trial_support,
)
from test_classical_face import (INTRINSICS, camera_pose, floor_image, measure)


def test_three_levels_snap_to_fixed_support_goals():
    assert classify_trial_support(-5, None) == ('floor', 0.0)
    assert classify_trial_support(4.9, None) == ('floor', 0.0)
    assert classify_trial_support(16, 'red_line') == ('rack', 20.0)
    assert classify_trial_support(54, 'black_base') == ('black_base', 50.0)
    assert classify_trial_support(49, None) == ('black_base', 50.0)
    assert verified_trial_support(18, 'red_line', 20) == 20
    assert verified_trial_support(48, 'black_base', 50) == 50
    assert verified_trial_support(49, None, 50) == 50


@pytest.mark.parametrize('height,visual', [
    (5.1, None), (10, None), (20, None), (20, 'black_base'),
    (35, 'red_line'), (50, 'red_line'), (50, 'ambiguous'),
    (0, 'black_base'), (20, 'ambiguous'), (float('nan'), 'red_line'),
])
def test_unknown_or_conflicting_support_never_selects_a_goal(height, visual):
    assert classify_trial_support(height, visual) is None
    with pytest.raises(ValueError):
        verified_trial_support(height, visual, 20)


def test_final_image_cannot_switch_from_rack_to_black_base():
    with pytest.raises(ValueError):
        verified_trial_support(50, 'black_base', 20)


def test_fixed_supports_use_existing_fork_tip_compensation():
    config = PickConfig.load(Path(__file__).parents[1] / 'config' / 'forklift' /
                             'pick_real_10cm_classical_trial.json')
    assert [config.insert_height_mm(goal) for goal in (0, 20, 50)] == [0, 23.6, 53.6]


@pytest.mark.parametrize('height,mark,expected', [
    (20, 'red_line', ('rack', 20.0)),
    (50, 'black_base', ('black_base', 50.0)),
    (20, None, None),
    (50, None, ('black_base', 50.0)),
    (20, 'black_base', None),
    (50, 'red_line', None),
])
def test_complete_camera_image_needs_matching_height_and_support_mark(height, mark, expected):
    """A platform edge must not replace the box bottom in the face detector."""
    config = PickConfig.load(Path(__file__).parents[1] / 'config' / 'forklift' /
                             'pick_real_10cm_classical_trial.json')
    pose = camera_pose(config)
    source_image = floor_image()
    forward = measure(source_image)[0].forward_m
    fx, fy, cx, cy = INTRINSICS

    def raised_pixel(u, v):
        ray = pose[:3, :3] @ np.array([(u-cx)/fx, (v-cy)/fy, 1.])
        point = pose[:3, 3] + (forward-pose[0, 3]) * ray / ray[0]
        point[2] += height / 1000
        optical = pose[:3, :3].T @ (point-pose[:3, 3])
        return [fx*optical[0]/optical[2]+cx, fy*optical[1]/optical[2]+cy]

    source = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]])
    destination = np.float32([raised_pixel(u, v) for u, v in source])
    image = cv2.warpPerspective(source_image,
                                cv2.getPerspectiveTransform(source, destination),
                                (640, 480), borderMode=cv2.BORDER_REPLICATE)
    if mark:
        row = 360 if height == 20 else 338
        image[row:row+12, 245:380] = ((0, 0, 220) if mark == 'red_line'
                                      else (20, 20, 20))
    measured, _ = measure(image)
    assert abs(measured.support_z_mm-height) < 2
    assert measured.support_visual == mark
    assert classify_trial_support(measured.support_z_mm, measured.support_visual) == expected


@pytest.mark.parametrize('height,valid', [
    (0, True), (20, True), (50, True), (21, False), (49, False),
    (float('nan'), False),
])
def test_trial_goal_accepts_only_exact_fixed_supports(height, valid):
    assert valid_trial_goal_support(height) is valid


def test_visual_mark_must_be_under_the_blue_pallet_base():
    frame = np.full((160, 200, 3), 220, np.uint8)
    edges = FaceEdges(50, 40, 150, 95)
    contacts = {name: (30, 0, x, 100) for name, x in
                [('left', 60), ('middle', 100), ('right', 140)]}
    frame[104:108, 42:158] = (0, 0, 220)
    assert detect_support_visual(frame, edges, contacts) == 'red_line'
    frame[104:108, 42:158] = (220, 220, 220)
    frame[104:117, 42:158] = (20, 20, 20)
    assert detect_support_visual(frame, edges, contacts) == 'black_base'
    frame[104:108, 42:158] = (0, 0, 220)
    assert detect_support_visual(frame, edges, contacts) == 'ambiguous'
    frame[:] = 220
    frame[60:75, 42:158] = (0, 0, 220)
    assert detect_support_visual(frame, edges, contacts) is None
    frame[:] = 20
    assert detect_support_visual(frame, edges, contacts) is None


def test_stable_measurement_restarts_when_visual_class_changes():
    stable = StableClassicalFace()
    pose = (0, 0, 0)
    rack = BoxMeasure(40, 120, .3, 0, .12, 20, 'red_line')
    black = BoxMeasure(40, 120, .3, 0, .12, 20, 'black_base')
    for i in range(4):
        assert stable.add(i*.1, pose, rack, .018) is None
    assert stable.add(.4, pose, black, .018) is None
    assert len(stable.samples) == 1


def test_stable_black_base_can_keep_valid_height_when_dark_mark_flickers():
    stable = StableClassicalFace()
    pose = (0, 0, 0)
    for i, mark in enumerate((None, 'black_base', None, None, 'black_base')):
        value = BoxMeasure(70, 120, .3, 0, .12, 49.5 + .2*i, mark)
        result = stable.add(i*.2, pose, value, .018)
        if i < 4:
            assert result is None
        else:
            assert result is not None
            assert classify_trial_support(result.support_z_mm, result.support_visual) == ('black_base', 50.0)
