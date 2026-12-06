"""The trial must only choose a level from complete, stable physical measures."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from main_ros.manipulation.real_pick_trial_core import (BoxMeasure, StableBox, StableClassicalFace,
                                                        StableFloorFace,
                                                        classical_support_level,
                                                        floor_face_plausible, floor_support_height_mm,
                                                        floor_support_valid,
                                                        verified_insert_level_mm,
                                                        camera_intrinsics, choose_level, detector_frame_is_fresh,
                                                        measure_box, return_error,
                                                        snapshot_unchanged)


CAMERA = np.array([[0, 0, 1, .1], [-1, 0, 0, 0], [0, -1, 0, .1], [0, 0, 0, 1]], float)


def test_full_box_measures_floor_height_and_distance():
    # 120 mm tall and 120 mm wide; IR sees its front at x=0.4 m.
    box = measure_box((240, 213.333, 400, 373.333), (640, 480),
                      (400, 400, 320, 240), CAMERA, 300, .1)
    assert box.bottom_z_mm == pytest.approx(0, abs=.01)
    assert box.height_mm == pytest.approx(120, abs=.01)
    assert box.forward_m == pytest.approx(.4)
    assert box.width_m == pytest.approx(.12)
    assert choose_level(box.bottom_z_mm, 0) == 'floor'


def test_first_shelf_and_ambiguous_height():
    box = measure_box((240, 186.667, 400, 346.667), (640, 480),
                      (400, 400, 320, 240), CAMERA, 300, .1)
    assert box.bottom_z_mm == pytest.approx(20, abs=.01)
    assert choose_level(box.bottom_z_mm, 0) == 'first'
    assert choose_level(10, 0) is None


def test_floor_support_clamps_only_one_mm_below_zero():
    assert floor_support_valid(0)
    assert floor_support_valid(2)
    assert floor_support_valid(2.2)
    assert floor_support_valid(3)
    assert floor_support_valid(-1)
    assert floor_support_height_mm(-.6) == 0
    assert floor_support_height_mm(1.2) == 1.2
    assert not floor_support_valid(-1.01)
    assert not floor_support_valid(3.01)
    assert floor_support_height_mm(20) is None
    assert floor_support_height_mm(float('nan')) is None


def test_final_visual_check_keeps_floor_insertion_at_exactly_zero():
    assert verified_insert_level_mm(2.2, 0.0) == 0.0
    assert verified_insert_level_mm(-0.6, 0.0) == 0.0
    assert verified_insert_level_mm(80.5, 80.0) == 80.5
    with pytest.raises(ValueError):
        verified_insert_level_mm(5.0, 0.0)
    with pytest.raises(ValueError):
        verified_insert_level_mm(2.0, 10.0)


def test_cropped_box_cannot_select_level():
    with pytest.raises(ValueError):
        measure_box((0, 200, 400, 370), (640, 480),
                    (400, 400, 320, 240), CAMERA, 300, .1)


def test_one_complete_measurement_is_enough_and_expires():
    stable = StableBox()
    sample = BoxMeasure(0, 120, .3, 0, .12)
    stable.add(1.2, sample)
    assert stable.value(1.2) == sample
    assert stable.value(4.3) is None
    stable.clear()
    assert stable.value(1.2) is None


def test_floor_face_needs_five_consistent_stationary_frames():
    stable = StableFloorFace()
    pose = (0.0, 0.0, 0.0)
    for index, forward in enumerate((.340, .342, .341, .343)):
        assert stable.add(index * .1, pose, BoxMeasure(11, 108, forward, .002, .12), .018) is None
    result = stable.add(.4, pose, BoxMeasure(11, 108, .341, .002, .12), .018)
    assert result.forward_m == pytest.approx(.341)
    assert result.support_z_mm == 0.0


def test_floor_face_restarts_on_motion_or_distance_jump():
    stable = StableFloorFace()
    sample = BoxMeasure(11, 108, .341, .002, .12)
    for index in range(4):
        assert stable.add(index * .1, (0, 0, 0), sample, .018) is None
    assert stable.add(.4, (.006, 0, 0), sample, .018) is None
    assert len(stable.samples) == 1
    for index in range(4):
        stable.add(.5 + index * .1, (.006, 0, 0), sample, .018)
    assert stable.add(.9, (.006, 0, 0), BoxMeasure(11, 108, .365, .002, .12), .018) is None
    assert len(stable.samples) == 1


def test_classical_face_accepts_five_matching_valid_frames_with_gaps():
    stable = StableClassicalFace()
    pose = (0., 0., 0.)
    readings = ((.301, 80.2), (.300, 81.0), (.302, 79.7), (.299, 80.5), (.300, 80.1))
    for index, (forward, support) in enumerate(readings):
        result = stable.add(index * 1.5, pose,
                            BoxMeasure(support + 20, 119, forward, .002, .12, support), .018)
        if index < 4:
            assert result is None
    assert result.forward_m == pytest.approx(.300)
    assert result.support_z_mm == pytest.approx(80.2)


def test_classical_face_restarts_after_movement_height_change_or_expiry():
    stable = StableClassicalFace()
    sample = BoxMeasure(100, 120, .300, .002, .12, 80)
    for index in range(4):
        assert stable.add(index * .5, (0, 0, 0), sample, .018) is None
    assert stable.add(2, (0, 0, 0), BoxMeasure(120, 120, .300, .002, .12, 100), .018) is None
    assert len(stable.samples) == 1
    assert stable.add(3, (.01, 0, 0), sample, .018) is None
    assert len(stable.samples) == 1
    assert stable.add(12, (.01, 0, 0), sample, .018) is None
    assert len(stable.samples) == 1


def test_floor_only_mode_rejects_raised_face_height():
    assert floor_face_plausible(BoxMeasure(8.2, 108, .33, .005, .12), 20)
    assert not floor_face_plausible(BoxMeasure(25.8, 108, .33, .005, .12), 20)


def test_classical_level_keeps_floor_and_first_shelf_available():
    assert classical_support_level(-.6, 20) == 'floor'
    assert classical_support_level(1.2, 20) == 'floor'
    assert classical_support_level(2.2, 20) == 'floor'
    assert classical_support_level(20, 20) == 'first'
    assert classical_support_level(35, 20) is None


def test_slow_inference_is_allowed_but_old_queued_image_is_not():
    assert detector_frame_is_fresh(102.0, 100.2, 1700)
    assert not detector_frame_is_fresh(103.0, 100.2, 1700)
    assert not detector_frame_is_fresh(104.1, 100.2, 5000)
    assert not detector_frame_is_fresh(102.0, 102.2, 500)


def test_latched_measurement_requires_stationary_base_and_unchanged_ir():
    assert snapshot_unchanged((0, 0, 0), (.005, 0, math.radians(1)), 250, 258)
    assert not snapshot_unchanged((0, 0, 0), (.02, 0, 0), 250, 250)
    assert not snapshot_unchanged((0, 0, 0), (0, 0, 0), 250, 270)


def test_rectified_box_uses_projection_matrix_not_raw_intrinsics():
    info = SimpleNamespace(k=[400, 0, 320, 0, 400, 240, 0, 0, 1],
                           p=[420, 0, 315, 0, 0, 420, 238, 0, 0, 0, 1, 0])
    assert camera_intrinsics(info, True) == (420, 420, 315, 238)
    assert camera_intrinsics(info, False) == (400, 400, 320, 240)


def test_return_error_wraps_heading():
    distance, heading = return_error((0, 0, math.radians(179)),
                                     (.01, .02, math.radians(-179)))
    assert distance == pytest.approx(math.hypot(.01, .02))
    assert math.degrees(heading) == pytest.approx(2)
