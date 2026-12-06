"""Geometry and decisions for the standalone physical pick trial (no ROS)."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

FLOOR_SUPPORT_MAX_MM = 3.0
FLOOR_SUPPORT_MIN_MM = -1.0
FIRST_LEVEL_TOLERANCE_MM = 7.0


@dataclass(frozen=True)
class BoxMeasure:
    bottom_z_mm: float
    height_mm: float
    forward_m: float
    lateral_m: float
    width_m: float
    support_z_mm: Optional[float] = None
    support_visual: Optional[str] = None


def classify_trial_support(support_z_mm, visual, first_level_mm=20.0,
                           black_base_mm=50.0, tolerance_mm=5.0):
    """Choose a fixed level by its measured height, with explicit marks taking priority.

    The black platform can disappear into the dark floor in a camera frame. Its
    50 mm height is therefore a fallback when there is no contradictory mark.
    Absence of a mark alone must never turn an elevated pallet into floor.
    """
    if support_z_mm is None or not math.isfinite(support_z_mm):
        return None
    if visual == 'red_line':
        return (('rack', float(first_level_mm))
                if abs(support_z_mm-first_level_mm) <= tolerance_mm else None)
    if visual == 'black_base':
        return (('black_base', float(black_base_mm))
                if abs(support_z_mm-black_base_mm) <= tolerance_mm else None)
    if visual is not None:
        return None
    if abs(support_z_mm) <= tolerance_mm:
        return ('floor', 0.0)
    if abs(support_z_mm-black_base_mm) <= tolerance_mm:
        return ('black_base', float(black_base_mm))
    return None


def valid_trial_goal_support(support_mm, first_level_mm=20.0, black_base_mm=50.0):
    """The trial sends canonical levels, never a raw camera measurement."""
    return (support_mm is not None and math.isfinite(support_mm) and
            support_mm in (0.0, float(first_level_mm), float(black_base_mm)))


def verified_trial_support(measured_support_mm, visual, expected_support_mm,
                           first_level_mm=20.0, black_base_mm=50.0):
    """Keep the original fixed goal after a new agreeing camera observation."""
    result = classify_trial_support(measured_support_mm, visual, first_level_mm,
                                    black_base_mm)
    if result is None or result[1] != expected_support_mm:
        raise ValueError('el apoyo visual o su altura cambió antes de la toma')
    return result[1]


def measure_box(bounds, frame_size, intrinsics, camera_pose, ir_mm, ir_offset_m):
    """Intersect visible box edges with the IR-measured front plane."""
    x1, y1, x2, y2 = [float(v) for v in bounds]
    width, height = frame_size
    fx, fy, cx, cy = [float(v) for v in intrinsics]
    if (not all(map(math.isfinite, (x1, y1, x2, y2, fx, fy, cx, cy, ir_mm)))
            or not (3 < x1 < x2 < width-3 and 3 < y1 < y2 < height-3)
            or fx <= 0 or fy <= 0 or not 120 <= ir_mm <= 800):
        raise ValueError("caja recortada, cámara o IR inválido")
    forward = ir_offset_m + ir_mm / 1000.0
    origin = np.asarray(camera_pose[:3, 3], dtype=float)
    rot = np.asarray(camera_pose[:3, :3], dtype=float)
    if not np.isfinite(origin).all() or not np.isfinite(rot).all():
        raise ValueError("transformación de cámara inválida")

    def point(u, v):
        ray = rot @ np.array([(u-cx)/fx, (v-cy)/fy, 1.0])
        if ray[0] <= .05 or forward <= origin[0]:
            raise ValueError("la caja no está delante de la cámara")
        return origin + (forward-origin[0]) / ray[0] * ray

    u = (x1+x2)/2.0
    top, bottom = point(u, y1), point(u, y2)
    left, right = point(x1, (y1+y2)/2), point(x2, (y1+y2)/2)
    result = BoxMeasure(bottom[2]*1000, (top[2]-bottom[2])*1000,
                        forward, bottom[1], abs(left[1]-right[1]))
    if result.height_mm <= 0 or not all(map(math.isfinite, (result.bottom_z_mm,
            result.height_mm, result.forward_m, result.lateral_m, result.width_m))):
        raise ValueError("altura de caja inválida")
    return result


def choose_level(bottom_z_mm, floor_z_mm, first_level_mm=20.0, tolerance_mm=7.0):
    """Return floor/first only when the bottom clearly matches a known shelf."""
    delta = bottom_z_mm - floor_z_mm
    if abs(delta) <= tolerance_mm:
        return "floor"
    if abs(delta-first_level_mm) <= tolerance_mm:
        return "first"
    return None


def floor_support_height_mm(support_z_mm, tolerance_mm=FLOOR_SUPPORT_MAX_MM,
                            negative_tolerance_mm=-FLOOR_SUPPORT_MIN_MM):
    """Map only a small negative floor reading to zero; retain raw rack heights."""
    if support_z_mm is None or not math.isfinite(support_z_mm):
        return None
    if not -negative_tolerance_mm <= support_z_mm <= tolerance_mm:
        return None
    return max(0.0, support_z_mm)


def floor_support_valid(support_z_mm, tolerance_mm=FLOOR_SUPPORT_MAX_MM):
    """Whether the floor-only trial can use this measured support height."""
    return floor_support_height_mm(support_z_mm, tolerance_mm) is not None


def verified_insert_level_mm(measured_support_mm, expected_support_mm,
                             floor_level_mm=0.0, tolerance_mm=8.0):
    """Preserve a floor goal at zero after the final visual confirmation."""
    if (not math.isfinite(measured_support_mm) or
            not math.isfinite(expected_support_mm) or
            abs(measured_support_mm-expected_support_mm) > tolerance_mm):
        raise ValueError('la altura de apoyo cambió desde la medición guardada')
    if expected_support_mm == floor_level_mm:
        if not floor_support_valid(measured_support_mm):
            raise ValueError('el apoyo ya no corresponde al piso')
        return floor_level_mm
    if floor_support_valid(measured_support_mm):
        raise ValueError('el apoyo cambió a nivel de piso')
    return measured_support_mm


def floor_face_plausible(measure, pallet_height_mm):
    """Reject an elevated face before assuming a floor support without feet."""
    return (-5 <= measure.bottom_z_mm <= pallet_height_mm + 2 and
            math.isfinite(measure.bottom_z_mm))


def classical_support_level(support_z_mm, first_level_mm):
    """Select the measured floor or configured first shelf, never an unknown height."""
    if floor_support_height_mm(support_z_mm) is not None:
        return 'floor'
    if (support_z_mm is not None and math.isfinite(support_z_mm) and
            abs(support_z_mm-first_level_mm) <= FIRST_LEVEL_TOLERANCE_MM):
        return 'first'
    return None


class StableBox:
    """Keep one fully validated observation; safety sensors are checked separately."""

    def __init__(self, max_age_s=3.0):
        self.samples = deque(maxlen=1)
        self.max_age_s = max_age_s

    def clear(self):
        self.samples.clear()

    def add(self, when, measure):
        self.samples.append((when, measure))
        while self.samples and when-self.samples[0][0] > self.max_age_s:
            self.samples.popleft()

    def value(self, now):
        if not self.samples or now-self.samples[-1][0] > self.max_age_s:
            return None
        return self.samples[-1][1]


class StableClassicalFace:
    """Combine matching valid camera readings, even when invalid frames intervene."""

    def __init__(self, count=5, max_age_s=8.0, first_level_mm=20.0,
                 black_base_mm=50.0):
        self.samples = deque(maxlen=count)
        self.count = count
        self.max_age_s = max_age_s
        self.first_level_mm = first_level_mm
        self.black_base_mm = black_base_mm

    def clear(self):
        self.samples.clear()

    def add(self, when, pose, measure, max_spread_m):
        if measure.support_z_mm is None or not math.isfinite(measure.support_z_mm):
            raise ValueError('La altura de apoyo no está medida')
        while self.samples and when-self.samples[0][0] > self.max_age_s:
            self.samples.popleft()
        if self.samples:
            distance, heading = return_error(self.samples[0][1], pose)
            values = [item[2] for item in self.samples]
            if (distance > .005 or heading > math.radians(1) or
                    abs(measure.forward_m-float(np.median([v.forward_m for v in values]))) > max_spread_m or
                    abs(measure.lateral_m-float(np.median([v.lateral_m for v in values]))) > .010 or
                    abs(measure.support_z_mm-float(np.median([v.support_z_mm for v in values]))) > 8 or
                    classify_trial_support(measure.support_z_mm, measure.support_visual,
                                           self.first_level_mm, self.black_base_mm) !=
                    classify_trial_support(values[0].support_z_mm, values[0].support_visual,
                                           self.first_level_mm, self.black_base_mm)):
                self.clear()
        self.samples.append((when, pose, measure))
        if len(self.samples) < self.count:
            return None
        values = [item[2] for item in self.samples]
        if (np.ptp([v.forward_m for v in values]) > max_spread_m or
                np.ptp([v.lateral_m for v in values]) > .010 or
                np.ptp([v.support_z_mm for v in values]) > 8 or
                np.ptp([v.height_mm for v in values]) > 15):
            self.clear()
            self.samples.append((when, pose, measure))
            return None
        def median(name):
            return float(np.median([getattr(v, name) for v in values]))
        return BoxMeasure(*(median(name) for name in
                            ('bottom_z_mm', 'height_mm', 'forward_m',
                             'lateral_m', 'width_m', 'support_z_mm')),
                          values[0].support_visual)


class StableVisionFace:
    """Stabilize camera distance and alignment without voting on support height."""

    def __init__(self, count=5, max_age_s=3.0):
        self.samples = deque(maxlen=count)
        self.count = count
        self.max_age_s = max_age_s

    def clear(self):
        self.samples.clear()

    def add(self, when, pose, measure, max_spread_m):
        while self.samples and when - self.samples[0][0] > self.max_age_s:
            self.samples.popleft()
        if self.samples:
            distance, heading = return_error(self.samples[0][1], pose)
            if distance > .005 or heading > math.radians(1):
                self.clear()
        self.samples.append((when, pose, measure))
        if len(self.samples) < self.count:
            return None
        values = [entry[2] for entry in self.samples]
        if (np.ptp([v.forward_m for v in values]) > max_spread_m or
                np.ptp([v.lateral_m for v in values]) > .010):
            self.clear()
            self.samples.append((when, pose, measure))
            return None
        def median(name):
            return float(np.median([getattr(v, name) for v in values]))
        backup = [v.support_z_mm for v in values
                  if v.support_z_mm is not None and math.isfinite(v.support_z_mm)]
        return BoxMeasure(median('bottom_z_mm'), median('height_mm'),
                          median('forward_m'), median('lateral_m'),
                          median('width_m'),
                          float(np.median(backup)) if backup else None)


class StableFloorFace:
    """Confirm the floor face distance without claiming to measure its support."""

    def __init__(self, count=5, max_age_s=2.0):
        self.samples = deque(maxlen=count)
        self.count = count
        self.max_age_s = max_age_s

    def clear(self):
        self.samples.clear()

    def add(self, when, pose, measure, max_spread_m):
        if measure.support_z_mm is not None:
            raise ValueError('El modo piso espera una cara sin altura de apoyo')
        if self.samples:
            distance, heading = return_error(self.samples[0][1], pose)
            if (when-self.samples[0][0] > self.max_age_s or distance > .005 or
                    heading > math.radians(1)):
                self.clear()
        self.samples.append((when, pose, measure))
        if len(self.samples) < self.count:
            return None
        values = [item[2] for item in self.samples]
        forwards = [item.forward_m for item in values]
        laterals = [item.lateral_m for item in values]
        if (max(forwards)-min(forwards) > max_spread_m or
                max(laterals)-min(laterals) > .010):
            self.clear()
            self.samples.append((when, pose, measure))
            return None
        return BoxMeasure(float(np.median([v.bottom_z_mm for v in values])),
                          float(np.median([v.height_mm for v in values])),
                          float(np.median(forwards)), float(np.median(laterals)),
                          float(np.median([v.width_m for v in values])), 0.0)


def detector_frame_is_fresh(now, stamp, inference_ms):
    """Allow model runtime plus 0.6 s transport, but never an old queued frame."""
    if not all(map(math.isfinite, (now, stamp, inference_ms))) or stamp <= 0 or inference_ms < 0:
        return False
    age = now-stamp
    return -.15 <= age <= min(3.0, inference_ms/1000.0 + .6)


def camera_intrinsics(info, rectified):
    """ROS CameraInfo uses P for rectified pixels and K for raw pixels."""
    return ((info.p[0], info.p[5], info.p[2], info.p[6]) if rectified else
            (info.k[0], info.k[4], info.k[2], info.k[5]))


def snapshot_unchanged(origin, current, measured_ir_mm, current_ir_mm):
    """A latched box is usable only while the base and IR still agree with it."""
    if not all(map(math.isfinite, (*origin, *current, measured_ir_mm, current_ir_mm))):
        return False
    distance, heading = return_error(origin, current)
    return distance <= .01 and heading <= math.radians(2) and abs(current_ir_mm-measured_ir_mm) <= 12


def return_error(origin, current):
    """Planar displacement and shortest heading error for two (x,y,yaw) poses."""
    distance = math.hypot(current[0]-origin[0], current[1]-origin[1])
    heading = abs((current[2]-origin[2]+math.pi) % (2*math.pi)-math.pi)
    return distance, heading
