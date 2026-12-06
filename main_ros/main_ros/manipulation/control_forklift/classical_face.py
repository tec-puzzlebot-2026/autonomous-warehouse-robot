"""Measure the complete front face with image edges, without model detections."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from main_ros.manipulation.real_pick_trial_core import BoxMeasure

from .pick_geometry import find_box, target_from_box
from .support_case import (PISO, PLATAFORMA, _largest_central_blue_support,
                           classify_image)


@dataclass(frozen=True)
class FaceEdges:
    left: float
    top: float
    right: float
    bottom: float


def detect_support_visual(frame, edges, contacts):
    """Look immediately below the blue pallet's three sampled contact zones."""
    side = edges.right - edges.left
    foot_y = int(np.median([contact[3] for contact in contacts.values()]))
    x0 = max(0, int(edges.left - .06 * side))
    x1 = min(frame.shape[1], int(edges.right + .06 * side))
    y0 = max(0, foot_y - 6)
    y1 = min(frame.shape[0], foot_y + 2 + max(10, int(.20 * side)))
    if x1-x0 < 30 or y1-y0 < 6:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) &
           (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 65)).astype(np.uint8)
    black = (hsv[:, :, 2] <= 65).astype(np.uint8)
    width = x1-x0
    red_rows = np.count_nonzero(red, axis=1)
    black_rows = np.count_nonzero(black, axis=1)
    below_feet = foot_y + 2 - y0
    red_line = np.count_nonzero(red_rows[below_feet:] >= .58 * width) >= 2
    # A platform needs a visible horizontal top edge, then several wide dark rows.
    black_base = False
    for row in range(below_feet, len(black_rows) - 3):
        before = black_rows[max(0, row - 4):row]
        after = black_rows[row:row + 6]
        if (len(before) >= 3 and np.count_nonzero(before < .40 * width) >= 3 and
                np.count_nonzero(after >= .72 * width) >= 4):
            black_base = True
            break
    if red_line and black_base:
        return 'ambiguous'
    if red_line:
        return 'red_line'
    if black_base:
        return 'black_base'
    return None


def black_platform_visible(frame, edges):
    """Find the wide dark platform and its transition to the floor.

    The blue feet can disappear against the platform, especially on a gray
    floor.  This check uses the image below the box, independently of feet.
    """
    side = edges.right - edges.left
    x0 = max(0, int(edges.left - .06 * side))
    x1 = min(frame.shape[1], int(edges.right + .06 * side))
    y0 = max(0, int(edges.bottom) + 3)
    y1 = min(frame.shape[0], int(edges.bottom + .55 * side))
    if x1 - x0 < 30 or y1 - y0 < 24:
        return False
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) &
           (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 65))
    if np.count_nonzero(np.mean(red, axis=1) >= .58) >= 2:
        return False
    value = hsv[:, :, 2]
    dark = np.mean(value <= 65, axis=1) >= .72
    minimum_rows = max(8, int(.06 * side))
    runs = np.flatnonzero(np.diff(np.r_[False, dark, False]))
    for start, end in zip(runs[::2], runs[1::2]):
        if end - start < minimum_rows or end + 6 >= len(value):
            continue
        platform_value = float(np.median(value[start:end]))
        floor_value = float(np.median(value[end + 2:min(len(value), end + 18)]))
        if floor_value >= platform_value + 20:
            return True
    return False


def qr_rack_face(frame):
    """Estimate the box face from its front QR when printing hides the bands."""
    h, w = frame.shape[:2]
    detector = cv2.QRCodeDetector()
    # OpenCV 4.2 on the Jetson often misses a small QR in the full camera
    # image.  The central crop retains its white margin and suppresses rack
    # texture; upscaling it helps at the far end of the pickup window.
    x0, x1 = int(.25 * w), int(.78 * w)
    y0, y1 = int(.25 * h), int(.98 * h)
    crop = frame[y0:y1, x0:x1]
    views = ((frame, 0, 0, 1), (crop, x0, y0, 1),
             (cv2.resize(crop, None, fx=2, fy=2), x0, y0, 2))
    corners = None
    for view, offset_x, offset_y, scale in views:
        found, points = detector.detect(view)
        if found and points is not None:
            corners = points.reshape(-1, 2) / scale + (offset_x, offset_y)
            break
    if corners is None:
        return None
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return None
    left, top = np.min(corners, axis=0)
    right, bottom = np.max(corners, axis=0)
    qr_width, qr_height = right - left, bottom - top
    if not (35 <= qr_width <= 100 and .65 <= qr_width / qr_height <= 1.5):
        return None
    center = (left + right) / 2
    edges = FaceEdges(float(center - 1.12 * qr_width),
                      float(top - .55 * qr_height),
                      float(center + 1.12 * qr_width),
                      float(bottom + .35 * qr_height))
    if not (3 < edges.left < edges.right < w - 3 and
            3 < edges.top < edges.bottom < h - 3):
        return None
    return edges


def segmented_front_face(frame, cfg):
    """Recover the front width from its colour mask and attached blue support.

    This is a distance-only fallback for frames where the printed stripes do
    not provide long side edges and OpenCV does not find the QR outline.  The
    support is an independent anchor: a partial colour blob must not become a
    measured box merely because it is near the middle of the image.
    """
    if classify_image(frame) not in (PISO, PLATAFORMA):
        return None
    candidate = find_box(frame, cfg)
    if candidate is None:
        return None
    x0, y0, x1, y1 = candidate
    width = x1 - x0
    if width < 65 or not (3 < x0 < x1 < frame.shape[1] - 3 and
                          3 < y0 < y1 < frame.shape[0] - 3):
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    support = _largest_central_blue_support(hsv)
    if support is None:
        return None
    sx, sy, sw, _ = support
    if (not .55 <= sw / width <= 1.25 or
            abs((sx + sw / 2) - (x0 + x1) / 2) > .20 * width or
            abs(sy - y1) > .40 * width):
        return None
    warm = cv2.inRange(hsv, cfg.hsv_lower, cfg.hsv_upper) != 0
    inset = max(2, int(.15 * width))
    row_fraction = np.mean(warm[y0:y1, x0 + inset:x1 - inset], axis=1)
    first_band = next((y0 + i for i in range(max(0, len(row_fraction) - 5))
                       if row_fraction[i] >= .75 and
                       np.count_nonzero(row_fraction[i:i + 6] >= .65) >= 3), None)
    if (first_band is None or y1 - first_band < .35 * width or
            not .35 * width <= sy - first_band <= 1.20 * width):
        return None
    return FaceEdges(float(x0), float(first_band), float(x1), float(y1))


def red_rack_line_visible(frame, edges, expected_row):
    """Require the lower shelf rail at the projected 20 mm support row."""
    side = edges.right - edges.left
    x0 = max(0, int(edges.left - .25 * side))
    x1 = min(frame.shape[1], int(edges.right + .25 * side))
    y0 = max(int(edges.bottom) + 2, int(expected_row) - 9)
    y1 = min(frame.shape[0], int(expected_row) + 10)
    if x1 - x0 < 80 or y1 - y0 < 3:
        return False
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) &
           (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 65))
    return np.count_nonzero(np.mean(red, axis=1) >= .70) >= 2


def blue_pallet_visible(frame, edges, expected_row, cfg):
    """The QR alone is insufficient: check blue feet under the measured box."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, cfg.pallet_hsv_lower, cfg.pallet_hsv_upper)
    side = edges.right - edges.left
    y0 = max(0, int(edges.bottom) - 3)
    y1 = min(frame.shape[0], int(expected_row) + 3)
    if y1 - y0 < 5:
        return False
    for start, end in ((.02, .25), (.40, .62), (.76, .99)):
        x0 = max(0, int(edges.left + start * side))
        x1 = min(frame.shape[1], int(edges.left + end * side) + 1)
        if x1 <= x0 or np.count_nonzero(mask[y0:y1, x0:x1]) < 8:
            return False
    return True


def find_front_face(frame, cfg):
    """Separate the striped front face from the lid and measure its outer edges."""
    candidate = find_box(frame, cfg)
    if candidate is None:
        raise ValueError("Sin una caja clásica única")
    x0, y0, x1, y1 = candidate
    h, w = frame.shape[:2]
    width = x1 - x0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    warm = cv2.inRange(hsv, cfg.hsv_lower, cfg.hsv_upper) != 0
    inset = max(2, int(.15 * width))
    row_fraction = np.mean(warm[y0:y1, x0 + inset:x1 - inset], axis=1)
    first_band = next((y0 + i for i in range(max(0, len(row_fraction) - 5))
                       if row_fraction[i] >= .75 and
                       np.count_nonzero(row_fraction[i:i + 6] >= .65) >= 3), None)
    if first_band is None or y1 - first_band < .35 * width:
        raise ValueError("No se distingue la cara frontal bajo la tapa")
    pad = max(12, int(.20 * width))
    xa, xb = max(0, x0 - pad), min(w, x1 + pad)
    ya, yb = max(0, y0 - pad), min(h, y1 + pad)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edge_image = cv2.Canny(blurred[ya:yb, xa:xb], 50, 140)
    raw_lines = cv2.HoughLinesP(edge_image, 1, np.pi / 180, max(20, int(.16 * width)),
                                minLineLength=max(30, int(.38 * width)),
                                maxLineGap=max(8, int(.08 * width)))
    lines = []
    if raw_lines is not None:
        for raw in raw_lines[:, 0]:
            a, b, c, d = map(int, raw)
            lines.append((a + xa, b + ya, c + xa, d + ya))

    def straight_side(target):
        found = []
        for a, b, c, d in lines:
            dx, dy = abs(c - a), abs(d - b)
            xmid = (a + c) / 2
            if (dy >= .38 * width and dx <= .18 * dy
                    and max(b, d) >= y1 - .16 * width
                    and abs(xmid - target) <= max(12, .14 * width)):
                found.append((abs(xmid - target), -dy, xmid))
        if found:
            found.sort()
            return float(np.median([item[2] for item in found[:3]]))
        return None

    left, right = straight_side(x0), straight_side(x1)
    if left is None or right is None:
        # The printed horizontal bands often break the weak outer vertical edges.
        # Measure the warm band's sides near the middle of the front, below the lid.
        middle = (first_band + y1) / 2
        rows = []
        for y in range(first_band + 5, y1 - 3):
            if row_fraction[y - y0] < .70:
                continue
            columns = np.flatnonzero(warm[y, x0:x1])
            if len(columns) >= .65 * width and abs(y - middle) <= .25 * (y1 - first_band):
                rows.append((x0 + columns[0], x0 + columns[-1] + 1))
        if len(rows) < 5:
            raise ValueError("Frente sin suficientes franjas para medir los laterales")
        left = float(np.median([row[0] for row in rows]))
        right = float(np.median([row[1] for row in rows]))
    # Printed bands end a few pixels inside the physical front corners. The
    # full colour mask can include a much wider lid, so it must not enlarge
    # the measured front face by more than the corner inset.
    left = max(float(x0 + 1), left - 3.0)
    right = min(float(x1 - 2), right + 3.0)
    if not 30 <= right - left <= 1.35 * width:
        raise ValueError("Ancho frontal ambiguo")
    bottoms = []
    for a, b, c, d in lines:
        dx, dy = abs(c - a), abs(d - b)
        if (dx >= .65 * width and dy <= .12 * dx
                # Printed stripes are horizontal too. Only a line at the
                # bottom of the colour mask can be the physical lower edge.
                and y1 - 3 <= (b + d) / 2 <= y1 + max(4, .06 * width)
                and min(a, c) <= left + .16 * width
                and max(a, c) >= right - .16 * width):
            bottoms.append((b + d) / 2)
    if bottoms:
        lowest = max(bottoms)
        bottom = float(np.median([v for v in bottoms if lowest - v <= 6]))
    else:
        bottom = float(y1)
    gradient = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))
    lo, hi = max(0, first_band - 2), min(h, first_band + 2)
    margin = max(2, int(.05 * (right - left)))
    a, b = int(left) + margin, int(right) - margin
    row_strength = np.mean(gradient[lo:hi, a:b], axis=1)
    top = float(lo + np.argmax(row_strength))
    if row_strength.max() < 20 or not (3 < left < right < w - 3 and 3 < top < bottom < h - 3):
        raise ValueError("Cara frontal recortada o sin borde superior")
    return FaceEdges(left, top, right, bottom)


def measure_classical_face(frame, intrinsics, camera_pose, cfg, *, require_feet=True):
    """Return face pose and the blue pallet's support height above the floor."""
    pose = np.asarray(camera_pose, float).copy()
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Posición de cámara inválida")
    fx, fy, cx, cy = map(float, intrinsics)
    if not all(map(math.isfinite, (fx, fy, cx, cy))) or min(fx, fy) <= 0:
        raise ValueError("Calibración de cámara inválida")
    # The installed TF uses base_link; the measured 24 cm refers to the floor.
    pose[2, 3] = cfg.camera_height_above_floor_m
    qr_rack = False
    try:
        edges = find_front_face(frame, cfg)
    except ValueError:
        edges = qr_rack_face(frame)
        if edges is None:
            raise
        qr_rack = True
    lateral, width, forward = target_from_box(
        (edges.left, edges.top, edges.right, edges.bottom), frame.shape,
        pose, (fx, fy, cx, cy), None, cfg, require_alignment=False)
    u = (edges.left + edges.right) / 2

    def height_ratio(v, pixel_u=u):
        ray = pose[:3, :3] @ np.array([(pixel_u - cx) / fx, (v - cy) / fy, 1.])
        if ray[0] <= .05:
            raise ValueError("Rayo de cámara inválido")
        return float(ray[2] / ray[0])

    def height_at(v, pixel_u=u):
        return float(pose[2, 3] + (forward - pose[0, 3]) * height_ratio(v, pixel_u))

    bottom_z, top_z = height_at(edges.bottom), height_at(edges.top)
    height = top_z - bottom_z
    if abs(height - cfg.box_height_m) > .030:
        raise ValueError(f"Altura visual {height * 1000:.0f} mm distinta a la caja")
    if not require_feet:
        return BoxMeasure(bottom_z * 1000, height * 1000, forward,
                          lateral, width), edges
    # With the box at the nearest edge of the black platform, the top of its
    # 120 mm face gives an independent support height at that same depth.
    # Use it only to rescue a confirmed black platform with occluded feet.
    top_support_mm = (top_z - cfg.box_height_m) * 1000 + cfg.pallet_support_zero_offset_mm

    if qr_rack:
        if abs(top_support_mm - cfg.first_level_mm) > 5.0:
            raise ValueError("QR sin altura de apoyo de rack")
        expected_row = min(range(int(edges.bottom) + 2, frame.shape[0]),
                           key=lambda v: abs(1000 * height_at(v) +
                                             cfg.pallet_support_zero_offset_mm -
                                             cfg.first_level_mm))
        if (not red_rack_line_visible(frame, edges, expected_row) or
                not blue_pallet_visible(frame, edges, expected_row, cfg)):
            raise ValueError("QR sin línea roja inferior o patas azules del rack")
        return (BoxMeasure(bottom_z * 1000, height * 1000, float(forward),
                           lateral, width, top_support_mm, 'red_line'), edges)

    def black_platform_measure():
        if abs(top_support_mm - 50.0) > 5.0 or not black_platform_visible(frame, edges):
            return None
        return (BoxMeasure(bottom_z * 1000, height * 1000, float(forward),
                           lateral, width, top_support_mm, 'black_base'), edges)

    # Sample the blue base in three zones. It may be a single connected piece,
    # so connected-component counts do not describe its contact with the floor.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, cfg.pallet_hsv_lower, cfg.pallet_hsv_upper)
    side = edges.right - edges.left
    xa = max(0, int(edges.left - .08 * side))
    xb = min(frame.shape[1], int(edges.right + .08 * side) + 1)
    ya = max(0, int(edges.bottom - .18 * side))
    yb = min(frame.shape[0], int(edges.bottom + .28 * side) + 1)
    if xa >= xb or ya >= yb:
        raise ValueError("Base azul fuera de imagen")

    def contact_in_zone(start, end):
        zone_left = max(xa, int(edges.left + start * side))
        zone_right = min(xb, int(edges.left + end * side) + 1)
        columns = []
        for pixel_u in range(zone_left, zone_right):
            rows = np.flatnonzero(mask[ya:yb, pixel_u]) + ya
            rows = rows[rows >= edges.bottom - 2]
            if len(rows) >= 5 and rows[-1] >= edges.bottom + 2:
                columns.append((pixel_u, int(rows[0]), int(rows[-1]), len(rows)))
        if len(columns) < max(4, int(.04 * side)):
            return None
        # The median over columns ignores printing and small blue specks.
        pixel_u = float(np.median([column[0] for column in columns]))
        top_y = float(np.median([column[1] for column in columns]))
        bottom_y = float(np.median([column[2] for column in columns]))
        visible_height = 1000 * (height_at(top_y, pixel_u) -
                                 height_at(bottom_y, pixel_u))
        if not .45 * cfg.pallet_height_mm <= visible_height <= 1.55 * cfg.pallet_height_mm:
            return None
        return (sum(column[3] for column in columns),
                1000 * height_at(bottom_y, pixel_u), pixel_u, bottom_y)

    zones = {"left": (.02, .25), "middle": (.40, .62), "right": (.76, .99)}
    contacts = {name: contact_in_zone(*limits) for name, limits in zones.items()}
    if any(contact is None for contact in contacts.values()):
        black_measure = black_platform_measure()
        if black_measure is not None:
            return black_measure
        raise ValueError("No se ve la base azul del pallet en tres zonas")
    heights = [contacts[zone][1] for zone in zones]
    if max(heights) - min(heights) > 8:
        black_measure = black_platform_measure()
        if black_measure is not None:
            return black_measure
        raise ValueError("La base azul no define un apoyo consistente")
    # The 120 mm physical height spans the front's upper edge to the base's
    # ground contacts. This gives an independent depth estimate; the warm
    # outer edges alone can shift by one pixel as the box moves or lights change.
    foot_ratios = [height_ratio(contacts[zone][3], contacts[zone][2])
                   for zone in zones]
    full_height_per_m = height_ratio(edges.top) - float(np.median(foot_ratios))
    if full_height_per_m <= 0:
        raise ValueError("Altura total de la caja inválida")
    height_forward = pose[0, 3] + cfg.box_height_m / full_height_per_m
    if abs(height_forward - forward) > .010:
        black_measure = black_platform_measure()
        if black_measure is not None:
            return black_measure
        raise ValueError("Ancho y altura de la caja dan distancias incompatibles")
    # The vertical contacts are more stable than the weak outer side edges.
    forward = (forward + 2 * height_forward) / 3
    lateral, width, _ = target_from_box(
        (edges.left, edges.top, edges.right, edges.bottom), frame.shape,
        pose, (fx, fy, cx, cy), forward, cfg, require_alignment=False)
    bottom_z, top_z = height_at(edges.bottom), height_at(edges.top)
    height = top_z - bottom_z
    support_mm = (1000 * (pose[2, 3] + (forward - pose[0, 3]) *
                          float(np.median(foot_ratios))) +
                  cfg.pallet_support_zero_offset_mm)
    if not -40 <= support_mm <= cfg.lift_max_height_mm:
        raise ValueError(f"Altura de apoyo {support_mm:.1f} mm fuera de alcance")
    visual = detect_support_visual(frame, edges, contacts)
    return BoxMeasure(bottom_z * 1000, height * 1000, float(forward),
                      lateral, width, support_mm, visual), edges


def measure_classical_distance(frame, intrinsics, camera_pose, cfg):
    """Measure face distance from its known width; support height is diagnostic.

    A QR outline can rescue a face whose upper/lower border is partly hidden.
    Its contents are never read and it is not used to identify the box.
    """
    try:
        return measure_classical_face(frame, intrinsics, camera_pose, cfg,
                                      require_feet=False)
    except ValueError as original_error:
        edges = qr_rack_face(frame)
        if edges is None:
            edges = segmented_front_face(frame, cfg)
        if edges is None:
            raise original_error
        lateral, width, forward = target_from_box(
            (edges.left, edges.top, edges.right, edges.bottom), frame.shape,
            np.asarray(camera_pose, float), intrinsics, None, cfg,
            require_alignment=False)
        return (BoxMeasure(0.0, cfg.box_height_m * 1000, forward,
                           lateral, width), edges)
