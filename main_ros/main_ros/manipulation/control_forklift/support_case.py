"""Classify the visible support using only a BGR camera image.

The rules target a box facing the robot in the 640x480 rectified camera view.
They use the rack's long red rail and the structure immediately below the
box's blue pallet. Neither the QR text nor metric camera calibration is used.
"""

import cv2
import numpy as np


PISO = "PISO"
RACK = "RACK"
PLATAFORMA = "PLATAFORMA"
SIN_CLASIFICAR = "SIN_CLASIFICAR"


def _largest_central_blue_support(hsv):
    height, width = hsv.shape[:2]
    mask = cv2.inRange(hsv, (95, 60, 35), (135, 255, 255))
    mask[:int(0.52 * height)] = 0
    mask[:, :int(0.28 * width)] = 0
    mask[:, int(0.72 * width):] = 0
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    for index in range(1, count):
        x, y, w, h, area = [int(value) for value in stats[index]]
        if (area >= 250 and w >= 0.07 * width and w >= h and
                x <= width / 2 <= x + w):
            candidates.append((area, (x, y, w, h)))
    return max(candidates)[1] if candidates else None


def _split_floor_pallet(hsv):
    """Join separated blue pallet feet below the box when no solid support exists."""
    height, width = hsv.shape[:2]
    mask = cv2.inRange(hsv, (95, 60, 35), (135, 255, 255))
    mask[:int(0.70 * height)] = 0
    mask[:, :int(0.28 * width)] = 0
    mask[:, int(0.72 * width):] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                       (max(3, round(width * 0.07)), 3))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    candidates = []
    for index in range(1, count):
        x, y, w, h, area = [int(value) for value in stats[index]]
        if (area >= 0.0015 * width * height and w >= 0.12 * width and
                h / w <= 0.29 and x <= width / 2 <= x + w):
            candidates.append((area, (x, y, w, h)))
    return max(candidates)[1] if candidates else None


def _red_rack_rail(hsv):
    height, width = hsv.shape[:2]
    hue, saturation, value = cv2.split(hsv)
    red = (((hue <= 12) | (hue >= 170)) &
           (saturation >= 70) & (value >= 45)).astype(np.uint8)
    red[:int(0.36 * height)] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                       (max(9, round(width * 0.055)), 3))
    joined = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    for index in range(1, count):
        x, y, w, h, area = [int(item) for item in stats[index]]
        if (w >= 0.35 * width and x <= width / 2 <= x + w and
                h <= 0.13 * height and area >= 0.003 * width * height):
            return True
    return False


def _dark_platform_under_support(hsv, support):
    height, width = hsv.shape[:2]
    x, y, w, h = support
    value = hsv[:, :, 2]
    top = max(0, y + h - round(0.017 * height))
    bottom = min(height, y + h + round(0.046 * height))
    left = max(0, x - round(0.031 * width))
    right = min(width, x + w + round(0.031 * width))
    center = value[top:bottom, left:right]
    side_left = value[top:bottom, max(0, x - round(0.14 * width)):
                      max(0, x - round(0.047 * width))]
    side_right = value[top:bottom, min(width, x + w + round(0.047 * width)):
                       min(width, x + w + round(0.14 * width))]
    if not center.size or not side_left.size or not side_right.size:
        return False
    sides = np.concatenate((side_left.ravel(), side_right.ravel()))
    floor_value = float(np.median(sides))
    dark_fraction = float(np.mean(center < floor_value - 20))
    return dark_fraction >= 0.70 and float(np.median(center)) <= floor_value - 25


def classify_image(image):
    """Return PISO, RACK, PLATAFORMA, or SIN_CLASIFICAR."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return SIN_CLASIFICAR
    frame = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if _red_rack_rail(hsv):
        return RACK
    support = _largest_central_blue_support(hsv)
    if support is None:
        support = _split_floor_pallet(hsv)
        if support is None:
            return SIN_CLASIFICAR
    _, _, width, height = support
    if height / width >= 0.32:
        return PLATAFORMA
    if _dark_platform_under_support(hsv, support):
        return PLATAFORMA
    if height / width <= 0.29:
        return PISO
    return SIN_CLASIFICAR
