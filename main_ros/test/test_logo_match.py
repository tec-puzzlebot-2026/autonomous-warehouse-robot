"""SIFT logo matching (vision/logos/logo_match.py) on the arena's logo images, as the sim
camera sees them: 15 cm plates at 0.6 - 1.2 m, at a slant. No model needed."""
# Author: Raymundo Gomez

import os

import cv2
import numpy as np
import pytest

from main_ros.vision.logos.logo_match import LogoMatcher, merge

LOGOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_ros',
                     'simulation', 'assets', 'logos')
COMPANIES = ['soriene', 'emezon', 'walnut']


def _scene(company, dist, slant_deg):
    logo = cv2.imread(os.path.join(LOGOS, f'{company}.png'))
    h, w = logo.shape[:2]
    px = int(528 * 0.15 / dist)
    img = np.full((480, 640, 3), (205, 205, 205), np.uint8)
    ww = px * np.cos(np.radians(slant_deg))
    k = 0.12 * px * np.sin(np.radians(slant_deg))
    cx, cy = 320, 200
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[cx - ww / 2, cy - px / 2], [cx + ww / 2, cy - px / 2 + k],
                      [cx + ww / 2, cy + px / 2 - k], [cx - ww / 2, cy + px / 2]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(logo, H, (640, 480), flags=cv2.INTER_AREA)
    inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (640, 480)) > 0
    img[inside] = warped[inside]
    return cv2.GaussianBlur(img, (0, 0), 0.7), dst


@pytest.fixture(scope='module')
def matcher():
    if not os.path.isfile(os.path.join(LOGOS, 'walnut.png')):
        pytest.skip('logo images not found')
    return LogoMatcher.from_folder(LOGOS, COMPANIES)


@pytest.mark.parametrize('company, dist, slant', [
    ('walnut', 0.6, 0), ('walnut', 0.9, 30), ('walnut', 1.2, 0), ('emezon', 0.9, 0)])
def test_detailed_logos_are_found_by_their_features(matcher, company, dist, slant):
    """walnut is the logo the model misses (and calls soriene); emezon has fewer features
    (the model finds it well); soriene's two plain shapes are left to the model."""
    img, quad = _scene(company, dist, slant)
    found = matcher.detect(img)
    assert [d['company'] for d in found] == [company], found
    x1, y1, x2, y2 = found[0]['box']
    assert abs((x1 + x2) / 2 - quad[:, 0].mean()) < 8 and abs((y1 + y2) / 2 - 200) < 8


def test_a_blank_wall_has_no_logo(matcher):
    assert matcher.detect(np.full((480, 640, 3), 205, np.uint8)) == []


def test_a_sift_match_overrules_the_model_naming_another_company():
    yolo = [{'company': 'soriene', 'conf': 0.81, 'box': [290, 160, 350, 240]}]
    sift = [{'company': 'walnut', 'conf': 0.9, 'inliers': 20, 'box': [292, 162, 348, 238]}]
    out = merge(yolo, sift)
    assert [d['company'] for d in out] == ['walnut'] and out[0]['source'] == 'sift'


def test_a_weak_sift_match_does_not_overrule_the_model():
    yolo = [{'company': 'emezon', 'conf': 0.85, 'box': [290, 160, 350, 240]}]
    sift = [{'company': 'walnut', 'conf': 0.7, 'inliers': 9, 'box': [292, 162, 348, 238]}]
    assert [d['company'] for d in merge(yolo, sift)] == ['emezon']
