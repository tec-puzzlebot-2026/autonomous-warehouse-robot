"""
logo_match.py — find the company logos by matching them to their reference images (no ROS)
=========================================================================================
The logos are flat prints of known images (simulation/assets/logos/<company>.png, the
same ones printed for the arena). SIFT features of each reference are matched to the
camera image and a homography must explain them (RANSAC): a logo is only reported
when enough matches agree on one flat picture, so a look-alike shape is not enough.

It backs up the YOLO logo model, which misses some logos (in the simulation it never
finds walnut and calls it soriene): logo_detector_node merges both. It needs a logo
with visible detail (emezon, walnut); a plain one (soriene) is left to YOLO.

    m = LogoMatcher.from_folder('main_ros/simulation/assets/logos', ['soriene', ...])
    m.detect(bgr) -> [{'company', 'conf', 'box': [x1, y1, x2, y2], 'inliers'}]
"""
# Author: Raymundo Gomez

import os

import cv2
import numpy as np


class LogoMatcher:
    def __init__(self, refs, ref_px=300, upscale=2.0, min_inliers=8, ratio=0.75):
        """refs: {company: BGR or gray image}."""
        self.sift = cv2.SIFT_create(nfeatures=1500)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.upscale, self.min_inliers, self.ratio = upscale, min_inliers, ratio
        self.refs = {}
        for company, img in refs.items():
            g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (ref_px, ref_px), interpolation=cv2.INTER_AREA)
            kp, des = self.sift.detectAndCompute(g, None)
            if des is not None and len(kp) >= self.min_inliers:
                self.refs[company] = (kp, des, g.shape)

    @classmethod
    def from_folder(cls, folder, companies, **kw):
        """<folder>/<company>.png for each company that has one."""
        refs = {}
        for c in companies:
            path = os.path.join(folder, f'{c}.png')
            img = cv2.imread(path) if os.path.isfile(path) else None
            if img is not None:
                refs[c] = img
        return cls(refs, **kw)

    @property
    def companies(self):
        return sorted(self.refs)

    def detect(self, frame):
        if not self.refs:
            return []
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        s = self.upscale
        if s != 1.0:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        kp, des = self.sift.detectAndCompute(g, None)
        if des is None or len(kp) < self.min_inliers:
            return []
        H_img, W_img = g.shape[:2]
        out = []
        for company, (rk, rd, (rh, rw)) in self.refs.items():
            pairs = self.bf.knnMatch(rd, des, k=2)
            good = [p[0] for p in pairs
                    if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
            if len(good) < self.min_inliers:
                continue
            src = np.float32([rk[m.queryIdx].pt for m in good])
            dst = np.float32([kp[m.trainIdx].pt for m in good])
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is None:
                continue
            inliers = int(mask.sum())
            if inliers < self.min_inliers:
                continue
            quad = cv2.perspectiveTransform(
                np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]).reshape(-1, 1, 2), H)
            quad = quad.reshape(-1, 2)
            if not _plausible(quad, W_img, H_img):
                continue
            quad /= s
            x1, y1 = quad.min(axis=0)
            x2, y2 = quad.max(axis=0)
            out.append({'company': company, 'inliers': inliers,
                        'conf': round(min(0.99, 0.5 + inliers / 40.0), 3),
                        'box': [float(x1), float(y1), float(x2), float(y2)],
                        'center': [float(x1 + x2) / 2, float(y1 + y2) / 2]})
        return out


def _plausible(quad, W, H):
    """The reference square mapped to a convex, not too small, not too squashed quad
    that is (mostly) inside the image: else the homography is a fluke."""
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2).astype(np.float32)):
        return False
    area = cv2.contourArea(quad.astype(np.float32))
    if area < 20 * 20:
        return False
    sides = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
    if min(sides) < 0.25 * max(sides):
        return False
    inside = np.mean([(-0.2 * W <= x <= 1.2 * W) and (-0.2 * H <= y <= 1.2 * H) for x, y in quad])
    return inside >= 0.75


def merge(yolo, sift, iou_min=0.3, override_inliers=12):
    """YOLO and SIFT detections -> one list. A SIFT match with override_inliers or more
    replaces a YOLO box it overlaps that names another company (the model mixes logos
    up; a homography over that many points does not); same company: the higher
    confidence. SIFT logos where YOLO found nothing are added."""
    out = [dict(d, source='yolo') for d in yolo]
    for s in sift:
        hit = None
        for d in out:
            if _iou(d['box'], s['box']) >= iou_min:
                hit = d
                break
        if hit is None:
            out.append(dict(s, source='sift'))
        elif hit['company'] == s['company']:
            hit['conf'] = max(float(hit['conf']), float(s['conf']))
        elif s['inliers'] >= override_inliers:
            out[out.index(hit)] = dict(s, source='sift')
    return out


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
