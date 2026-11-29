"""
box_dock.py — the last half metre to a box: measure its face, line up, roll in (no ROS)
=======================================================================================
Sendero leaves the robot about 55 cm in front of the chosen box, roughly facing it.
From there restocking docks in a LOOK - MOVE - LOOK - IN sequence (restock_core.py):

  LOOK  the robot stands still; every frame of the box detector gives the face
        (fit_face below); the median over the frames is the face LINE: the middle of
        the face's bottom edge and the face's outward normal.
  MOVE  to the pre-pose: on that line, square to the face, dock_pre_gap away (it
        rolls along the line when it is already near it, else turn - drive - turn).
  LOOK  again from there: the box is big in the image, the QR code is read.
  IN    roll along the line to the hand-off gap (follow_line: odometry only, the
        camera is not needed while moving), then pick_back takes over.

Measuring while standing still and moving blind in between is what makes it
repeatable: no decision depends on a single frame, a frame that comes late, or a
detection that flickers while the robot moves.

How a frame gives the face. The box is a known cuboid (12 x 10 x 12 cm) and the
direction of its face is known (a rack box: the rack's axis on the map; a floor box:
the bottom edge of its outline, or its QR code). For any face position (x, y) the
camera's view of the box (its silhouette, cut by the image's top and bottom rows) can
be computed exactly. fit_face finds the (x, y) whose silhouette has the detector's
LEFT and RIGHT edges: two equations, two unknowns (Gauss-Newton). The vertical edges
of a box stand out against anything behind it, so they are the detector's most exact
numbers; its top and bottom are not (a shadow, the shelf board, a QR code on the face
change where the outline ends). pick_back measures the same way (the box's width).
The height in the image is only a check: two boxes seen as one detection are twice
too wide, the fit puts them twice too far, and the predicted height is then half the
measured one (height_ratio ~2): that frame is not used.

Frames: base_link x forward, y left; heights z above the FLOOR (the camera's
base_height is added); yaws in radians.
"""
# Author: Raymundo Gomez

import math
from dataclasses import dataclass

import numpy as np

from main_ros.restock.geometry import wrap


# =============================================================================
# The box as the camera sees it
# =============================================================================
def _optical(cam, pts):
    """(N, 3) base_link points -> (N, 3) in the camera's optical frame."""
    Tinv = getattr(cam, '_Tinv', None)
    if Tinv is None:
        Tinv = np.linalg.inv(cam.T)
        try:
            cam._Tinv = Tinv
        except AttributeError:
            pass
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    return pts @ Tinv[:3, :3].T + Tinv[:3, 3]


def project(cam, pts):
    """(N, 3) base_link points -> (u, v, depth) arrays."""
    P = _optical(cam, pts)
    z = P[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return cam.cx + cam.fx * P[:, 0] / zs, cam.cy + cam.fy * P[:, 1] / zs, z


def box_corners(face_xy, normal, spec, z_bottom, base_height):
    """The 8 corners (base_link) of a box whose picked face has its bottom edge's middle
    at face_xy and its outward normal at yaw `normal`."""
    n = np.array([math.cos(normal), math.sin(normal)])
    t = np.array([-n[1], n[0]])
    f = np.asarray(face_xy, dtype=float)
    z0 = float(z_bottom) - float(base_height)
    out = []
    for back in (0.0, 1.0):
        for side in (-1.0, 1.0):
            xy = f - back * spec.depth * n + side * 0.5 * spec.width * t
            for z in (z0, z0 + spec.height):
                out.append((xy[0], xy[1], z))
    return np.array(out)


def _hull(pts):
    """Convex hull (counter-clockwise) of (N, 2) points, monotone chain."""
    p = sorted(set(map(tuple, np.round(np.asarray(pts, float), 6))))
    if len(p) <= 2:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return lower[:-1] + upper[:-1]


def _clip(poly, v_lim, keep_below):
    """Sutherland-Hodgman: the part of `poly` with v <= v_lim (keep_below) or v >= v_lim."""
    def inside(q):
        return q[1] <= v_lim if keep_below else q[1] >= v_lim
    out = []
    for i, cur in enumerate(poly):
        prev = poly[i - 1]
        if inside(cur):
            if not inside(prev):
                out.append(_cut(prev, cur, v_lim))
            out.append(cur)
        elif inside(prev):
            out.append(_cut(prev, cur, v_lim))
    return out


def _cut(a, b, v):
    t = (v - a[1]) / (b[1] - a[1])
    return (a[0] + t * (b[0] - a[0]), v)


@dataclass
class Silhouette:
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    top_cut: bool                   # the image's top row cuts the box
    bottom_cut: bool


def silhouette(cam, face_xy, normal, spec, z_bottom, frame_wh):
    """Where the box is in the image (the part between the image's top and bottom rows),
    or None when a corner is behind the camera or the box is above / below the image."""
    u, v, z = project(cam, box_corners(face_xy, normal, spec, z_bottom, cam.base_height))
    if np.any(z < 0.02):
        return None
    h = float(frame_wh[1])
    poly = _hull(np.column_stack([u, v]))
    if len(poly) < 3:
        return None
    full_top, full_bottom = min(q[1] for q in poly), max(q[1] for q in poly)
    poly = _clip(_clip(poly, 0.0, keep_below=False), h - 1.0, keep_below=True)
    if len(poly) < 2:
        return None
    us = [q[0] for q in poly]
    vs = [q[1] for q in poly]
    return Silhouette(min(us), max(us), min(vs), max(vs), full_top < 0.0, full_bottom > h - 1.0)


# =============================================================================
# One frame -> the face
# =============================================================================
@dataclass
class FaceFit:
    """The face from one detection (base_link)."""
    x: float                        # middle of the face's bottom edge
    y: float
    normal: float                   # outward normal (yaw); ~pi when it faces the robot
    z_bottom: float                 # height of the box's bottom above the floor
    resid_px: float                 # largest left/right edge error left by the fit
    top_err: float = None           # measured - predicted top / bottom edge [px]
    bottom_err: float = None        # (None: cut by the image, or not measured)
    height_ratio: float = None      # measured / predicted height in the image
    seen_h: float = 0.0             # the detection's height [px]
    scale: float = 1.0              # px_scale of its image

    def vertical_error(self):
        """Mean absolute error [px] of the top and bottom edges (what was measurable)."""
        e = [abs(v) for v in (self.top_err, self.bottom_err) if v is not None]
        return sum(e) / len(e) if e else None


def box_center(fit, depth):
    """Box center (base_link) of a face fit."""
    return (fit.x - 0.5 * depth * math.cos(fit.normal),
            fit.y - 0.5 * depth * math.sin(fit.normal))


def px_scale(frame_wh):
    """Pixel thresholds here are written for a 640 px wide image: x this for others (a
    1920 x 1440 sim camera sees everything 3 times as many pixels wide)."""
    return max(float(frame_wh[0]) / 640.0, 0.25)


def cut_sideways(bbox, frame_wh, margin=6.0):
    """True when the box touches the image's left or right edge (its width, center and
    place are then not the box's)."""
    m = margin * px_scale(frame_wh)
    return float(bbox[0]) <= m or float(bbox[2]) >= float(frame_wh[0]) - m


def initial_guess(cam, bbox, spec):
    """Face position from the box's width (the face at the distance where it is that
    wide) in the direction of the box's middle."""
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    o, d = cam.ray_base(0.5 * (x1 + x2), 0.5 * (y1 + y2))
    dh = math.hypot(d[0], d[1])
    if dh < 1e-6:
        return None
    rng = cam.fx * spec.width / max(x2 - x1, 1.0)
    return (o[0] + rng * d[0] / dh, o[1] + rng * d[1] / dh)


def fit_face(cam, bbox, frame_wh, spec, z_bottom, normal, guess=None, iters=15, tol_px=2.0):
    """The face (FaceFit) whose silhouette has the detection's left and right edges, or
    None (an edge cut by the image, no convergence).

    bbox: the detector's [x1, y1, x2, y2] in pixels. normal: the face's outward normal
    in base_link (known). z_bottom: height of the box's bottom above the floor.
    guess: a face position to start from (else from the box's width)."""
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    h = float(frame_wh[1])
    k = px_scale(frame_wh)
    tol_px *= k
    if cut_sideways(bbox, frame_wh) or x2 - x1 < 6.0 * k:
        return None
    p = np.array(guess if guess is not None else initial_guess(cam, bbox, spec) or (0.5, 0.0),
                 dtype=float)
    obs = np.array([x1, x2])

    def resid(q):
        s = silhouette(cam, q, normal, spec, z_bottom, frame_wh)
        return None if s is None else np.array([s.u_min, s.u_max]) - obs

    r = resid(p)
    if r is None:
        return None
    for _ in range(iters):
        J = np.zeros((2, 2))
        for k in range(2):
            dq = np.zeros(2)
            dq[k] = 1e-3
            rk = resid(p + dq)
            if rk is None:
                return None
            J[:, k] = (rk - r) / 1e-3
        try:
            step = -np.linalg.solve(J, r)
        except np.linalg.LinAlgError:
            return None
        n = float(np.hypot(step[0], step[1]))
        if n > 0.15:
            step *= 0.15 / n
        # backtrack if the step makes it worse (the extreme corner can switch)
        for _ in range(6):
            r_new = resid(p + step)
            if r_new is not None and np.max(np.abs(r_new)) <= np.max(np.abs(r)) + 1e-9:
                break
            step *= 0.5
        else:
            break
        p, r = p + step, r_new
        if np.max(np.abs(r)) < 0.05 or float(np.hypot(step[0], step[1])) < 1e-5:
            break
    if r is None or np.max(np.abs(r)) > tol_px or p[0] <= 0.0:
        return None
    s = silhouette(cam, p, normal, spec, z_bottom, frame_wh)
    top_cut_obs, bottom_cut_obs = y1 <= 2.0, y2 >= h - 3.0
    top_err = None if (top_cut_obs or s.top_cut) else y1 - s.v_min
    bottom_err = None if (bottom_cut_obs or s.bottom_cut) else y2 - s.v_max
    ratio = None
    if top_err is not None and bottom_err is not None and s.v_max - s.v_min > 1.0:
        ratio = (y2 - y1) / (s.v_max - s.v_min)
    return FaceFit(float(p[0]), float(p[1]), float(normal), float(z_bottom),
                   float(np.max(np.abs(r))), top_err, bottom_err, ratio, y2 - y1, k)


def choose_level(cam, bbox, frame_wh, spec, normal, level, guess=None, margin=0.5):
    """(level, fit): the level whose box best matches the detection's top and bottom
    edges, but only when it is clearly better than `level` (the level the box was
    spotted at): its vertical error less than `margin` times that level's. The top and
    bottom of a detection are its least exact numbers, so a close call keeps `level`."""
    heights = spec.level_heights
    fits = {}
    for k, z in enumerate(heights):
        f = fit_face(cam, bbox, frame_wh, spec, z, normal, guess)
        if f is not None:
            fits[k] = f
    if level not in fits:
        if not fits:
            return level, None
        level = min(fits, key=lambda k: fits[k].vertical_error() or 1e9)
        return level, fits[level]
    best = min(fits, key=lambda k: fits[k].vertical_error() if fits[k].vertical_error()
               is not None else 1e9)
    e_best, e_now = fits[best].vertical_error(), fits[level].vertical_error()
    if best != level and e_best is not None and e_now is not None and e_best < margin * e_now \
            and e_now - e_best > 8.0 * px_scale(frame_wh):
        return best, fits[best]
    return level, fits[level]


def plausible(fit, max_height_ratio=1.5, max_edge_px=25.0, max_edge_frac=0.3):
    """A fit whose box agrees with the detection's top and bottom: its height (when both
    are in the image) within max_height_ratio, and each edge that is in the image within
    max(max_edge_px, max_edge_frac x the detection's height). Two boxes seen as one are
    twice as wide: the fit puts them at half the distance, where the box would stand far
    taller in the image than the detection."""
    r = fit.height_ratio
    if r is not None and not (1.0 / max_height_ratio) <= r <= max_height_ratio:
        return False
    lim = max(max_edge_px * fit.scale, max_edge_frac * fit.seen_h)
    return all(abs(v) <= lim for v in (fit.top_err, fit.bottom_err) if v is not None)


def outline_face(cam, polygon, frame_wh, spec, z_bottom, step=None, tol=0.006):
    """Outward normal (yaw, base_link) of the face whose bottom edge the detector's
    outline shows best, or None; and the edge's length [m].

    The lowest outline pixel of every column is put on the plane of the box's bottom and
    a RANSAC line is fitted. Accepted only when that line is a real face: its inliers
    are most of the bottom edge and it is about as long as one of the box's faces (a
    line across the corner of an "L", two faces seen at a slant, is neither)."""
    import cv2
    from main_ros.restock.geometry import point_at_height, ransac_line
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 3:
        return None, None
    w, h = int(frame_wh[0]), int(frame_wh[1])
    step = step or max(int(round(3 * px_scale(frame_wh))), 1)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], 255)
    cols = np.nonzero(mask.any(axis=0))[0]
    if len(cols) < 8:
        return None, None
    out = []
    for u in range(int(cols[0]) + step, int(cols[-1]) - step + 1, step):
        rows = np.nonzero(mask[:, u])[0]
        if not len(rows) or rows[-1] >= h - 2 or u <= 2 or u >= w - 3:
            continue
        p = point_at_height(cam, float(u), float(rows[-1]) + 0.5, z_bottom)
        if p is not None:
            out.append(p)
    if len(out) < 8:
        return None, None
    P = np.asarray(out)
    fit = ransac_line(P, iterations=150, tol=tol, min_inliers=6)
    if fit is None:
        return None, None
    c, d, inl = fit
    along = (P[inl] - c) @ d
    length = float(along.max() - along.min())
    lengths = (spec.width, spec.depth)
    if inl.mean() < 0.55 or min(abs(length - L) for L in lengths) > 0.035:
        return None, length
    n = np.array([-d[1], d[0]])
    if float(n @ c) > 0.0:                      # point back toward the camera
        n = -n
    return math.atan2(n[1], n[0]), length


def qr_face(cam, quad, size):
    """Where a square QR code of side `size` [m] seen as the image quad (4 corners, the
    detector's order) is: (x, y, z, normal) in base_link (z: height of its center above
    base_link; normal: yaw of its outward normal, or None when seen from above), or None.

    The QR code sits in the middle of the box's front face, 1 mm off it: its center's
    (x, y) is the face's center. Its corners are the sharpest points on the box (a
    1920 px camera sees a 5 cm code 0.6 m away ~130 px wide), so with the right size its
    distance is good to a few millimetres (OpenCV IPPE_SQUARE)."""
    import cv2
    pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] != 4 or size <= 0:
        return None
    h = 0.5 * float(size)
    obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
    K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]])
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, pts, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:
        return None
    tvec = np.asarray(tvec, dtype=float).ravel()
    if not ok or tvec[2] <= 0.05:
        return None
    pb = cam.T @ np.array([tvec[0], tvec[1], tvec[2], 1.0])
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]
    if float(n @ tvec) > 0.0:
        n = -n
    nb = cam.T[:3, :3] @ n
    normal = math.atan2(nb[1], nb[0]) if math.hypot(nb[0], nb[1]) >= 0.3 else None
    return float(pb[0]), float(pb[1]), float(pb[2]), normal


# =============================================================================
# Several frames -> one face
# =============================================================================
def circular_median(angles):
    """Median of angles (the one minimizing the summed angular distance)."""
    a = [float(v) for v in angles]
    if not a:
        return None
    return min(a, key=lambda c: sum(abs(wrap(x - c)) for x in a))


def fuse(fits):
    """Median face of several fits: (x, y, spread_m), spread = the largest distance of a
    frame from the median."""
    xs = np.array([f.x for f in fits])
    ys = np.array([f.y for f in fits])
    mx, my = float(np.median(xs)), float(np.median(ys))
    spread = float(np.max(np.hypot(xs - mx, ys - my))) if len(fits) else 0.0
    return mx, my, spread


def inliers(fits, center, radius):
    """The fits within `radius` of `center` (outlier frames out)."""
    return [f for f in fits if math.hypot(f.x - center[0], f.y - center[1]) <= radius]


# =============================================================================
# The face line and following it
# =============================================================================
def to_frame(pose, x, y, yaw=None):
    """A base_link point (and yaw) -> the frame `pose` is given in (map or odom)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    px, py = pose[0] + c * x - s * y, pose[1] + s * x + c * y
    return (px, py) if yaw is None else (px, py, wrap(pose[2] + yaw))


def line_coords(pose, line):
    """(a, e, psi) of a robot pose relative to a face line (fx, fy, normal):
    a    distance of the robot (base_link) in front of the face, along the normal
    e    sideways offset from the line, + = left of the robot's way in
    psi  heading error, + = turned left of facing the face squarely."""
    fx, fy, n = line
    dx, dy = pose[0] - fx, pose[1] - fy
    a = dx * math.cos(n) + dy * math.sin(n)
    e = dx * math.sin(n) - dy * math.cos(n)
    psi = wrap(pose[2] - (n + math.pi))
    return a, e, psi


def pose_on_line(line, a):
    """The pose on the face line `a` in front of the face, facing it."""
    fx, fy, n = line
    return fx + a * math.cos(n), fy + a * math.sin(n), wrap(n + math.pi)


def follow_line(pose, line, goal_a, v_max=0.08, v_min=0.04, finish=0.03, w_max=0.6):
    """(v, w, left): velocity to roll along the face line toward the face, and the
    distance still to go to goal_a (stop at <= 0).

    Every call plans a cubic from where the robot is to the line, reached `finish`
    before the stop with zero slope (sideways offset e, heading psi, way left S):
        y(s) = e + tan(psi) s + c2 s^2 + c3 s^3,  y(S) = 0, y'(S) = 0
    and steers on its curvature at s = 0 (w = v k). The last `finish` metres only
    square the robot up. Replanned at every tick, it ends on the line and square (a
    critically damped follower over the same way leaves a few degrees), and all the
    correction is done while rolling: no turn on the spot (the sim base does not turn
    in place below ~0.8 rad/s)."""
    a, e, psi = line_coords(pose, line)
    left = a - goal_a
    if left <= 0.003:
        return 0.0, 0.0, left
    v = min(v_max, max(v_min, 1.5 * left))
    span = left - finish
    if span < 0.02:
        w = -v * (2.0 / 0.03) * math.sin(psi)          # last centimetres: square up only
    else:
        t0 = math.tan(max(-1.2, min(1.2, psi)))
        k = 2.0 * (-3.0 * e - 2.0 * t0 * span) / (span * span) / (1.0 + t0 * t0) ** 1.5
        w = v * k
    return v, max(-w_max, min(w_max, w)), left


# =============================================================================
# The LiDAR's word on the face
# =============================================================================
def lidar_check(points_base, face_xy, normal, half_width=0.05, behind=0.09, face_tol=0.03,
                max_behind=0.6, min_points=3, wide=0.6):
    """What the LiDAR says about a face (base_link), from its points in a corridor
    `half_width` to each side of the face's center line.

    A LiDAR above the boxes sees what stands BEHIND the box (the rack's back panel, a
    wall: at least `behind` behind its face); a box whose top is at the LiDAR's height
    (the sim's 13.5 cm box on the 2 cm shelf, LiDAR at 15.5 cm) shows its top or face.
    The two are told apart by their width, not their distance: the nearest returns are
    taken with everything at that distance within 15 cm to each side; if they fill
    `wide` of that span it is a panel or a wall (wider than any box), else the box.
    Returns (mode, shift, depth):
      mode   'behind' (a panel / wall), 'box' (the box itself), None (no returns)
      shift  how much CLOSER to the robot the face is than the camera says (move the
             line by this toward the robot; 0 when the LiDAR agrees):
             'behind': the face cannot be farther than that structure less `behind`;
             'box': only when the box is nearer than the camera's face by > face_tol
      depth  how far behind the camera's face the nearest returns are (negative: in front)"""
    P = np.asarray(points_base, dtype=float).reshape(-1, 2)
    if P.size == 0:
        return None, 0.0, None
    n = np.array([math.cos(normal), math.sin(normal)])
    t = np.array([-n[1], n[0]])
    d = P - np.asarray(face_xy, dtype=float)
    depth = -(d @ n)                                    # > 0: behind the face
    across = d @ t
    sel = (np.abs(across) <= half_width) & (depth >= -0.30) & (depth <= max_behind)
    z = np.sort(depth[sel])
    if len(z) < max(int(min_points), 1):
        return None, 0.0, None
    near = float(z[max(int(min_points), 1) - 1])
    same = across[(np.abs(depth - near) <= 0.015) & (np.abs(across) <= 0.15)]
    bins = np.unique(np.floor((same + 0.15) / 0.01).astype(int))
    if len(bins) / 30.0 >= wide:
        return 'behind', max(0.0, behind - near), near
    return 'box', (-near if near < -face_tol else 0.0), near
