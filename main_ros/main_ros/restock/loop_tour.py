"""
loop_tour.py — stage 2's drive: as few closed loops and waypoints as the map needs (no ROS)
=============================================================================================
Planisferio straightens a map when the robot comes back to a place it mapped long
before (a loop closure). In stage 2 the whole arena was already mapped in stage 1,
so ANY place the robot drives past again closes loops: what matters is to pass every
part of the arena once, along the walls (the camera sees the markers and logos),
and round every obstacle, in one continuous drive with no back and forth.

layout: smart (default)
  1. The outer loop: the contour of "the floor at least ring_clearance from anything",
     so it follows the arena's real shape, straightened into a polygon (simplify m):
     a waypoint at each corner, plus one every max_step m on long straight sides.
  2. A loop round EACH obstacle on its own (each rack), driven as a DETOUR from the
     point of the outer loop nearest to it: the robot goes round it and carries on
     along the outer loop from where it left it. No crossing the arena to reach it
     later. Each loop keeps as far from its obstacle as it can (up to ring_clearance)
     while still passing between it and its neighbours (down to inner_min_clearance),
     so the aisles between racks are driven too: one loop round all the racks together
     would only be a second outer loop. Obstacles that stand closer together than
     2 x inner_min_clearance share one loop; ones smaller than min_obstacle (a box)
     get none.
  3. The outer loop starts at its corner nearest the robot and ends there.
  With a 5 x 4 m arena that is about a dozen waypoints instead of about fifty.

layout: sectors (the old tour)
  The arena cut across its long side into sectors about loop_size m long, one loop
  round each sector (neighbouring loops share the cut line), a loop round every
  obstacle, then the big loop round everything: many more loop closures, but many
  more waypoints and much driving back over the same ground.

If a narrow passage splits the floor at ring_clearance, the clearance is lowered
(5 cm steps) until it is one piece. Each waypoint faces the next one, so the robot
drives on smoothly (the map tour passes through them, map_tour.py); with face_walls
the outer-loop waypoints face the nearest wall instead (the robot turns at every
stop: slower).

    goals, info = plan_loops(grid, start, LoopConfig())
"""
# Author: Raymundo Gomez

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class LoopConfig:
    ring_clearance: float = 0.5       # m from walls and obstacles to the loops
    spacing: float = 0.8              # m between waypoints along a loop
    loop_size: float = 1.6            # m, longest sector (0 = no sectors: one loop round all)
    outer_loop: bool = True           # after the sectors, one loop round the whole arena
    min_loop_length: float = 1.5      # m, shorter loops (round a tiny obstacle) are skipped
    face_walls: bool = False          # outer-loop waypoints face the nearest wall
    inner_loops: bool = True          # also loop round the obstacles inside the arena
    robot_radius: float = 0.15
    clearance_margin: float = 0.02
    layout: str = 'smart'             # smart: outer loop + obstacle detours; sectors: old tour
    simplify: float = 0.20            # m, smart: largest gap between the polygon and the contour
    max_step: float = 1.5             # m, smart: longest stretch between two waypoints
    min_step: float = 0.4             # m, smart: waypoints closer than this are merged
    inner_min_clearance: float = 0.3  # m, smart: closest a loop round ONE obstacle may pass
    min_obstacle: float = 0.3         # m, smart: smaller obstacles (boxes) get no loop


def _contours(mask):
    """Outer contours and holes of a binary mask: [(points Nx2 (col, row), parent)]."""
    import cv2
    found = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contours, hierarchy = found[-2], found[-1]
    if hierarchy is None:
        return []
    return [(c.reshape(-1, 2), int(h[3])) for c, h in zip(contours, hierarchy[0])]


def _to_world(grid, pts):
    return np.array([grid.cell_to_world(int(r), int(c)) for c, r in pts], dtype=float)


def _signed_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _resample(xy, spacing):
    """Points every `spacing` m along the closed polyline xy (first point kept)."""
    seg = np.hypot(*(np.roll(xy, -1, axis=0) - xy).T)
    total = float(seg.sum())
    n = max(3, int(round(total / spacing)))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for k in range(n):
        s = k * total / n
        i = min(int(np.searchsorted(cum, s, side='right') - 1), len(xy) - 1)
        t = (s - cum[i]) / max(seg[i], 1e-9)
        a, b = xy[i], xy[(i + 1) % len(xy)]
        out.append(a + t * (b - a))
    return np.array(out), total


def _loop(grid, contour, spacing):
    """A contour as a counter-clockwise loop of waypoints: (points, length). The
    contour is straightened first (corners kept, cell steps gone)."""
    import cv2
    eps = max(1.0, 0.15 / grid.res)           # 15 cm
    simple = cv2.approxPolyDP(contour.reshape(-1, 1, 2).astype(np.int32), eps, True)
    if len(simple) >= 3:
        contour = simple.reshape(-1, 2)
    xy = _to_world(grid, contour)
    if _signed_area(xy) < 0:
        xy = xy[::-1]
    return _resample(xy, spacing)


def _loop_poses(xy):
    """(x, y, yaw) along a closed loop, yaw toward the next waypoint."""
    n = len(xy)
    return [(float(xy[k][0]), float(xy[k][1]),
             math.atan2(xy[(k + 1) % n][1] - xy[k][1], xy[(k + 1) % n][0] - xy[k][0]))
            for k in range(n)]


def _face_nearest_wall(grid, poses, reach):
    """Each pose turned toward the nearest wall (the camera looks straight at it)."""
    occ = grid.occupied()
    out = []
    for x, y, yaw in poses:
        best = None
        for k in range(32):
            a = k * math.pi / 16
            for i in range(1, int(reach / grid.res) + 1):
                d = i * grid.res
                r, c = grid.world_to_cell(x + d * math.cos(a), y + d * math.sin(a))
                if grid.inside(r, c) and occ[r, c]:
                    if best is None or d < best[0]:
                        best = (d, a)
                    break
        out.append((x, y, yaw if best is None else math.atan2(math.sin(best[1]),
                                                              math.cos(best[1]))))
    return out


def _rotate_to(poses, xy):
    """Start the loop at its waypoint nearest to xy."""
    k = min(range(len(poses)),
            key=lambda i: math.hypot(poses[i][0] - xy[0], poses[i][1] - xy[1]))
    return poses[k:] + poses[:k]


def _pick_ring(reach, clear, cfg):
    """The largest clearance (up to ring_clearance) at which the floor the loops run on
    is still ONE piece: a narrow passage (between racks, say) splits it at a large
    clearance and the loops would only cover part of the arena."""
    import cv2
    ring = float(cfg.ring_clearance)
    floor = cfg.robot_radius + 0.05
    best = None
    while ring >= floor - 1e-9:
        mask = reach & (clear >= ring)
        if mask.any():
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),
                                                              connectivity=8)
            areas = stats[1:, cv2.CC_STAT_AREA]
            if best is None:
                best = (ring, mask)
            if areas.max() >= 0.9 * areas.sum():
                return ring, mask
        ring = round(ring - 0.05, 3)
    return best if best is not None else (cfg.ring_clearance, reach & (clear >= floor))


def _start_component(mask, grid, start):
    """The connected piece of `mask` the robot is in (the biggest if it is in none)."""
    import cv2
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    r, c = grid.world_to_cell(*start[:2])
    k = int(lab[r, c]) if grid.inside(r, c) else 0
    if k == 0:                                # not inside: the nearest / biggest piece
        k = int(np.argmax(np.bincount(lab[lab > 0].ravel())))
    return lab == k


def _cuts(mask, grid, loop_size):
    """Where to cut the floor across its long side: (by_cols, [cell index], lo, hi)."""
    rows, cols = np.nonzero(mask)
    by_cols = (cols.max() - cols.min()) * 1.0 >= (rows.max() - rows.min())
    lo, hi = (int(cols.min()), int(cols.max())) if by_cols else (int(rows.min()),
                                                                 int(rows.max()))
    if loop_size <= 0:
        return by_cols, [], lo, hi
    n = max(1, int(math.ceil((hi - lo + 1) * grid.res / loop_size - 0.1)))
    count = mask.sum(axis=0) if by_cols else mask.sum(axis=1)
    span = (hi - lo + 1) / n
    edges = []
    for k in range(1, n):                     # each cut where the floor is most open
        e0 = int(round(lo + k * span))
        w = max(1, int(0.25 * span))
        cand = list(range(max(lo + 2, e0 - w), min(hi - 1, e0 + w) + 1))
        edges.append(max(cand, key=lambda e: (count[e], -abs(e - e0))) if cand else e0)
    return by_cols, edges, lo, hi


def _snap(grid, mask, xy, radius):
    """Every point moved to the nearest cell of `mask` (dropped if none within radius);
    points closer than 15 cm to the previous one are dropped."""
    rr, cc = np.nonzero(mask)
    wx = grid.origin[0] + (cc + 0.5) * grid.res
    wy = grid.origin[1] + (rr + 0.5) * grid.res
    out = []
    for x, y in xy:
        d = np.hypot(wx - x, wy - y)
        k = int(np.argmin(d))
        if d[k] > radius:
            continue
        p = (float(wx[k]), float(wy[k]))
        if out and math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) < 0.15:
            continue
        out.append(p)
    if len(out) > 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < 0.15:
        out.pop()
    return np.array(out)


def _rectangle(x0, x1, y0, y1, spacing):
    """A counter-clockwise rectangle as points every ~spacing m, and its length."""
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)
    return _resample(corners, spacing)


def plan_loops(grid, start, cfg=None):
    """The tour's goals in order, and a summary dict (loops, length)."""
    cfg = cfg or LoopConfig()
    if str(cfg.layout).strip().lower() != 'sectors':
        return plan_smart(grid, start, cfg)
    return plan_sectors(grid, start, cfg)


def plan_sectors(grid, start, cfg):
    """The old tour: sector loops, obstacle loops, the big loop (layout: sectors)."""
    trav = grid.traversable(cfg.robot_radius, cfg.clearance_margin)
    reach = np.isfinite(grid.path_lengths(start[:2], trav))
    if not reach.any():                       # the start cell itself is not drivable
        reach = trav
    clear = grid.clearance(treat_unknown_as_obstacle=True)
    ring, mask = _pick_ring(reach, clear, cfg)
    info = {'loops': 0, 'sector_loops': 0, 'inner_loops': 0, 'length_m': 0.0,
            'ring_clearance': round(ring, 2)}
    if not mask.any():
        return [], info
    mask = _start_component(mask, grid, start)

    # [(kind, points, length)] in driving order
    loops = []
    rows, cols = np.nonzero(mask)
    X0, Y0 = grid.cell_to_world(int(rows.min()), int(cols.min()))
    X1, Y1 = grid.cell_to_world(int(rows.max()), int(cols.max()))
    by_cols, edges, lo, hi = _cuts(mask, grid, cfg.loop_size)
    snap_r = ring + 0.3

    def add_rect(kind, x0, x1, y0, y1):
        pts, _ = _rectangle(x0, x1, y0, y1, cfg.spacing)
        pts = _snap(grid, mask, pts, snap_r)
        if len(pts) >= 3:
            total = float(np.sum(np.hypot(*(np.roll(pts, -1, axis=0) - pts).T)))
            if total >= cfg.min_loop_length:
                loops.append((kind, pts, total))

    # holes: loops round the obstacles inside the floor, after their sector
    holes = []
    if cfg.inner_loops:
        for c, p in _contours(mask):
            if p >= 0 and len(c) >= 3:
                hp, ht = _loop(grid, c, cfg.spacing)
                if ht >= cfg.min_loop_length:
                    holes.append((hp, ht))
    if edges:
        half = grid.res                       # the two loops at a cut: 2 cells apart
        bounds = [lo] + edges + [hi]
        world = [grid.cell_to_world(0, b)[0] if by_cols else grid.cell_to_world(b, 0)[1]
                 for b in bounds]
        spans = list(zip(world, world[1:]))
        here_axis = start[0] if by_cols else start[1]
        if abs(here_axis - world[-1]) < abs(here_axis - world[0]):
            spans = spans[::-1]               # start from the end the robot is nearest
        ends = (world[0], world[-1])
        for a, b in spans:
            lo_, hi_ = min(a, b), max(a, b)
            lo_ += half if lo_ not in ends else 0.0
            hi_ -= half if hi_ not in ends else 0.0
            if by_cols:
                add_rect('sector', lo_, hi_, Y0, Y1)
            else:
                add_rect('sector', X0, X1, lo_, hi_)
            keep = []
            for hp, ht in holes:              # obstacles in this sector
                m = hp.mean(axis=0)
                v = m[0] if by_cols else m[1]
                if lo_ - half <= v <= hi_ + half:
                    loops.append(('inner', hp, ht))
                else:
                    keep.append((hp, ht))
            holes = keep
    for hp, ht in holes:
        loops.append(('inner', hp, ht))
    if not edges or cfg.outer_loop:
        add_rect('outer', X0, X1, Y0, Y1)     # round the whole arena

    goals = []
    here = tuple(start[:2])
    for kind, pts, _total in loops:
        poses = _loop_poses(pts)
        if kind == 'outer' and cfg.face_walls:
            poses = _face_nearest_wall(grid, poses, ring + 0.5)
        poses = _rotate_to(poses, here)
        poses.append(poses[0])                # close the loop: back where it began
        goals.extend(poses)
        here = poses[0][:2]
    info.update(loops=len(loops),
                sector_loops=sum(1 for lp in loops if lp[0] == 'sector'),
                inner_loops=sum(1 for lp in loops if lp[0] == 'inner'),
                length_m=round(sum(lp[2] for lp in loops), 2))
    return goals, info


# =============================================================================
# layout: smart
# =============================================================================
def _polygon(grid, contour, cfg, ring):
    """A contour as a counter-clockwise polygon of waypoints (Nx2 world, open): its
    corners, plus points on sides longer than max_step; none closer than min_step."""
    import cv2
    # never cut a corner by more than half the room between the loop and the robot
    eps_m = max(grid.res, min(float(cfg.simplify), 0.5 * max(ring - cfg.robot_radius, 0.0)))
    simple = cv2.approxPolyDP(contour.reshape(-1, 1, 2).astype(np.int32),
                              max(1.0, eps_m / grid.res), True).reshape(-1, 2)
    if len(simple) < 3:
        simple = contour
    return _corners_to_waypoints(_to_world(grid, simple), cfg)


def _corners_to_waypoints(xy, cfg):
    """A polygon's corners (Nx2 world) as a counter-clockwise loop of waypoints: the
    corners, plus points on sides longer than max_step; none closer than min_step."""
    if _signed_area(xy) < 0:
        xy = xy[::-1]
    out = []
    n = len(xy)
    for k in range(n):
        a, b = xy[k], xy[(k + 1) % n]
        seg = float(np.hypot(*(b - a)))
        parts = max(1, int(math.ceil(seg / max(cfg.max_step, 0.2) - 1e-9)))
        for j in range(parts):
            out.append(a + (b - a) * (j / parts))
    pts = []                                   # merge points closer than min_step
    for p in out:
        if pts and math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) < cfg.min_step:
            continue
        pts.append(p)
    while len(pts) > 3 and math.hypot(pts[0][0] - pts[-1][0],
                                      pts[0][1] - pts[-1][1]) < cfg.min_step:
        pts.pop()
    pts = np.array(pts, dtype=float)
    length = float(np.sum(np.hypot(*(np.roll(pts, -1, axis=0) - pts).T))) if len(pts) else 0.0
    return pts, length


def _nearest(pts, xy):
    return int(np.argmin(np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])))


def _obstacle_labels(grid, clear, cfg):
    """The obstacles as labelled pieces (scan gaps of a cell or two joined) and which
    of them are big enough for a loop of their own: (labels, n, big[label])."""
    import cv2
    blocked = (clear < 0.5 * grid.res).astype(np.uint8)
    joined = cv2.dilate(blocked, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(joined, connectivity=8)
    lab = np.where(blocked > 0, lab, 0)
    big = np.zeros(n, dtype=bool)
    for k in range(1, n):
        rr, cc = np.nonzero(lab == k)
        if len(rr):
            ext = math.hypot(rr.max() - rr.min() + 1, cc.max() - cc.min() + 1) * grid.res
            big[k] = ext >= cfg.min_obstacle
    return lab, n, big


def _box_loop(grid, contour, cfg, reach, real_clear):
    """The loop round an obstacle as the smallest rectangle round its ring: 4 corners
    (a rack is long and thin). None if a corner or side would leave the floor the
    robot can reach; the ring's polygon is used then."""
    import cv2
    (cx, cy), (w, h), ang = cv2.minAreaRect(contour.reshape(-1, 1, 2).astype(np.float32))
    corners = cv2.boxPoints(((cx, cy), (w, h), ang))
    xy = np.array([grid.cell_to_world(int(round(r)), int(round(c))) for c, r in corners])
    safe = cfg.robot_radius + cfg.clearance_margin + 0.03
    n = len(xy)
    for k in range(n):
        a, b = xy[k], xy[(k + 1) % n]
        steps = max(2, int(np.hypot(*(b - a)) / grid.res) + 1)
        for t in np.linspace(0.0, 1.0, steps):
            r, c = grid.world_to_cell(*(a + t * (b - a)))
            if not grid.inside(r, c) or not reach[r, c] or real_clear[r, c] < safe:
                return None, 0.0
    return _corners_to_waypoints(xy, cfg)


def _clearance_without_small(grid, clear, cfg):
    """Clearance [m] as if the small obstacles (boxes) were not there: the loops keep
    their shape round the racks and walls instead of a notch at every box (Sendero
    drives round the boxes; waypoints too close to one are dropped, plan_smart)."""
    from main_ros.restock.grid import _distance_cells
    lab, _n, big = _obstacle_labels(grid, clear, cfg)
    small = (lab > 0) & ~big[lab]
    if not small.any():
        return clear
    blocked = (clear < 0.5 * grid.res) & ~small
    return _distance_cells(blocked) * grid.res


def _obstacle_rings(grid, reach, clear, real_clear, start, cfg, ring):
    """[(hole contour, clearance)]: one loop per big obstacle, at the largest
    clearance (ring .. inner_min_clearance, 5 cm steps) at which the floor round it
    is a ring of its own; obstacles never apart down there share one loop."""
    import cv2
    lab, _n, big = _obstacle_labels(grid, real_clear, cfg)
    low = max(float(cfg.inner_min_clearance), cfg.robot_radius + 0.05)
    levels = []
    r = float(ring)
    while r >= low - 1e-9:
        levels.append(round(r, 3))
        r -= 0.05
    if not levels:
        levels = [float(ring)]
    out, done = [], set()
    last = []
    for r in levels:
        mask = _start_component(reach & (clear >= r), grid, start)
        last = []
        for c, p in _contours(mask):
            if p < 0 or len(c) < 3:
                continue
            inside = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(inside, [c.reshape(-1, 1, 2).astype(np.int32)], -1, 1, -1)
            ids = {int(k) for k in np.unique(lab[inside > 0]) if k > 0 and big[k]}
            if not ids:
                continue
            last.append((c, r, ids))
            if len(ids) == 1 and not ids & done:
                out.append((c, r))
                done |= ids
    for c, r, ids in last:                   # never apart: one loop round the group
        if not ids & done:
            out.append((c, r))
            done |= ids
    return out


def plan_smart(grid, start, cfg):
    """The outer loop with a detour round each obstacle where the loop passes
    nearest to it: one continuous drive (layout: smart)."""
    import cv2
    trav = grid.traversable(cfg.robot_radius, cfg.clearance_margin)
    reach = np.isfinite(grid.path_lengths(start[:2], trav))
    if not reach.any():
        reach = trav
    real_clear = grid.clearance(treat_unknown_as_obstacle=True)
    clear = _clearance_without_small(grid, real_clear, cfg)
    ring, mask = _pick_ring(reach, clear, cfg)
    info = {'loops': 0, 'sector_loops': 0, 'inner_loops': 0, 'length_m': 0.0,
            'ring_clearance': round(ring, 2), 'layout': 'smart'}
    if not mask.any():
        return [], info
    mask = _start_component(mask, grid, start)
    found = _contours(mask)
    outers = [c for c, p in found if p < 0 and len(c) >= 3]
    if not outers:
        return [], info
    outer_c = max(outers, key=lambda c: abs(cv2.contourArea(c.reshape(-1, 1, 2)
                                                             .astype(np.int32))))
    outer, outer_len = _polygon(grid, outer_c, cfg, ring)
    if len(outer) < 3 or outer_len < cfg.min_loop_length:
        return [], info

    holes = []
    if cfg.inner_loops:
        for c, r in _obstacle_rings(grid, reach, clear, real_clear, start, cfg, ring):
            hp, hl = _box_loop(grid, c, cfg, reach, real_clear)
            if hp is None:
                hp, hl = _polygon(grid, c, cfg, r)
            if len(hp) >= 3 and hl >= cfg.min_loop_length:
                holes.append((hp, hl))

    # the outer loop from its waypoint nearest the robot, counter-clockwise
    k0 = _nearest(outer, start[:2])
    outer = np.roll(outer, -k0, axis=0)
    outer_poses = _loop_poses(outer)
    if cfg.face_walls:
        outer_poses = _face_nearest_wall(grid, outer_poses, ring + 0.5)

    # each obstacle: a detour from the outer waypoint nearest to it
    detours = {}
    for hp, hl in holes:
        dist = np.hypot(outer[:, None, 0] - hp[None, :, 0], outer[:, None, 1] - hp[None, :, 1])
        i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
        loop = _loop_poses(np.roll(hp, -int(j), axis=0))
        loop.append(loop[0])                     # round it: back where it began
        detours.setdefault(int(i), []).append((float(dist[i, j]), loop))

    goals = []
    for i, pose in enumerate(outer_poses):
        goals.append(pose)
        for _d, loop in sorted(detours.get(i, []), key=lambda t: t[0]):
            goals.extend(loop)
    goals.append(outer_poses[0])                 # the outer loop closed
    safe = cfg.robot_radius + cfg.clearance_margin
    kept = []
    for g in goals:                              # not ON a box the loops ignored
        r, c = grid.world_to_cell(g[0], g[1])
        if grid.inside(r, c) and real_clear[r, c] <= safe and 0 < len(kept) < len(goals) - 1:
            continue
        if kept and math.hypot(g[0] - kept[-1][0], g[1] - kept[-1][1]) < 1e-6:
            continue
        kept.append(g)
    goals = []
    for g in kept:                               # links longer than max_step: split
        if goals:
            a = goals[-1]
            d = math.hypot(g[0] - a[0], g[1] - a[1])
            parts = int(math.ceil(d / max(cfg.max_step, 0.2) - 1e-9))
            yaw = math.atan2(g[1] - a[1], g[0] - a[0])
            for j in range(1, parts):
                goals.append((a[0] + (g[0] - a[0]) * j / parts,
                              a[1] + (g[1] - a[1]) * j / parts, yaw))
        goals.append(g)
    info.update(loops=1 + len(holes), inner_loops=len(holes),
                length_m=round(outer_len + sum(hl for _h, hl in holes), 2))
    return goals, info
