"""
restock_core.py — the restocking state machine (Phase 2, no ROS)
=================================================================
Runs inside the Program Manager's RESTOCKING state. Like mission_core.py it only
decides: it never computes a velocity or a path. It talks to the robot through a
`ports` object (restock_ports.py on the robot, a fake in test/test_restock_core.py)
and uses the ROS-free planners of this package (route, docks, geometry).

Mission level

  LOAD ─> LOCALIZE ─> [SURVEY] ─> PLAN_ROUTE ─> PATROL ⇄ BOX_TASK ─> RESUME ─> ... ─> COMPLETE

  LOAD        the mission folder: map, docks, markers (full mode: the folder just saved)
  LOCALIZE    restocking mode: the EKF searches for an ArUco (turning in place; moving to
              a new spot when that fails), its pose seeds Planisferio, Planisferio confirms
  SURVEY      only with survey: true and a company without a dock: look at the walls
              with the logo detector (survey: false: see OPENING below)
  PLAN_ROUTE  the inspection route along every obstacle edge (route.py)
  PATROL      drive to the next viewpoint, stop, collect the FAR box detector for ~2 s
              (with boxes_always_on it runs the whole time); the nearest new box
              starts a BOX_TASK
  RESUME      back to the viewpoint where the box was seen (more boxes may be there)

Box task (one box at a time)

  approach_mode 'vision' (default): Sendero near the box, then the camera docks
  (box_dock.py), measuring only while the robot stands still:
  APPROACH (Sendero to dock_look_gap in front of the box) ─> BOX_LOOK (the face line:
     its center and direction, median of the frames) ─> BOX_MOVE (turn - drive - turn
     onto the line, square, at dock_pre_gap) or BOX_ROLL (already near the line: roll
     along it) ─> BOX_LOOK (again, close: the QR code; no QR: no_qr_company) ─> BOX_ROLL
     (along the line by odometry to dock_handoff_gap; the LiDAR caps it) ─> PICK
     (pick_back) ─> DELIVER; PickBox fails: back to the pre-pose, BOX_LOOK, ...
  approach_mode 'sendero':
  APPROACH ─> ACQUIRE ─> INSPECT (faces, QR) ─> ALIGN ─> CLOSE_IN ─> PICK ─> DELIVER
     DELIVER ─> CONFIRM_LOGO ─> DOCK_ALIGN ─> DOCK_IN ─> SET_DOWN ─> DOCK_OUT ─> DONE
     company's dock unknown: OPENING_GO (in front of the nearest dock opening by the
                drop zone) ─> OPENING_LOOK (logo detector names it) ─> its company:
                DOCK_ALIGN ...; another company: remembered, next opening
     no QR:     DELIVER to the drop zone (or a free area) ─> SET_DOWN (floor)
                ─> INSPECT around it ─> ALIGN ...
     no dock:   DELIVER to the drop zone (or a free area) ─> SET_DOWN (floor) ─> DONE
                (left there, marked)

Operator: pause() cancels motion and any forklift action and keeps the place in the
task; resume() re-enters the interrupted step (a forklift step restarts from ALIGN).
A failure the robot cannot handle alone (no ArUco found, a set-down that fails while
holding the box) sets `error`; the Program Manager pauses and S calls resume().

Distances in front of a box are GAPS: from the robot's front (robot_front_x ahead of
base_link) to the box face.
"""
# Author: Raymundo Gomez

import collections
import math
import os
import time

import numpy as np
from dataclasses import asdict, dataclass, field

from main_ros.restock import box_dock as BD
from main_ros.restock import geometry as G
from main_ros.restock import mission_store as ms
from main_ros.restock.docks import (Dock, find_docks, find_openings, free_area_near,
                                    logo_offset, mouth_center, own_logo, recess_depth,
                                    wall_normal)
from main_ros.restock.zones import (DROP_ZONE, open_direction, Zone, ZoneConfig, drop_zone,
                                    zones_from_markers)
from main_ros.restock.geometry import wrap
from main_ros.restock.grid import OccupancyMap
from main_ros.restock.route import RouteConfig, plan_route

# Mission-level states (shown by the monitor); box-task phases are the sub-state.
LOAD, LOCALIZE, SURVEY, PLAN_ROUTE = 'LOAD', 'LOCALIZE', 'SURVEY', 'PLAN_ROUTE'
PATROL, BOX_TASK, RESUME, COMPLETE = 'PATROL', 'BOX_TASK', 'RESUME', 'COMPLETE'

PHASE_STATE = {
    'LOAD': LOAD, 'LOCALIZE': LOCALIZE, 'SURVEY_GO': SURVEY, 'SURVEY_LOOK': SURVEY,
    'SURVEY_PLAN': SURVEY, 'PLAN_ROUTE': PLAN_ROUTE, 'PATROL_GO': PATROL, 'PATROL_LOOK': PATROL,
    'RESUME_GO': RESUME, 'COMPLETE': COMPLETE,
}

# Where a paused / failed step starts again on resume() (default: the step itself).
RESUME_AT = {
    'CLOSE_IN': 'ALIGN', 'PICK': 'ALIGN', 'BACK_OFF': 'ALIGN', 'ALIGN_CHECK': 'ALIGN',
    'DOCK_ALIGN': 'DELIVER_GO', 'DOCK_IN': 'DELIVER_GO', 'DOCK_OUT': 'DELIVER_GO',
    'POST_PICK': 'DELIVER_GO', 'SURVEY_LOOK': 'SURVEY_GO', 'PATROL_LOOK': 'PATROL_LOOK',
    'OPENING_LOOK': 'OPENING_GO',
    'BOX_LOOK': 'BOX_LOOK', 'BOX_MOVE': 'BOX_LOOK', 'BOX_ROLL': 'BOX_LOOK',
}
# SET_DOWN restarts itself (the box is still held), see _enter_SET_DOWN.

# Phases whose start places the robot on the face line by odometry: entered only with a
# fresh odometry pose (a busy Jetson can hold the odometry callbacks back for a few
# seconds). Without one they wait up to pose_wait_s, then look at the box again.
NEEDS_ODOM = ('BOX_MOVE', 'BOX_ROLL')

# Phases in which Planisferio and the EKF are compared (the robot drives on the map).
CROSSCHECK = ('PATROL_GO', 'RESUME_GO', 'APPROACH', 'INSPECT_GO', 'DELIVER_GO', 'SURVEY_GO',
              'OPENING_GO')

VISION = ('box_far', 'box_target', 'qr', 'logos')


@dataclass
class RestockSettings:
    """All limits and distances (config/restock.yaml, section restock)."""
    companies: tuple = ('soriene', 'emezon', 'walnut')
    # Robot geometry and the distances in front of a box (gaps from the robot's front).
    robot_front_x: float = 0.12        # m, base_link -> front of the robot (MEASURE)
    inspect_gap: float = 0.25          # m, gap while looking at a face (whole face in view)
    # Gap of the APPROACH (a Sendero goal): far enough from the box that the goal is out
    # of the box's inflated costmap (Sendero would move the goal and creep). From there
    # the Align action (made for close quarters) brings the robot square to the face.
    approach_gap: float = 0.45
    # How the robot gets to a box: 'vision' = Sendero to about half a metre in front of
    # it, then the camera docks (box_dock.py): measure the face standing still, move
    # onto its center line at the pre-pose, measure again and read the QR code, roll
    # straight in to the forklift hand-off. 'sendero' = the old Sendero + Align path.
    approach_mode: str = 'vision'
    # Gaps, fork tips -> face. pick_back takes the box from axle -> face 0.218 .. 0.368 m,
    # i.e. 0.04 .. 0.19 m from the fork tips: dock_handoff_gap sits in the middle.
    dock_look_gap: float = 0.55        # Sendero stops here (out of the box's costmap)
    dock_pre_gap: float = 0.30         # pre-pose: square, centered, QR read (whole box in view)
    dock_handoff_gap: float = 0.12     # where PickBox (pick_back) starts
    # The box detector that runs the whole time (Sendero leg, moves): the far model.
    dock_stream: str = 'box_far'
    # The ones a LOOK reads (the robot stands still): the far and the near model
    # together (more chances to see the box; the near one runs only during looks).
    dock_streams: tuple = ('box_far', 'box_target')
    # The QR code as a second source: where the detectors miss the box, its corners put
    # the face (box_dock.qr_face). qr_size_m: its side [m], the black square edge to edge
    # (no white border); 0 = learn it from the looks that see both box and QR code.
    qr_size_m: float = 0.060
    dock_min_qr: int = 2               # QR sightings a look needs to place the face
    dock_qr_spread_deg: float = 3.0    # QR planes that scatter more: their direction unused
    dock_look_s: float = 1.0           # s of frames per look (after look_settle_s)
    dock_look_max_s: float = 3.0       # a look with too few frames goes on this long
    dock_min_frames: int = 3
    dock_near_spread_m: float = 0.012  # a pre-pose look scattered more: it looks longer
    # A rack box's face direction is the rack's axis on the map, unless the bottom edge
    # of its outline says otherwise by more than this (then the image's direction: a box
    # on the floor that was taken for a shelf box). pick_back accepts 5 deg.
    dock_map_agree_deg: float = 4.0
    dock_mask_spread_deg: float = 4.0  # outlines that disagree more than this: not used
    dock_match_m: float = 0.30         # m, a box is ours this close to where we track it
    dock_track_m: float = 0.40         # ... while Sendero drives (the sighting is rough)
    dock_match_far_m: float = 0.60     # first look: the nearest box this close, if unique
    dock_match_near_m: float = 0.10    # ... once a look has measured it
    # Where the box was spotted from far away is rough ALONG the line of sight it was
    # seen on (its range comes from its size in the image), but exact SIDEWAYS (its
    # bearing). Until the first look has measured it, a box is ours only inside that
    # band: at most dock_spot_across_m sideways of the spotting ray, and along it at most
    # dock_spot_range_frac of the spotting range (at least dock_spot_along_min_m). A
    # neighbour beside it on the rack is never taken for it, even when ours is missed.
    dock_spot_across_m: float = 0.18
    dock_spot_range_frac: float = 0.40
    dock_spot_along_min_m: float = 0.12
    # First look finds no box in that band, but the same box steadily beside it (the
    # spotting bearing was off, e.g. spotted while turning): take that box instead, once,
    # if it stands at most this far from where ours was spotted. Any box will do: its QR
    # code decides where it goes.
    dock_reanchor_m: float = 0.70
    # 'turn to the box in the image': only toward a box this close in bearing to ours
    dock_hint_deg: float = 15.0
    dock_roll_m: float = 0.04          # after the first look: this close to the face line
    dock_roll_deg: float = 12.0        # and this square, roll along it; else turn-drive-turn
    dock_in_m: float = 0.03            # at the pre-pose: this close and square to roll in
    dock_in_deg: float = 8.0
    dock_roll_min_m: float = 0.15      # rolling in corrects only over this much way
    dock_max_moves: int = 3            # turn-drive-turn moves onto the line, at most
    dock_speed: float = 0.08           # m/s rolling along the line
    dock_min_speed: float = 0.04       # m/s (the ports raise it to the base's floor)
    # m, the line follower's sideways correction ends this far before the stop; the
    # rest only squares the robot up
    dock_finish_m: float = 0.03
    dock_max_w: float = 0.6            # rad/s
    dock_backoff_m: float = 0.20       # box not found at the Sendero stop: back off, look again
    dock_timeout_s: float = 120.0
    dock_goal_m: float = 0.06          # the Sendero leg ends this close to its goal,
    dock_still_s: float = 4.0          # or once Sendero has left the robot still this long
    # The LiDAR (sim 15.5 cm up, robot ~20 cm) is at or above the boxes' tops (13.5 cm
    # box on a 2 cm shelf): along the face's center line it sees the rack's back panel or
    # a wall BEHIND the box, at least dock_lidar_behind behind its face, or the box's own
    # top / face (told apart by width: a panel is wider than a box). So the face is
    # never farther than a panel less dock_lidar_behind, nor than the box the LiDAR sees
    # (beyond dock_lidar_face_tol): the robot never rolls closer than the hand-off,
    # whatever the camera says (box_dock.lidar_check).
    dock_lidar_half_width: float = 0.05
    dock_lidar_behind: float = 0.09
    dock_lidar_face_tol: float = 0.03
    lidar_sees_boxes: bool = False     # true: the Sendero path squares on the LiDAR
    # True: no box detector while Sendero drives to the chosen box. False (default): the
    # dock detector keeps running (warm, frames ready at the stop), ignored on the way.
    approach_vision_off: bool = False
    snap_face_deg: float = 25.0        # rack face from the map: snap to the map axes
    servo_log_s: float = 1.0           # s between "roll:" lines in the log
    # A rack box is picked by its face toward the free floor (normal from the map):
    # the robot must look at it within rack_face_deg, else Sendero drives in front.
    rack_face_deg: float = 35.0
    # QR only on the face the robot meets (true: drive round the box to the other faces).
    inspect_other_faces: bool = False
    # Company for a box whose QR is not read: it is picked and delivered there anyway
    # ('' = the old way: "data missing", set down in the drop zone / free area).
    no_qr_company: str = 'walnut'
    align_gap: float = 0.20            # m, gap of the aligned pose (camera + LiDAR see the face)
    ready_gap: float = 0.07            # m, gap handed to the forklift (PickBox)
    carry_gap: float = 0.02            # m, carried box: robot front -> box face
    back_off: float = 0.20             # m, reverse after a pick / a set-down on the floor
    align_yaw_tol_deg: float = 5.0
    align_tries: int = 2
    pick_tries: int = 2
    set_down_tries: int = 2
    max_off_axis_deg: float = 50.0     # faces seen this far off-axis count
    # Box and rack.
    box_width: float = 0.12
    box_depth: float = 0.10
    box_height: float = 0.12
    level_heights: tuple = (0.0, 0.19, 0.38)
    force_level: int = -1              # every box on this level (-1 = read it per box)
    # Vision timing.
    look_settle_s: float = 0.6         # after stopping / enabling, before frames count
    look_s: float = 2.0                # far box detector at a viewpoint
    read_s: float = 2.0                # QR reading at a face
    acquire_s: float = 1.5             # near detector after the approach
    logo_look_s: float = 1.5
    # Docks without a logo position from stage 2: the openings near the drop zone are
    # found on the map; the logo detector reads each one's company from here.
    opening_search: float = 2.5        # m around the drop zone
    opening_look_standoff: float = 0.75  # m in front of the opening's mouth
    opening_look_turn_deg: float = 15.0  # turned toward the logo (left of the opening)
    # carrying a box, Sendero may stop short of that pose: within this, the logo is read
    # from where the robot stands (after turning to the pose's heading)
    opening_near_m: float = 0.40
    logo_scan_deg: float = 25.0        # no logo in view: look this much left, then right
    # Logos placed by hand, {company: [x, y] or [x, y, facing_deg]} on the map (the robot
    # starts every mapping at the map origin, so they stay put). Each company's dock is
    # built from its logo alone: the opening fixed_dock_offset_m to the logo's RIGHT
    # (facing the wall, facing_deg = the direction into the wall; without it, from the
    # map's wall). It replaces what stage 2 saved, and the logo is not checked on site.
    fixed_logos: dict = field(default_factory=dict)
    fixed_dock_offset_m: float = 0.32  # logo center -> opening center, along the wall
    dock_center_from_map: bool = True  # re-center the opening between its walls on the map
    dock_center_max_shift_m: float = 0.12  # a larger shift is not believed (another gap)
    # DOCK_IN follows the dock's center line (odometry, anchored on Planisferio once
    # the robot stands still after squaring up)
    dock_in_line: bool = True
    fixed_dock_width_m: float = 0.40
    fixed_dock_depth_m: float = 0.50   # used when the map does not show the trailer's depth
    # The far box detector runs the whole restocking (not only at the viewpoints).
    boxes_always_on: bool = True
    # Debug (launch vision_debug:=true): every detector on the whole time, so the
    # Foxglove overlay (/vision/overlay) shows all of them; the logic is the same.
    vision_always_on: bool = False
    qr_pair_dt: float = 0.3            # s, QR and box outline must come from ~ the same frame
    logo_min_conf: float = 0.6
    require_logo: bool = False         # True: enter a dock only after its logo was seen
    # A dock's own logo hangs just LEFT of its opening (facing it); the logo seen to the
    # right of the opening is the next opening's. With the camera and the Planisferio
    # pose, each logo seen at an opening is placed on the wall and only the one on the
    # left names it (and corrects a dock that stage 2 put at the wrong opening).
    logo_side_check: bool = True
    logo_side_max_m: float = 0.6       # own logo: at most this far past the opening's left edge
    # Where boxes go: 'docks' = the company's dock (the drop zone only when there is
    # none, or the QR cannot be read); 'drop_zone' = every box to the drop zone.
    deliver_to: str = 'docks'
    # Squaring up in front of a trailer: 'odometry' = turn - drive - turn to the entrance
    # pose (break-away turns, like the box docking), again while more than these off;
    # 'sendero' = Sendero's Align action (its slow in-place turns stall the sim base).
    dock_align_mode: str = 'odometry'
    dock_align_xy_m: float = 0.03
    dock_align_deg: float = 4.0
    dock_align_tries: int = 3
    # Several boxes in one trailer: the first at the dock's inside point, each next one
    # dock_slot_gap in front of the last (the run remembers what it delivered). A trailer
    # is full when the next box would not be dock_min_inside_m past its mouth (the mouth
    # is dock_entrance_standoff_m in from the entrance pose, docks.py): that box goes to
    # the drop zone instead.
    dock_slot_gap: float = 0.03
    dock_min_inside_m: float = 0.02
    dock_entrance_standoff_m: float = 0.35
    # The first box goes this much deeper than the dock's inside point (the map's
    # inside point stops short of the trailer's back wall).
    dock_extra_in_m: float = 0.0
    # A trailer that looks full still takes the box (the boxes are taken out by hand):
    # it goes in until its near face is dock_overflow_in_m past the mouth. False: a
    # full trailer's box goes to the drop zone.
    dock_overflow: bool = False
    dock_overflow_in_m: float = 0.10
    # No dock for the box (no dock known, none shows its logo, its QR not read): carry
    # it to this company's dock instead of the drop zone ('' = the drop zone).
    fallback_dock: str = ''
    # Debug (launch deliver_only:=<company>): the run starts as if a box of that company
    # were on the forks. No real box: the lift goes up to debug_carry_height_mm, the robot
    # goes straight to delivery and the run ends after the set-down.
    debug_carry: str = ''
    debug_carry_height_mm: float = 31.0
    # Box selection.
    max_far_range: float = 3.0         # m, farther sightings are ignored (seen again later)
    # A box spotted while driving (the image and the pose not taken at the same instant,
    # the robot turning): stop and look again standing still before going for it.
    confirm_spot_while_driving: bool = True
    # A rack box's face from the map is turned toward the robot that sees it (a rack open
    # on both sides: the far side is never the one seen), unless seen nearly side-on.
    face_toward_viewer: bool = True
    flip_margin_deg: float = 15.0
    pose_wait_s: float = 3.0           # a look whose pose is stale waits this long for one
    # A navigation goal the robot does not move for this long is given up (retried
    # once): Sendero holding a goal without driving never blocks restocking. 0 = off.
    nav_stall_s: float = 25.0
    min_far_conf: float = 0.70         # far detector confidence that starts a box task
    # With boxes_always_on: a box seen while driving to a viewpoint stops the patrol
    # there (the route resumes at that viewpoint after the box).
    watch_while_driving: bool = True
    dup_radius: float = 0.20           # m, a sighting this close to a known box is that box
    refine_jump: float = 0.25          # m, near estimate this far from the far one: re-approach
    max_boxes_per_view: int = 6
    # Navigation.
    profile_patrol: str = 'transport'     # driving to boxes, faces and docks (precise)
    profile_carrying: str = 'carrying'
    profile_viewpoint: str = ''           # route / survey viewpoints ('' = profile_patrol)
    nav_timeout_s: float = 120.0
    align_timeout_s: float = 45.0
    drive_timeout_s: float = 20.0
    # forks higher than this [mm] when a pick starts or a box task ends: lowered first
    # (10: at the bottom the height topic can read ~6 mm after a re-zero, run of
    # 2026-12-07, and the robot lowered forks that were already down)
    forks_down_mm: float = 10.0
    # Into a trailer that stalls (a wheel caught on the trailer): having driven at least
    # this share of the way in, the box is set down where the robot is; less, it backs
    # out the way it came and waits at the entrance (Sendero has no path from inside).
    dock_in_set_down_frac: float = 0.5
    pick_timeout_s: float = 120.0
    set_down_timeout_s: float = 90.0
    # Localization.
    localize_timeout_s: float = 300.0  # no ArUco after this: ERROR (move the robot)
    search_step_deg: float = 30.0      # turn this much, then stand still and look
    search_pause_s: float = 1.5        # still time per step (the EKF collects detections)
    collect_wait_s: float = 12.0       # EKF COLLECT (marker seen) may take this long
    ekf_stable_s: float = 1.0
    confirm_timeout_s: float = 10.0
    confirm_tol_m: float = 0.30
    search_move_max: float = 1.0       # m per move of the start-up search
    max_disagreement_m: float = 0.30   # Planisferio vs EKF ...
    disagreement_s: float = 3.0        # ... for this long: stop and re-localize
    # Survey.
    survey: bool = True
    survey_look_s: float = 1.5
    route: dict = field(default_factory=dict)      # RouteConfig overrides

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ('companies', 'level_heights', 'dock_streams'):
            if k in known:
                known[k] = tuple(known[k])
        return cls(**known)

    @property
    def spec(self):
        return G.BoxSpec(self.box_width, self.box_depth, self.box_height,
                         tuple(self.level_heights), int(self.force_level))


@dataclass
class Box:
    """One box of the run (the registry)."""
    id: str
    x: float
    y: float
    level: int
    yaw: float = None              # outward normal of the pick face (map frame)
    front_yaw: float = None        # outward normal of the face with the QR code (seen)
    company: str = None
    status: str = 'new'            # new, carried, delivered, failed, lost, unknown, no_dock
    data_missing: bool = False
    viewpoint: int = -1            # route index it was spotted from
    dock: str = None
    picks: int = 0
    notes: list = field(default_factory=list)

    def record(self):
        d = asdict(self)
        for k in ('x', 'y', 'yaw'):
            if d[k] is not None:
                d[k] = round(float(d[k]), 3)
        return d


class World:
    """Everything Phase 2 knows about the arena (from the mission folder)."""

    def __init__(self, folder, grid, docks, logos, markers, route_cfg, zones=()):
        self.folder = folder
        self.zones = list(zones)               # [Zone], one per ArUco (zones.py)
        self.drop_zone = drop_zone(self.zones)
        self.grid = grid
        self.docks = dict(docks)               # company -> Dock
        self.logos = dict(logos)               # company -> (x, y, view_yaw)
        self.markers = list(markers)
        self.route_cfg = route_cfg
        self.trav = grid.traversable(route_cfg.robot_radius, route_cfg.clearance_margin)
        self.dropped = []                      # (x, y) of boxes left on the floor
        self.openings = []                     # [Dock] whose company is not known yet

    def find_openings(self, search=2.5):
        """The dock openings near the drop zone (or anywhere) that no known dock is."""
        near = self.drop_zone.center if self.drop_zone is not None else None
        known = [d.entrance for d in self.docks.values()]
        self.openings = [o for o in find_openings(self.grid, near, search)
                         if all(math.hypot(o.entrance[0] - k[0], o.entrance[1] - k[1]) > 0.25
                                for k in known)]
        return self.openings

    @classmethod
    def from_folder(cls, folder, route_cfg, zone_cfg=None):
        grid = OccupancyMap.from_files(os.path.join(folder, ms.MAP_YAML))
        saved = ms.read_yaml(os.path.join(folder, ms.DOCKS), {}) or {}
        docks = {d['company']: Dock.from_dict(d) for d in saved.get('docks', [])}
        logos = {}
        for lg in (ms.read_yaml(os.path.join(folder, ms.LOGOS), {}) or {}).get('logos', []):
            logos[lg['id']] = (lg['x'], lg['y'], lg.get('yaw'))
        markers = (ms.read_yaml(os.path.join(folder, ms.LANDMARKS), {}) or {}).get('markers', [])
        saved_zones = (ms.read_yaml(os.path.join(folder, ms.ZONES), {}) or {}).get('zones')
        if saved_zones is not None:
            zones = [Zone.from_dict(z) for z in saved_zones]
        else:                                   # an older mission folder: work them out now
            zones = zones_from_markers(grid, markers, zone_cfg)
        return cls(folder, grid, docks, logos, markers, route_cfg, zones)

    def free_spot(self, spec):
        """Where to set a box down near the docks, avoiding boxes already left there."""
        trav = self.trav.copy()
        clear_r = 0.30
        for x, y in self.dropped:                       # keep away from earlier drops
            r0, c0 = self.grid.world_to_cell(x, y)
            n = int(math.ceil(clear_r / self.grid.res)) + 1
            for r in range(r0 - n, r0 + n + 1):
                for c in range(c0 - n, c0 + n + 1):
                    if self.grid.inside(r, c):
                        wx, wy = self.grid.cell_to_world(r, c)
                        if math.hypot(wx - x, wy - y) <= clear_r:
                            trav[r, c] = False
        z = self.drop_zone
        if z is not None:                               # inside the drop zone
            inner = trav.copy()
            rr, cc = np.nonzero(inner)
            for r, c in zip(rr, cc):
                if not z.contains(*self.grid.cell_to_world(r, c), margin=0.15):
                    inner[r, c] = False
            spot = free_area_near(self.grid, inner, [z.center], radius_needed=0.0,
                                  search=z.size)
            if spot is not None:
                return spot
        pts = [d.entrance[:2] for d in self.docks.values()] or [self._center()]
        return free_area_near(self.grid, trav, pts)

    def _center(self):
        x0, x1, y0, y1 = self.grid.bounds()
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    def in_dock(self, x, y):
        """Inside a dock or the drop zone: a box there is delivered, not to be picked."""
        if self.drop_zone is not None and self.drop_zone.contains(x, y):
            return True
        return any(d.contains(x, y) for d in self.docks.values())

    def reachable(self, pose):
        r, c = self.grid.world_to_cell(pose[0], pose[1])
        return self.grid.inside(r, c) and bool(self.trav[r, c])


class RestockCore:
    """Phase-2 state machine. Call start(), then tick() at ~10 Hz."""

    def __init__(self, ports, settings=None, mission='restocking', folder=None, zone_cfg=None):
        self._fallback_for = None      # box id being carried to the fallback_dock
        self.p = ports
        self._gate_misses = []                      # boxes outside the spot band (log)
        self.zone_cfg = zone_cfg or ZoneConfig()      # older mission folders without zones.yaml
        self.s = settings or RestockSettings()
        self.mission = mission                  # 'restocking' (map loaded) or 'full'
        self.folder = folder
        self.spec = self.s.spec
        rc = RouteConfig()
        for k, v in (self.s.route or {}).items():
            if hasattr(rc, k):
                setattr(rc, k, math.radians(v) if k == 'fov' and v > 3.2 else v)
        self.route_cfg = rc
        self.world = None
        self.fixed_docks = set()                # companies whose dock is from fixed_logos
        self.route = []
        self.route_info = {}
        self.idx = 0                            # next viewpoint
        self.uncovered = 0
        self.boxes = []
        self.box = None                         # the box of the current task
        self.phase = 'IDLE'
        self.ph = {}                            # data of the current phase
        self.wait = None                        # pending motion / action
        self.paused = False
        self.error = ''
        self.done = False
        self.outcome = ''
        self.detail = ''
        self.events = collections.deque(maxlen=60)
        self.log = None
        self.started = None
        self._disagree_since = None
        self._resume_after_localize = None
        self._localize_start = None
        self._nav_retry = {}
        self.boxes_here = 0
        self.inspect = None
        self.survey_views, self.survey_idx = [], 0
        self.dock = self._new_dock()
        self._match_fits = []

    @staticmethod
    def _new_dock():
        """State of the vision docking of the current box (box_dock.py)."""
        return {'moves': 0, 'backoffs': 0, 'turns': 0, 'line': None, 'line_map': None,
                'qr': {}, 'lidar': None, 'gap': None, 'map_yaw': None, 'spot': None,
                'reanchors': 0}

    def _vision_mode(self):
        return str(self.s.approach_mode).lower() == 'vision'

    # =====================================================================
    # operator interface (called by the Program Manager)
    # =====================================================================
    def start(self):
        self.started = self.p.now()
        self._goto('LOAD')

    def pause(self):
        """Hold the robot; resume() continues the interrupted step."""
        if self.paused or self.done:
            return
        self.paused = True
        self._stop_everything(cancel_forklift=True)
        self._event(f'paused in {self.phase}')

    def resume(self):
        """Continue after pause() or after an error the operator fixed."""
        if self.done:
            return
        self.paused = False
        if self.error:
            self._event(f'retrying after: {self.error}')
            self.error = ''
        if self.ph.get('_resume'):
            self._goto(self.ph['_resume'], **self.ph.get('_args', {}))
            return
        again = RESUME_AT.get(self.phase, self.phase)
        if again == 'ALIGN' and self._vision_mode():
            again = 'BOX_LOOK'                  # a forklift step: measure again first
        # Arguments belong to the interrupted step; a different restart step starts fresh.
        self._goto(again, **(self.ph.get('_args', {}) if again == self.phase else {}))

    def abort(self, why='stopped by the operator'):
        """X: stop for good (the Program Manager closes everything afterwards)."""
        self._stop_everything(cancel_forklift=True)
        if not self.done:
            self._finish(f'ABORTED: {why}')

    # =====================================================================
    # tick
    # =====================================================================
    def tick(self):
        if self.paused or self.error or self.done:
            return
        now = self.p.now()
        if self.wait is not None:
            self._poll_wait(now)
            if self.phase == 'PATROL_GO' and self.wait is not None:
                self._watch_far_box(now)
            elif self.phase == 'APPROACH' and self.wait is not None and self._vision_mode():
                self._track_box(now)
                if self.wait is not None:
                    self._watch_sendero_leg(now)
            elif self.phase in ('OPENING_GO', 'DELIVER_GO') and self.wait is not None:
                self._watch_opening_leg(now)
        elif 'odom_wait_until' in self.ph:
            self._tick_odom_wait(now)
        else:
            handler = getattr(self, '_tick_' + self.phase, None)
            if handler is not None:
                handler(now)
        if not (self.paused or self.error or self.done):
            self._crosscheck(now)
            self._watch_drop_zone(now)
            self._show_zones(now)

    def _show_zones(self, now, force=False):
        """Publish the zones (and the docks, one colour per company) again every few
        seconds, so Foxglove shows them whenever it subscribes (a latched message alone
        is not always replayed by the bridge)."""
        if self.world is None or (not force and now < getattr(self, '_zones_next', 0.0)):
            return
        if not force:
            self._zones_next = now + 3.0
        docks = getattr(self.p, 'show_docks', None)
        if docks:
            docks(list(self.world.docks.values()), list(self.world.openings))
        show = getattr(self.p, 'show_zones', None)
        if show:
            show(self.world.zones)

    def _watch_drop_zone(self, now):
        """No drop zone in the mission folder (its ArUco was not seen while mapping): take
        it from the landmark mapper as soon as the camera sees that marker now."""
        w = self.world
        if w is None or w.drop_zone is not None or now < getattr(self, '_dz_next', 0.0):
            return
        self._dz_next = now + 2.0
        lm = self.p.landmarks() or {}
        ids = [i for i, label in self.zone_cfg.labels.items() if label == DROP_ZONE]
        seen = [m for m in lm.get('markers', []) if int(m.get('id', -1)) in ids]
        if not seen:
            return
        z = zones_from_markers(w.grid, seen[:1], self.zone_cfg)[0]
        w.zones = [q for q in w.zones if q.marker_id != z.marker_id] + [z]
        w.drop_zone = z
        self._event(f'drop zone found: ArUco {z.marker_id} seen now, zone at '
                    f'({z.center[0]:.2f}, {z.center[1]:.2f})')
        if w.docks:
            self._event('trailer capacity (boxes one behind the other): ' + ', '.join(
                f'{c} {self._dock_capacity(d)}' for c, d in sorted(w.docks.items())))
        show = getattr(self.p, 'show_zones', None)
        if show:
            show(w.zones)
        if any(c not in w.docks for c in self.s.companies):
            w.find_openings(self.s.opening_search)    # now near the drop zone
        try:
            ms.write_yaml(os.path.join(self.folder, ms.ZONES),
                          {'zones': [q.to_dict() for q in w.zones]})
        except OSError as exc:
            self._event(f'cannot write zones.yaml: {exc}')

    # =====================================================================
    # phase plumbing
    # =====================================================================
    def _goto(self, phase, **args):
        if phase != self.phase:
            self._event(f'{self.phase} -> {phase}')
        self.phase = phase
        self.ph = {'t0': self.p.now(), '_args': args}
        self.wait = None
        if phase in NEEDS_ODOM and self._odom() is None:
            self.ph['odom_wait_until'] = self.p.now() + self.s.pose_wait_s
            self.detail = f'{phase}: waiting for fresh odometry'
            return
        enter = getattr(self, '_enter_' + phase, None)
        if enter is not None:
            enter(**args)

    def _tick_odom_wait(self, now):
        """A NEEDS_ODOM phase entered without a fresh odometry pose: start it once the
        odometry is back, or look at the box again after pose_wait_s."""
        if self._odom() is not None:
            self.ph.pop('odom_wait_until')
            enter = getattr(self, '_enter_' + self.phase, None)
            if enter is not None:
                enter(**self.ph['_args'])
            return
        if now >= self.ph['odom_wait_until']:
            ages = getattr(self.p, 'pose_ages', lambda: {})()
            age = ', '.join(f'{k} {v:.1f} s old' if v is not None else f'{k} none'
                            for k, v in ages.items())
            box = self.box.id if self.box else '-'
            self._event(f'{box}: no fresh odometry for {self.phase} ({age}): looking again')
            self._goto('BOX_LOOK', stage='near' if self.phase == 'BOX_ROLL' else 'far')

    def _await(self, handle, timeout, ok, fail, what, nav=False):
        """Wait for a motion / action handle; then ok() or fail(reason). nav: a Sendero
        goal, also given up when the robot does not move for nav_stall_s."""
        if handle is None:
            fail(f'{what}: not available')
            return
        now = self.p.now()
        self.wait = {'h': handle, 'until': now + timeout, 'ok': ok, 'fail': fail,
                     'what': what, 'nav': nav, 'moved_at': now, 'last': None}

    def _poll_wait(self, now):
        w = self.wait
        h = w['h']
        if h.done():
            self.wait = None
            ok, msg = h.result()
            if ok:
                w['ok']()
            else:
                w['fail'](f'{w["what"]}: {msg}')
            return
        if now > w['until']:
            self.wait = None
            try:
                h.cancel()
            except Exception:                  # noqa: BLE001
                pass
            w['fail'](f'{w["what"]}: timed out')
            return
        if w.get('nav') and self.s.nav_stall_s > 0 and self._stalled(w, now):
            self.wait = None
            try:
                h.cancel()
            except Exception:                  # noqa: BLE001
                pass
            w['fail'](f'{w["what"]}: no progress (the robot did not move for '
                      f'{self.s.nav_stall_s:.0f} s)')

    def _stalled(self, w, now):
        """True when the robot has not moved (3 cm) nor turned (0.1 rad) for nav_stall_s
        while a navigation goal is active: Sendero holds it without driving."""
        pose = self.p.slam_pose()
        if pose is None:
            return False
        last = w.get('last')
        if last is None or math.hypot(pose[0] - last[0], pose[1] - last[1]) > 0.03 \
                or abs(wrap(pose[2] - last[2])) > 0.1:
            w['last'], w['moved_at'] = tuple(pose), now
            return False
        return now - w['moved_at'] > self.s.nav_stall_s

    def _stop_everything(self, cancel_forklift):
        if self.wait is not None:
            try:
                self.wait['h'].cancel()
            except Exception:                  # noqa: BLE001
                pass
            self.wait = None
        self.p.cancel_motion()
        if cancel_forklift:
            self.p.cancel_forklift()
        for v in VISION:
            self.p.enable(v, False)

    # Phases in which the robot is searching for boxes: with boxes_always_on the far
    # detector runs through all of them (a box seen while driving stops the patrol).
    # Everywhere else (Sendero driving to a chosen box, the moves onto the face, rolling
    # in, the pick, the delivery) every model is off unless a phase asks for one.
    SEARCH_PHASES = ('PATROL_GO', 'PATROL_LOOK')

    def _qr_if_needed(self):
        """('qr',) while this box's company is unknown, else () (already read)."""
        box = self.box
        return ('qr',) if box is None or box.company is None else ()

    def _vision(self, *on, quiet=False):
        """Switch the detectors: only `on` run, plus the far detector while searching
        (boxes_always_on). quiet: not even that."""
        if self.s.boxes_always_on and self.world is not None and not quiet and \
                self.phase in self.SEARCH_PHASES:
            on = tuple(on) + ('box_far',)
        if self.s.vision_always_on:
            on = VISION
        for v in VISION:
            self.p.enable(v, v in on)

    def _hold_error(self, reason, retry_phase=None, **args):
        """Stop and wait for the operator (S retries `retry_phase`)."""
        self._stop_everything(cancel_forklift=False)
        self.error = reason
        self.ph['_resume'] = retry_phase or self.phase
        self.ph['_args'] = args
        self._event('ERROR: ' + reason)

    # ── navigation with one retry ────────────────────────────────────────
    def _nav(self, pose, profile, ok, fail, what):
        key = (round(pose[0], 2), round(pose[1], 2))

        def failed(reason):
            if self._nav_retry.get(key, 0) < 1:
                self._nav_retry[key] = 1
                self._event(f'{reason}; clearing the costmaps and trying once more')
                self.p.clear_costmaps()
                self._await(self.p.navigate(pose, profile), self.s.nav_timeout_s,
                            done, fail, what, nav=True)
            else:
                fail(reason)

        def done():
            self._nav_retry.pop(key, None)
            ok()

        self._nav_retry.pop(key, None)
        self._await(self.p.navigate(pose, profile), self.s.nav_timeout_s, done, failed, what,
                    nav=True)

    # ── vision collection ────────────────────────────────────────────────
    def _start_look(self, streams, seconds):
        self._vision(*streams)
        self.ph['look_from'] = self.p.now() + self.s.look_settle_s
        self.ph['look_until'] = self.ph['look_from'] + seconds
        self.ph['streams'] = streams

    def _look_done(self, now):
        return now >= self.ph.get('look_until', 0.0)

    def _messages(self, stream):
        return self.p.messages(stream, self.ph.get('look_from', 0.0))

    # =====================================================================
    # LOAD
    # =====================================================================
    def _enter_LOAD(self):
        self.detail = 'Loading the mission folder...'
        try:
            folder = self.folder or self.p.mission_folder()
            self.world = World.from_folder(folder, self.route_cfg, self.zone_cfg)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._hold_error(f'cannot load the mission folder: {exc}', 'LOAD')
            return
        self.folder = self.world.folder
        self.log = ms.MissionLog(self.folder)
        self._vision()                          # every detector idle
        self.p.set_carrying(False)
        w = self.world
        self._apply_fixed_logos(w)
        missing = [c for c in self.s.companies if c not in w.docks]
        if int(self.s.force_level) >= 0:
            lv = int(self.s.force_level)
            self._event(f'force_level {lv}: every box is taken to be on level {lv} '
                        f'({100 * self._level_z(lv):.0f} cm), the camera is not asked')
        self._event(f'mission folder {self.folder}: {len(w.markers)} markers, '
                    f'docks {sorted(w.docks)}' + (f', NO dock for {missing}' if missing else '')
                    + (f', drop zone at ({w.drop_zone.center[0]:.2f}, '
                       f'{w.drop_zone.center[1]:.2f})' if w.drop_zone else ', NO drop zone'))
        show = getattr(self.p, 'show_zones', None)
        if show:
            show(w.zones)
        if missing:
            ops = w.find_openings(self.s.opening_search)
            self._event(f'{len(ops)} dock opening(s) without a known company'
                        + (' near the drop zone' if w.drop_zone else '')
                        + ': the logo detector reads them when a box goes there')
        if str(self.s.debug_carry or '').strip():
            self._goto('DEBUG_CARRY')
        elif self.mission == 'full' or self.p.slam_localized():
            self._goto(self._after_localize())
        else:
            self._goto('LOCALIZE')

    def _apply_fixed_logos(self, w):
        """fixed_logos (restock.yaml): each company's dock built from its hand-placed
        logo: the opening fixed_dock_offset_m to the logo's right, facing the wall. It
        replaces the dock stage 2 saved, and its logo is never checked on site."""
        self.fixed_docks = set()
        for company, v in (self.s.fixed_logos or {}).items():
            c = str(company).strip().lower()
            try:
                lx, ly = float(v[0]), float(v[1])
                facing = math.radians(float(v[2])) if len(v) > 2 else None
            except (TypeError, ValueError, IndexError):
                self._event(f'fixed_logos: {company}: {v} is not [x, y] or [x, y, deg]: '
                            'ignored')
                continue
            d = self._fixed_dock(w.grid, c, lx, ly, facing)
            if d is None:
                self._event(f'fixed_logos: {c}: no wall by the logo at ({lx:.2f}, {ly:.2f}) '
                            'on the map: give its facing_deg ([x, y, deg])')
                continue
            w.docks[c] = d
            w.logos[c] = (lx, ly, None)
            self.fixed_docks.add(c)
            self._event(f'fixed_logos: the {c} dock at ({d.entrance[0]:.2f}, '
                        f'{d.entrance[1]:.2f}, {math.degrees(d.entrance[2]):.0f} deg), '
                        f'{d.depth:.2f} m deep (logo at {lx:.2f}, {ly:.2f})')
        if self.fixed_docks:
            self._save_docks()

    def _fixed_dock(self, grid, company, lx, ly, facing=None):
        """The Dock to the right of a logo at (lx, ly) on the wall, facing `facing`
        (into the wall; None: the map's wall there, snapped to 90 deg)."""
        if facing is None:
            normal = wall_normal(grid, (lx, ly))
            if normal is None:
                return None
            facing = wrap(round(wrap(normal + math.pi) / (math.pi / 2)) * (math.pi / 2))
        cf, sf = math.cos(facing), math.sin(facing)
        right = (math.cos(facing - math.pi / 2), math.sin(facing - math.pi / 2))
        off = self.s.fixed_dock_offset_m
        mouth = (lx + off * right[0], ly + off * right[1])
        width = self.s.fixed_dock_width_m
        # the opening's real middle on the map, between its two side walls: the robot
        # aims there, not at the hand-set offset from the logo
        found = mouth_center(grid, mouth, facing) if self.s.dock_center_from_map else None
        if found is not None and abs(found[0]) <= self.s.dock_center_max_shift_m:
            shift, width = found
            mouth = (mouth[0] - shift * right[0], mouth[1] - shift * right[1])
            if abs(shift) >= 0.01:
                self._event(f'fixed_logos: {company}: opening middle on the map '
                            f'{100 * shift:+.1f} cm {"left" if shift > 0 else "right"} of '
                            f'the logo offset, {100 * width:.0f} cm wide')
        depth = recess_depth(grid, mouth, facing)
        if depth < 0.25:                         # the trailer not on the map: assume it
            depth = self.s.fixed_dock_depth_m
        stand = self.s.dock_entrance_standoff_m
        entrance = (mouth[0] - stand * cf, mouth[1] - stand * sf, facing)
        go_in = min(0.6 * depth, 0.6)
        inside = (mouth[0] + go_in * cf, mouth[1] + go_in * sf, facing)
        return Dock(company, entrance, inside, width, depth, (lx, ly))

    def _enter_DEBUG_CARRY(self):
        """deliver_only: a box of debug_carry 'on the forks' (none really), the lift up
        to the carrying height, then straight to delivery."""
        company = str(self.s.debug_carry).strip().lower()
        if company not in self.s.companies:
            self._hold_error(f'deliver_only: unknown company "{company}" '
                             f'(one of {", ".join(self.s.companies)})', 'DEBUG_CARRY')
            return
        pose = self.p.slam_pose() or self.p.odom_pose() or (0.0, 0.0, 0.0)
        box = Box('debug_box', float(pose[0]), float(pose[1]), 0, yaw=float(pose[2]),
                  company=company, status='carried')
        self.boxes.append(box)
        self.box = box
        self.p.set_carrying(True)
        h = float(self.s.debug_carry_height_mm)
        self._event(f'deliver_only: carrying a {company} box (no real box), forks up to '
                    f'{h:.0f} mm, then delivery')
        self.detail = f'deliver_only: forks up to {h:.0f} mm'
        lift = getattr(self.p, 'lift_to', None)
        if lift is None:
            self._goto('DELIVER_GO')
            return
        self._await(lift(h), self.s.set_down_timeout_s, lambda: self._goto('DELIVER_GO'),
                    lambda r: (self._event(r), self._goto('DELIVER_GO')), 'forks up')

    def _viewpoint_profile(self):
        """Sendero profile for the route and survey viewpoints: quick stops (patrol in
        sendero_puzzlebot.yaml); boxes, faces and docks keep profile_patrol."""
        return self.s.profile_viewpoint or self.s.profile_patrol

    def _after_localize(self):
        missing = [c for c in self.s.companies if c not in self.world.docks]
        return 'SURVEY_PLAN' if (missing and self.s.survey) else 'PLAN_ROUTE'

    # =====================================================================
    # LOCALIZE: EKF finds an ArUco, seeds Planisferio, Planisferio confirms
    # =====================================================================
    def _enter_LOCALIZE(self, relocalize=False):
        self.ph.update(step='search', t_step=self.p.now(), turned=0.0, stable_since=None,
                       moves=0, seeds=0, collect_since=None)
        self._localize_start = self._localize_start or self.p.now()
        if relocalize:
            self.p.ekf_relocalize()
        if not self.world.markers:
            self.detail = ('No ArUco marker in the mission folder: give Planisferio the pose '
                           '(Foxglove 2D Pose Estimate on /initialpose).')
        else:
            self.detail = 'Localizing: looking for an ArUco marker...'

    def _tick_LOCALIZE(self, now):
        ph = self.ph
        if now - self._localize_start > self.s.localize_timeout_s:
            self._localize_start = None
            self._hold_error('no ArUco marker found during the start-up search '
                             f'({self.s.localize_timeout_s:.0f} s): move the robot where it '
                             'can see one, then press S', 'LOCALIZE')
            return
        if not self.world.markers:                      # only the operator can help
            if self.p.slam_localized():
                self._localized()
            return
        status = self.p.ekf_status()
        ekf = self.p.ekf_pose()
        if ph['step'] == 'search':
            if status == 'TRACK' and ekf is not None:
                ph['stable_since'] = ph['stable_since'] or now
                if now - ph['stable_since'] >= self.s.ekf_stable_s:
                    self.p.seed_slam(ekf)
                    ph['seeds'] += 1
                    ph['step'], ph['t_seed'] = 'confirm', now
                    self.detail = 'Localizing: EKF tracks; Planisferio confirms the pose...'
                return
            ph['stable_since'] = None
            if status == 'COLLECT':                 # a marker is in view: stand still
                ph['collect_since'] = ph['collect_since'] or now
                if now - ph['collect_since'] < self.s.collect_wait_s:
                    self.detail = 'Localizing: marker in view, the EKF is collecting...'
                    return
            ph['collect_since'] = None
            if status == 'FAILED':
                self.p.ekf_relocalize()
            if now - ph['t_step'] < self.s.search_pause_s:
                return
            step = math.radians(self.s.search_step_deg)
            if ph['turned'] + step > 2 * math.pi + 1e-6:
                self._search_move()                 # a full turn here without a marker
                return
            self.detail = (f'Localizing: turning to find a marker '
                           f'({math.degrees(ph["turned"]):.0f} deg so far)')

            def turned():
                ph['turned'] += step
                ph['t_step'] = self.p.now()

            def fail(reason):
                self._event(reason)
                turned()
            self._await(self.p.rotate(step), self.s.drive_timeout_s, turned, fail,
                        'search turn')
            return
        if ph['step'] == 'confirm':
            slam = self.p.slam_pose()
            if (self.p.slam_localized() and slam is not None and ekf is not None
                    and math.hypot(slam[0] - ekf[0], slam[1] - ekf[1]) <= self.s.confirm_tol_m):
                self._localized()
                return
            if now - ph['t_seed'] > self.s.confirm_timeout_s:
                if ph['seeds'] < 2 and ekf is not None:
                    self._event('Planisferio did not confirm the EKF pose: seeding again')
                    self.p.seed_slam(ekf)
                    ph['seeds'] += 1
                    ph['t_seed'] = now
                else:
                    self._event('Planisferio rejects the EKF pose: localizing again')
                    self.p.ekf_relocalize()
                    ph.update(step='search', t_step=now, turned=0.0, stable_since=None, seeds=0)

    def _search_move(self):
        """Drive to an open direction (LiDAR, no map pose needed), then search again."""
        free = self.p.scan_free_direction()
        ph = self.ph
        ph['moves'] += 1
        if free is None:
            self._event('start-up search: no open direction in the scan')
            self.p.ekf_relocalize()
            ph.update(t_step=self.p.now(), turned=0.0)
            return
        bearing, room = free
        dist = max(0.0, min(self.s.search_move_max, room - 0.40))
        self._event(f'start-up search: no marker here, moving {dist:.2f} m '
                    f'toward {math.degrees(bearing):.0f} deg')
        self.detail = 'Localizing: no marker in view, moving to a new spot...'

        def moved():
            self.p.ekf_relocalize()
            ph.update(t_step=self.p.now(), turned=0.0, step='search')

        def fail(reason):
            self._event(reason)
            moved()

        def turned():
            self._await(self.p.drive_straight(dist), self.s.drive_timeout_s, moved, fail,
                        'search move')
        self._await(self.p.rotate(bearing), self.s.drive_timeout_s, turned, fail, 'search turn')

    def _localized(self):
        self._localize_start = None
        pose = self.p.slam_pose()
        self._event('localized at ' + (f'({pose[0]:.2f}, {pose[1]:.2f}, '
                                       f'{math.degrees(pose[2]):.0f} deg)' if pose else '?'))
        back = self._resume_after_localize
        self._resume_after_localize = None
        if back:
            self._goto(back[0], **back[1])
        else:
            self._goto(self._after_localize())

    def _crosscheck(self, now):
        """Planisferio and the EKF disagree for too long: stop and re-localize."""
        if self.phase not in CROSSCHECK or self.p.ekf_status() != 'TRACK':
            self._disagree_since = None
            return
        a, b = self.p.slam_pose(), self.p.ekf_pose()
        if a is None or b is None:
            return
        if math.hypot(a[0] - b[0], a[1] - b[1]) <= self.s.max_disagreement_m:
            self._disagree_since = None
            return
        self._disagree_since = self._disagree_since or now
        if now - self._disagree_since >= self.s.disagreement_s:
            self._disagree_since = None
            self._event(f'Planisferio and the EKF disagree by '
                        f'{math.hypot(a[0] - b[0], a[1] - b[1]):.2f} m: re-localizing')
            back = (RESUME_AT.get(self.phase, self.phase), self.ph.get('_args', {}))
            self._stop_everything(cancel_forklift=False)
            self._resume_after_localize = back
            self._localize_start = None
            self._goto('LOCALIZE', relocalize=True)

    # =====================================================================
    # SURVEY: find the docks that are missing (logo detector at viewpoints)
    # =====================================================================
    def _enter_SURVEY_PLAN(self):
        start = self.p.slam_pose() or (0.0, 0.0, 0.0)
        r = plan_route(self.world.grid, start, self.route_cfg)
        self.ph['views'] = list(r.viewpoints)
        self.survey_views = list(r.viewpoints)
        self.survey_idx = 0
        missing = [c for c in self.s.companies if c not in self.world.docks]
        self._event(f'survey for the docks of {missing}: {len(r.viewpoints)} viewpoints')
        self._goto('SURVEY_GO')

    def _enter_SURVEY_GO(self):
        if self.survey_idx >= len(self.survey_views):
            self._event('survey finished; still no dock for '
                        f'{[c for c in self.s.companies if c not in self.world.docks]}')
            self._goto('PLAN_ROUTE')
            return
        pose = self.survey_views[self.survey_idx]
        self.detail = f'Survey: viewpoint {self.survey_idx + 1}/{len(self.survey_views)}'

        def skip(reason):
            self._event(reason)
            self.survey_idx += 1
            self._goto('SURVEY_GO')
        self._nav(pose, self._viewpoint_profile(), lambda: self._goto('SURVEY_LOOK'), skip,
                  'survey viewpoint')

    def _enter_SURVEY_LOOK(self):
        self._start_look(('logos',), self.s.survey_look_s)

    def _tick_SURVEY_LOOK(self, now):
        if not self._look_done(now):
            return
        self._vision()
        lm = self.p.landmarks() or {}
        logos = {lg['id']: (lg['x'], lg['y'], lg.get('yaw')) for lg in lm.get('logos', [])}
        new = {c: v for c, v in logos.items() if c not in self.world.docks}
        if new:
            found = find_docks(self.world.grid, new)
            for c, d in found.items():
                self.world.docks[c] = d
                self.world.logos[c] = new[c]
                self._event(f'survey: dock of {c} found at ({d.entrance[0]:.2f}, '
                            f'{d.entrance[1]:.2f})')
            if found:
                self._save_docks()
        self.survey_idx += 1
        if all(c in self.world.docks for c in self.s.companies):
            self._event('survey: every company has a dock')
            self._goto('PLAN_ROUTE')
        else:
            self._goto('SURVEY_GO')

    def _save_docks(self):
        try:
            ms.write_yaml(os.path.join(self.folder, ms.DOCKS),
                          {'docks': [d.to_dict() for d in self.world.docks.values()]})
            ms.write_yaml(os.path.join(self.folder, ms.LOGOS),
                          {'logos': [{'id': c, 'x': float(v[0]), 'y': float(v[1]),
                                      'yaw': None if v[2] is None else float(v[2])}
                                     for c, v in self.world.logos.items()]})
        except OSError as exc:
            self._event(f'cannot write docks.yaml: {exc}')

    # =====================================================================
    # PLAN_ROUTE / PATROL / RESUME
    # =====================================================================
    def _enter_PLAN_ROUTE(self):
        saved = ms.read_yaml(os.path.join(self.folder, ms.ROUTE), None) or {}
        if saved.get('viewpoints'):                 # planned in stage 3: use it as it is
            self.route = [tuple(float(v) for v in p) for p in saved['viewpoints']]
            self.route_info = saved
            self.idx = 0
            self._event(f'route from stage 3: {len(self.route)} viewpoints, '
                        f'{saved.get("length_m", 0):.1f} m')
            self._goto('PATROL_GO')
            return
        self.detail = 'Planning the inspection route...'
        start = self.p.slam_pose() or (0.0, 0.0, 0.0)
        r = plan_route(self.world.grid, start, self.route_cfg)
        self.route = list(r.viewpoints)
        self.route_info = r.to_dict()
        self.idx = 0
        try:
            ms.write_yaml(os.path.join(self.folder, ms.ROUTE), self.route_info)
        except OSError:
            pass
        self._event(f'route: {len(self.route)} viewpoints, {100 * r.coverage:.1f} % of the '
                    f'edges, {r.length:.1f} m')
        if not self.route:
            self._finish('COMPLETE: the map has no edge to inspect')
            return
        self._goto('PATROL_GO')

    def _enter_PATROL_GO(self):
        self._vision()
        self.boxes_here = 0
        self.ph['look_from'] = self.p.now() + self.s.look_settle_s   # sightings while driving
        if self.idx >= len(self.route):
            self._finish('COMPLETE: route finished')
            return
        self.detail = f'Patrol: driving to viewpoint {self.idx + 1}/{len(self.route)}'
        if self.log:
            self.log.progress(self.idx, len(self.route))

        def skip(reason):
            self.uncovered += 1
            self._event(f'viewpoint {self.idx + 1} skipped ({reason})')
            self.idx += 1
            self._goto('PATROL_GO')
        self._nav(self.route[self.idx], self._viewpoint_profile(),
                  lambda: self._goto('PATROL_LOOK'), skip, f'viewpoint {self.idx + 1}')

    def _watch_far_box(self, now):
        """Driving to a viewpoint with the far detector on: a box seen with enough
        confidence stops the patrol here and starts its box task."""
        if not (self.s.boxes_always_on and self.s.watch_while_driving):
            return
        if now < self.ph.get('watch_next', 0.0) or now < getattr(self, '_spot_quiet_until', 0.0):
            return
        self.ph['watch_next'] = now + 0.5
        box = self._pick_far_box()
        if box is None:
            return
        w, self.wait = self.wait, None
        try:
            w['h'].cancel()
        except Exception:                      # noqa: BLE001
            pass
        self.p.cancel_motion()
        if self.s.confirm_spot_while_driving:
            # placed with the pose of a moving (often turning) robot: decimetres off.
            # Stand still and look again; the box task starts from that sighting.
            self._event(f'box seen while driving at ({box.x:.2f}, {box.y:.2f}): stopping '
                        f'to place it standing still (viewpoint {self.idx + 1})')
            self._goto('PATROL_LOOK', confirm=True)
            return
        self.boxes.append(box)
        self.box = box
        self._event(f'{box.id} spotted while driving at ({box.x:.2f}, {box.y:.2f}), level '
                    f'{box.level}: patrol paused at viewpoint {self.idx + 1}')
        self._goto('APPROACH')

    def _enter_PATROL_LOOK(self, confirm=False):
        self.detail = (f'Patrol: looking for boxes at viewpoint {self.idx + 1}/{len(self.route)}'
                       if not confirm else 'Patrol: placing a box seen while driving')
        self.ph['confirm'] = confirm
        self._start_look(('box_far',), self.s.look_s)

    def _tick_PATROL_LOOK(self, now):
        if not self._look_done(now):
            return
        self._vision()
        box = self._pick_far_box()
        if box is None:
            if self.ph.get('confirm'):
                # not there standing still (or now beyond max_far_range): drive on to
                # the same viewpoint; it is seen again from there if it is real
                self._event(f'the box seen while driving is not confirmed standing still: '
                            f'on to viewpoint {self.idx + 1}')
                self._spot_quiet_until = now + 4.0    # not the same sighting at once
                self._goto('PATROL_GO')
                return
            self.idx += 1
            self._goto('PATROL_GO')
            return
        self.boxes.append(box)
        self.box = box
        self.boxes_here = getattr(self, 'boxes_here', 0) + 1
        self._event(f'{box.id} spotted at ({box.x:.2f}, {box.y:.2f}), level {box.level}')
        self._goto('APPROACH')

    def _pick_far_box(self):
        """Nearest new box among the far detector's sightings at this viewpoint."""
        cam, pose = self.p.camera(), self.p.slam_pose()
        if cam is None or pose is None:
            return None
        best, best_frame = None, []
        for _, d in self._messages('box_far'):
            frame_seen = []
            boxes = [b[:4] for b in d.get('all') or []
                     if len(b) < 5 or float(b[4]) >= self.s.min_far_conf]
            if not boxes and d.get('found') and d.get('box') \
                    and float(d.get('conf', 1.0)) >= self.s.min_far_conf:
                boxes = [d['box']]
            frame = d.get('frame') or [2 * cam.cx, 2 * cam.cy]
            for image_box in boxes:
                if self._vision_mode() and BD.cut_sideways(image_box, frame):
                    continue          # cut by the image's side: its place is not the box's
                sg = G.locate_box(cam, pose, image_box, self.spec)
                if self._vision_mode():
                    sg = self._width_sighting(cam, pose, image_box, frame, sg)
                if sg.distance > self.s.max_far_range or self.world.in_dock(sg.x, sg.y):
                    continue
                frame_seen.append((sg.x, sg.y))
                if self._known_box(sg.x, sg.y, sg.level):
                    continue
                if best is None or sg.distance < best.distance:
                    best, best_frame = sg, frame_seen
        if best is None:
            return None
        # the other boxes in the same image as it (distinct boxes, placed with the same
        # pose and the same errors): the docking never takes one of them for this box
        self._far_others = [(x, y) for x, y in best_frame
                            if math.hypot(x - best.x, y - best.y) > 0.05]
        return Box(id=f'box_{len(self.boxes) + 1:02d}', x=best.x, y=best.y, level=best.level,
                   viewpoint=self.idx)

    def _width_sighting(self, cam, pose, image_box, frame, sg):
        """A sighting placed by the box's WIDTH in the image (box_dock.fit_face, the face
        taken to look at the robot), its level from locate_box: the box's height in pixels
        includes its top face, seen from above, and puts a far box too close."""
        z = self._level_z(sg.level)
        rel = G.relative(pose, (sg.x, sg.y, 0.0))
        f = BD.fit_face(cam, image_box, frame, self.spec, z, math.atan2(-rel[1], -rel[0]))
        if f is None or not BD.plausible(f):
            return sg
        cx, cy = BD.box_center(f, self.spec.depth)
        mx, my = G.transform_point(pose, (cx, cy))
        dist = math.hypot(f.x, f.y)
        return G.BoxSighting(mx, my, sg.bottom_z, sg.level, dist, math.atan2(f.y, f.x))

    def _track_box(self, now):
        """While Sendero drives to the box: the always-on detector's frames refine where
        the box is (each is placed by its width; ours is the one nearest to where we
        track it), so the first look at the stop finds it even when the sighting from
        far away was off."""
        box, st, ph = self.box, self.s, self.ph
        cam, pose = self.p.camera(), self.p.slam_pose()
        if cam is None or pose is None or st.approach_vision_off:
            return
        since = ph.get('track_t', ph['t0'] + st.look_settle_s)
        msgs = self.p.messages(st.dock_stream, since)
        if not msgs:
            return
        ph['track_t'] = msgs[-1][0] + 1e-6
        rel = G.relative(pose, (box.x, box.y, 0.0))
        expect = (rel[0], rel[1])
        r = math.hypot(*expect)
        if r > 2.5:
            return
        n0 = wrap(box.yaw - pose[2]) if box.yaw is not None else math.atan2(-rel[1], -rel[0])
        z = self._level_z(box.level)
        gate = self._spot_gate(pose) or (lambda c: True)
        t, d = msgs[-1]
        frame = d.get('frame') or [2 * cam.cx, 2 * cam.cy]
        near = []
        for c in self._candidates(d, frame):
            if c['weak']:
                continue
            f = BD.fit_face(cam, c['box'], frame, self.spec, z, n0)
            if f is None or not BD.plausible(f):
                continue
            ctr = BD.box_center(f, self.spec.depth)
            err = self._match_error(ctr, expect)
            if err <= st.dock_track_m and gate(ctr):
                near.append((err, ctr))
        near.sort(key=lambda e: e[0])
        if not near or (len(near) > 1 and near[1][0] <= 1.5 * near[0][0] + 0.05):
            return                       # nothing, or two boxes about as near: no update
        mx, my = G.transform_point(pose, near[0][1])
        k = 0.3
        box.x += k * (mx - box.x)
        box.y += k * (my - box.y)
        ph['tracked'] = ph.get('tracked', 0) + 1

    def _known_box(self, x, y, level):
        for b in self.boxes:
            if b.status == 'carried':
                continue
            if b.level == level and math.hypot(b.x - x, b.y - y) <= self.s.dup_radius:
                return True
        return False

    def _enter_RESUME_GO(self):
        self._vision()
        self.box = None
        if self.boxes_here >= self.s.max_boxes_per_view or self.idx >= len(self.route):
            self.idx += 1
            self._goto('PATROL_GO')
            return
        self.detail = f'Resuming the route at viewpoint {self.idx + 1}/{len(self.route)}'

        def skip(reason):
            self._event(reason)
            self.idx += 1
            self._goto('PATROL_GO')
        self._nav(self.route[self.idx], self._viewpoint_profile(),
                  lambda: self._goto('PATROL_LOOK'), skip, 'back to the route')

    # =====================================================================
    # BOX TASK: approach, acquire, inspect faces
    # =====================================================================
    def _base_dist(self, gap):
        """base_link -> box center for a given gap in front of a face."""
        return self.s.robot_front_x + gap + self.spec.depth / 2

    def _approach_pose(self, box, gap):
        """A reachable pose `gap` in front of the box, facing it, on the robot's side."""
        pose = self.p.slam_pose() or self.route[box.viewpoint]
        toward = math.atan2(pose[1] - box.y, pose[0] - box.x) if box.yaw is None else box.yaw
        d = self._base_dist(gap)
        for off in (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9):
            a = wrap(toward + off)
            cand = (box.x + d * math.cos(a), box.y + d * math.sin(a), wrap(a + math.pi))
            if self.world.reachable(cand):
                return cand
        return None

    def _enter_APPROACH(self, again=False):
        if str(self.s.approach_mode).lower() == 'vision':
            self._approach_vision(again)
            return
        box = self.box
        self._vision()
        pose = self._approach_pose(box, self.s.approach_gap)
        if pose is None:
            self._box_end('failed', 'no reachable pose in front of the box')
            return
        self.ph['again'] = again
        self.detail = f'{box.id}: approaching'
        self._nav(pose, self.s.profile_patrol, lambda: self._goto('ACQUIRE', again=again),
                  lambda r: self._box_end('failed', r), f'{box.id} approach')

    # ── vision docking: Sendero near the box, then look - move - look - roll in ──
    def _approach_vision(self, again=False):
        """Sendero to dock_look_gap in front of the box (only when it is farther), then
        the camera docks: BOX_LOOK (still), BOX_MOVE / BOX_ROLL to the pre-pose,
        BOX_LOOK again, BOX_ROLL in to the hand-off gap, PICK."""
        box, st = self.box, self.s
        self.dock = self._new_dock()
        here = self.p.slam_pose()
        if here is not None:
            # where the box was spotted, and the line of sight it was spotted on
            dx, dy = box.x - here[0], box.y - here[1]
            r = math.hypot(dx, dy)
            if r > 1e-3:
                self.dock['spot'] = (box.x, box.y, dx / r, dy / r, r, here[0], here[1])
        self.dock['others'] = list(getattr(self, '_far_others', []) or [])
        self._far_others = []
        if box.yaw is None and (box.level > 0 or self._in_rack(box)):
            # in a rack (or against a wall): picked by the face toward the free floor
            box.yaw = self._toward_viewer(
                self._snap_yaw(open_direction(self.world.grid, box.x, box.y)), box)
            self.dock['map_yaw'] = self._rack_axis(box)
            if self.dock['map_yaw'] is None and box.level > 0:
                # the racks stand square to the walls: a shelf box spotted at a rack's
                # corner (the map's direction there is diagonal) is still faced square,
                # on the map axis nearest to that direction. Sendero then stops right in
                # front of it, not at a slant from where a neighbour looks more frontal.
                box.yaw = wrap(round(box.yaw / (math.pi / 2)) * (math.pi / 2))
        # Every model is off while Sendero drives to the box: the first look at the stop
        # (BOX_LOOK) switches on what it needs, and the box is told from its neighbours by
        # where it was spotted (_spot_gate), not by tracking it on the way.
        self._vision()
        pose = self.p.slam_pose()
        far = True
        if pose is not None:
            rel = G.relative(pose, (box.x, box.y, 0.0))
            gap = math.hypot(rel[0], rel[1]) - self.spec.depth / 2 - st.robot_front_x
            far = gap > st.dock_look_gap + 0.15 or abs(math.atan2(rel[1], rel[0])) > 0.5
            if box.level > 0:
                view = math.atan2(pose[1] - box.y, pose[0] - box.x)
                far = far or abs(wrap(view - box.yaw)) > math.radians(st.rack_face_deg)
        if not far:
            self._goto('BOX_LOOK', stage='far')
            return
        target = self._approach_pose(box, st.dock_look_gap)
        if target is None:
            self._box_end('failed', 'no reachable pose in front of the box')
            return
        self.detail = (f'{box.id}: Sendero to {100 * st.dock_look_gap:.0f} cm from the box, '
                       f'then the camera docks')
        self.ph.update(still_pose=None, still_since=None, goal=target)

        def nav_failed(reason):
            self._event(f'{box.id}: Sendero stopped short ({reason}): docking by camera '
                        f'from here')
            self._goto('BOX_LOOK', stage='far')
        self._nav(target, st.profile_patrol, lambda: self._goto('BOX_LOOK', stage='far'),
                  nav_failed, f'{box.id} approach')

    def _snap_yaw(self, yaw):
        """The racks stand square to the arena walls (the map axes): a face direction
        estimated from the map within snap_face_deg of an axis is that axis, so Sendero
        stops right on the face's center line, not off to one side."""
        if self.s.snap_face_deg <= 0:
            return yaw
        q = round(yaw / (math.pi / 2)) * (math.pi / 2)
        return wrap(q) if abs(wrap(yaw - q)) <= math.radians(self.s.snap_face_deg) else yaw

    def _watch_sendero_leg(self, now):
        """While Sendero drives to the look pose: take over at its goal, or when it has
        left the robot standing still (turning in place or hanging at its goal never
        ends the leg)."""
        pose = self.p.slam_pose()
        if pose is None:
            return
        ph, st = self.ph, self.s
        sp = ph.get('still_pose')
        if sp is None or math.hypot(pose[0] - sp[0], pose[1] - sp[1]) > 0.02 or \
                abs(wrap(pose[2] - sp[2])) > 0.05:
            ph['still_pose'], ph['still_since'] = pose, now
        why = None
        goal = ph.get('goal')
        if goal is not None and math.hypot(pose[0] - goal[0], pose[1] - goal[1]) <= \
                st.dock_goal_m and abs(wrap(pose[2] - goal[2])) <= 0.3:
            why = f'at the Sendero goal (within {100 * st.dock_goal_m:.0f} cm)'
        elif now - ph['still_since'] >= st.dock_still_s:
            why = f'robot still for {st.dock_still_s:.0f} s'
        if why is None:
            return
        w, self.wait = self.wait, None
        try:
            w['h'].cancel()
        except Exception:                      # noqa: BLE001
            pass
        self.p.cancel_motion()
        self._event(f'{self.box.id}: {why}: Sendero leg done, the camera docks from here')
        self._goto('BOX_LOOK', stage='far')

    # ── helpers ──────────────────────────────────────────────────────────
    def _rack_axis(self, box):
        """The face direction of a rack box from the map: toward the free floor, on a
        map axis (the racks stand square to the walls), or None when the map's direction
        there is not near an axis (a box tracked off its rack gives nonsense)."""
        yaw = self._snap_yaw(open_direction(self.world.grid, box.x, box.y))
        if abs(wrap(yaw - round(yaw / (math.pi / 2)) * (math.pi / 2))) < 1e-6:
            return self._toward_viewer(wrap(yaw), box)
        return None

    def _toward_viewer(self, yaw, box, viewer=None):
        """The face direction `yaw` (from the map) turned round when it points away from
        where the robot sees the box from: a rack open on both sides has free floor on
        both, and the map alone can pick the far side (Sendero then drives round the
        rack to a face never seen). The face the camera sees is the one toward it. A
        box seen from the side (within flip_margin_deg of square) keeps the map's."""
        if yaw is None or not self.s.face_toward_viewer:
            return yaw
        viewer = viewer or self.p.slam_pose()
        if viewer is None:
            return yaw
        to_v = math.atan2(viewer[1] - box.y, viewer[0] - box.x)
        if abs(wrap(yaw - to_v)) > math.pi / 2 + math.radians(self.s.flip_margin_deg):
            return wrap(yaw + math.pi)
        return yaw

    def _in_rack(self, box, radius=0.20):
        """A box with a rack or a wall right behind it on the map (the LiDAR maps the
        racks, not the boxes): whatever level it was spotted at (the floor and the 2 cm
        shelf look the same from far away)."""
        grid = self.world.grid if self.world is not None else None
        if grid is None:
            return False
        occ = grid.occupied()
        n = 0
        k = int(math.ceil(radius / grid.res))
        r0, c0 = grid.world_to_cell(box.x, box.y)
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                r, c = r0 + dr, c0 + dc
                if grid.inside(r, c) and occ[r, c] and \
                        math.hypot(dr, dc) * grid.res <= radius:
                    n += 1
        return n >= 2

    def _odom(self):
        """Wheel-odometry pose (smooth, for the short moves), else the SLAM pose."""
        # a stale odometry gives None (the callers wait): never the SLAM pose instead,
        # it is in the map frame while the face line is in the odometry frame (run of
        # 2026-12-07 19:51: the robot drove 2 m off a line it was already on)
        f = getattr(self.p, 'odom_pose', None)
        if f is None:
            return self.p.slam_pose()
        return f()

    def _level_z(self, level):
        heights = self.spec.level_heights
        return heights[min(max(int(level), 0), len(heights) - 1)]

    def _a_goal(self, gap):
        """Distance base_link -> face for a gap (fork tips -> face)."""
        return self.s.robot_front_x + gap

    @staticmethod
    def _candidates(d, frame):
        """Every box of one detector message: [{'box', 'polygon', 'weak'}]."""
        out = []

        def add(b, poly=None, weak=False):
            b = [float(v) for v in b[:4]]
            if any(max(abs(b[i] - c['box'][i]) for i in range(4)) < 4.0 for c in out):
                return                                  # the model's own pick again
            out.append({'box': b, 'polygon': poly, 'weak': weak})
        if d.get('found') and d.get('box'):
            add(d['box'], d.get('polygon'))
        for b in d.get('all') or []:
            add(b)
        wt = d.get('weak_target')
        if wt and wt.get('box'):
            add(wt['box'], wt.get('polygon'), True)
        for b in d.get('weak') or []:
            add(b, None, True)
        return out

    def _spot_gate(self, pose):
        """Before the first look measured the box: a test(ctr) for a detected box center
        (base_link of `pose`) - inside the band around the spotting ray where ours can be
        (dock_spot_*). None once a look has measured it, or without a spot."""
        spot = self.dock.get('spot') if self.dock else None
        if spot is None or self.dock.get('line') is not None or pose is None:
            return None
        sx, sy, ux, uy, r, px, py = spot
        st = self.s
        along_max = max(st.dock_spot_along_min_m, st.dock_spot_range_frac * r)
        b_ours = math.atan2(uy, ux)
        # the boxes seen in the same image as ours, by their bearing from where they were
        # seen (exact; their ranges are not). One nearly behind ours on the same line of
        # sight cannot be told apart by bearing: the band and the nearest match decide.
        b_others = [math.atan2(oy - py, ox - px) for ox, oy in self.dock.get('others') or []]
        b_others = [b for b in b_others if abs(wrap(b - b_ours)) > math.radians(2.0)]

        def ok(ctr):
            mx, my = G.transform_point(pose, ctr)
            dx, dy = mx - sx, my - sy
            along, across = dx * ux + dy * uy, -dx * uy + dy * ux
            if abs(across) > st.dock_spot_across_m or abs(along) > along_max:
                self._gate_misses.append((along, across))
                return False
            # seen from the spotting place, nearer in bearing to ours than to any other
            b = math.atan2(my - py, mx - px)
            mine = abs(wrap(b - b_ours))
            return all(abs(wrap(b - bo)) > mine for bo in b_others)
        return ok

    @staticmethod
    def _match_error(seen, expect):
        """How far a detected box (base_link center) is from where we track ours: the
        sideways error counts fully, the error in range half (the direction of a box in
        the image is exact, the tracked range from far away is not)."""
        r = math.hypot(expect[0], expect[1])
        if r < 1e-6:
            return math.hypot(seen[0] - expect[0], seen[1] - expect[1])
        ux, uy = expect[0] / r, expect[1] / r
        dx, dy = seen[0] - expect[0], seen[1] - expect[1]
        along, across = dx * ux + dy * uy, -dx * uy + dy * ux
        return math.hypot(across, 0.5 * along)

    @staticmethod
    def _dropped_text(dr):
        """The detector's own reasons for a frame without a box, short."""
        parts = [f'{k} {v}' for k, v in dr.items() if v not in (0, 0.0, None)]
        return '(' + ', '.join(parts) + ')' if parts else '(model found nothing)'

    def _lidar(self, line_base):
        """box_dock.lidar_check for a face line in base_link (fx, fy, normal), or
        (None, 0, None) without a scan."""
        st = self.s
        f = getattr(self.p, 'scan_points', None)
        pts = f() if f else None
        if pts is None or len(pts) == 0:
            return None, 0.0, None
        return BD.lidar_check(pts, line_base[:2], line_base[2], st.dock_lidar_half_width,
                              st.dock_lidar_behind, st.dock_lidar_face_tol)

    # ── BOX_LOOK: stand still, measure the face ─────────────────────────
    def _enter_BOX_LOOK(self, stage='far', extended=False):
        st, box = self.s, self.box
        if self.dock.get('line') is None and (self.dock.get('map_yaw') is not None or
                                              box.level > 0 or self._in_rack(box)):
            # where the box is now known better than from the viewpoint: its rack's face
            yaw = self._rack_axis(box)
            if yaw is not None:
                box.yaw = self.dock['map_yaw'] = yaw
        self.p.send_velocity(0.0, 0.0)
        # the QR reader only while the company is unknown: once read, it stays off until
        # the next box (it took ~95 % of a core on the Jetson)
        self._vision(*self._look_streams(), *self._qr_if_needed())
        self.ph.update(stage=stage, extended=extended)
        self.ph['look_from'] = self.p.now() + st.look_settle_s
        self.ph['look_until'] = self.ph['look_from'] + st.dock_look_s
        self.detail = (f'{self.box.id}: measuring the box face '
                       + ('(Sendero stop)' if stage == 'far' else '(pre-pose, QR)'))

    def _poses_ready(self, now, what):
        """True when the camera, the SLAM pose and the odometry are all fresh. Else waits
        (False) up to pose_wait_s, logging once how old each one is: on the Jetson a busy
        moment can hold the pose callbacks back for a second; the look's frames stay
        good meanwhile. After pose_wait_s: True, and the caller deals with what is
        missing."""
        ph = self.ph
        if self.p.camera() is not None and self.p.slam_pose() is not None and \
                self._odom() is not None:
            ph.pop('pose_wait_until', None)
            return True
        if 'pose_wait_until' not in ph:
            ph['pose_wait_until'] = now + self.s.pose_wait_s
            ages = getattr(self.p, 'pose_ages', lambda: {})()
            age = ', '.join(f'{k} {v:.1f} s old' if v is not None else f'{k} none'
                            for k, v in ages.items())
            self._event(f'{self.box.id if self.box else "-"}: {what}: waiting for a fresh '
                        f'pose' + (f' ({age})' if age else ''))
        return now >= ph['pose_wait_until']

    def _tick_BOX_LOOK(self, now):
        if 'decide_until' in self.ph:            # measured: waiting for fresh odometry
            if self._odom() is not None or now >= self.ph['decide_until']:
                self.ph.pop('decide_until')
                self._dock_decide(self.ph['stage'])   # still none: it looks again
            return
        if now < self.ph['look_until']:
            return
        st, ph = self.s, self.ph
        if not self._poses_ready(now, 'measuring the box'):
            return
        m = self._measure(ph['stage'])
        if m.get('why') and not ph['extended']:
            # too few frames (a slow or flickering detector): look a bit longer
            ph['extended'] = True
            ph['look_until'] = now + max(st.dock_look_max_s - st.dock_look_s, 0.5)
            return
        if m.get('why'):
            self._look_failed(ph['stage'], m['why'], m.get('turn'), m.get('others', False))
            return
        if ph['stage'] != 'far' and not ph['extended'] and m['spread'] > st.dock_near_spread_m:
            # a scattered look at the pre-pose (few or noisy frames): more frames first
            ph['extended'] = True
            ph['look_until'] = now + max(st.dock_look_max_s - st.dock_look_s, 0.5)
            return
        self._event(m['text'])
        self.dock['line'], self.dock['line_map'] = m['line'], m['line_map']
        if self._odom() is None:
            # the measurement took longer than pose_max_age on a busy Jetson (the
            # odometry callbacks wait for this tick): keep the line, decide as soon as
            # the odometry is fresh again instead of measuring all over
            ph['decide_until'] = now + st.pose_wait_s
            return
        self._dock_decide(ph['stage'])

    def _measure(self, stage):
        """The face from the frames of this look. A dict with 'line' (odometry frame),
        'line_map', 'text' (the log line), or 'why' (no measurement).

        Two sources. The box detectors (every one in dock_streams): each detected box is
        fitted (box_dock.fit_face: its left and right edges, the box's known size and face
        direction); ours is the one nearest to where we track it. The QR code (when the
        detectors miss the box): its 4 corners and its size (qr_size_m) put the face's
        center (box_dock.qr_face). The face direction: a rack box's from the map (the
        rack's axis), a floor box's from the bottom edge of its outline (the QR code tells
        which face is the front). The median over the frames is the face."""
        box, st = self.box, self.s
        cam, pose, odom = self.p.camera(), self.p.slam_pose(), self._odom()
        if cam is None or pose is None or odom is None:
            return {'why': 'no camera info or no pose'}
        streams = self._look_streams()
        msgs = sorted((m for v in streams for m in self._messages(v)), key=lambda m: m[0])
        rel = G.relative(pose, (box.x, box.y, 0.0))
        expect = (rel[0], rel[1])                       # tracked box center, base_link
        radius = st.dock_match_near_m if self.dock.get('line') else st.dock_match_m
        z = self._level_z(box.level)
        map_yaw = self.dock.get('map_yaw')
        n_map = None if map_yaw is None else wrap(map_yaw - pose[2])
        if box.yaw is not None:
            n0 = wrap(box.yaw - pose[2])                # last known direction -> base_link
        else:
            n0 = math.atan2(-expect[1], -expect[0])     # facing the robot
        # pass 1: match our box in every frame with the prior direction. Before the
        # first look, a second, wider try: the nearest box if it is the only one near
        # (the sighting from far away can be off by a few decimetres).
        tiers = [(radius, False)]
        if not self.dock.get('line'):
            tiers.append((st.dock_match_far_m, True))
        # other face directions to try: the map axis nearest to the prior, facing the robot
        alts = [math.atan2(-expect[1], -expect[0])]
        if box.yaw is not None:
            q = round(box.yaw / (math.pi / 2)) * (math.pi / 2)
            alts.insert(0, wrap(q - pose[2]))
        got = ([], [])
        self._match_fits = []
        gate = self._spot_gate(pose)
        self._gate_misses = []
        for radius, unique in tiers:
            self._match_fits = []
            got = self._match_frames(cam, msgs, expect, z, n0, radius, unique, alts,
                                     gate=gate)
            if len(got[0]) >= st.dock_min_frames:
                break
        matched, why = got
        qr_msgs = self._messages('qr')
        qrs = self._qr_points(cam, qr_msgs, expect, n_map if n_map is not None else n0,
                              st.dock_match_far_m if not self.dock.get('line') else radius,
                              gate=gate)
        with_box = sum(1 for _, d in msgs if d.get('found') or d.get('all') or d.get('weak')
                       or d.get('weak_target'))
        if len(matched) < max(st.dock_min_frames, 0.25 * with_box):
            if len(qrs['pts']) >= st.dock_min_qr and qrs['size']:
                return self._measure_qr(stage, cam, pose, odom, qrs, n_map, n0, msgs)
            seen = (f'{len(matched)} of {len(msgs)} frames with our box' if msgs else
                    f'no frames from {"/".join(streams)} (detector off or slow)')
            common = max(set(why), key=why.count) if why else ''
            qr_why = ''
            if qrs['pts'] and not qrs['size']:
                qr_why = '; a QR code is seen but qr_size_m is not set'
            elif qrs['pts']:
                qr_why = f'; {len(qrs["pts"])} QR sightings (need {st.dock_min_qr})'
            miss = ''
            if self._gate_misses:
                # for the log: where the boxes it saw were, against where ours was spotted
                al = float(np.median([m[0] for m in self._gate_misses]))
                ac = float(np.median([m[1] for m in self._gate_misses]))
                miss = (f'; the boxes seen are {100 * al:+.0f} cm along / {100 * ac:+.0f} cm '
                        f'across the line ours was spotted on (band: '
                        f'{100 * st.dock_spot_across_m:.0f} cm across)')
            return {'why': seen + (f' (else: {common})' if common else '') + qr_why + miss +
                           self._match_diag_text(radius),
                    'turn': self._turn_hint(cam, msgs, expect),
                    'others': common == 'none of the boxes is where ours is'}
        mask_n, qr_n, qr_text, located = [], [], [], 0
        for t, c, frame in matched:
            if c.get('polygon'):
                nm, _ = BD.outline_face(cam, c['polygon'], frame, self.spec, z)
                if nm is not None:
                    mask_n.append(nm)
            for qt, q in qr_msgs:
                if abs(qt - t) > 0.5:
                    continue
                bb = c['box']
                mx, my = 0.1 * (bb[2] - bb[0]), 0.1 * (bb[3] - bb[1])

                def inside(quad):
                    cu = sum(p[0] for p in quad) / len(quad)
                    cv = sum(p[1] for p in quad) / len(quad)
                    return bb[0] - mx <= cu <= bb[2] + mx and bb[1] - my <= cv <= bb[3] + my
                for code in q.get('codes', []):
                    text = str(code.get('text', '')).strip().lower()
                    if text in st.companies and code.get('corners') and inside(code['corners']):
                        qr_text.append(text)
                for quad in q.get('located') or []:
                    if quad and len(quad) == 4 and inside(quad):
                        located += 1
                        yq = G.quad_normal_yaw(cam, quad)
                        if yq is not None:
                            qr_n.append(yq)
        # The face direction. From the image: the bottom edge of the outline (the QR code
        # says which face is the front), else the QR code's own plane. A rack box: the
        # rack's axis on the map, unless the image clearly disagrees (then the box does
        # not stand square to the racks: on the floor, or turned).
        n_mask = BD.circular_median(mask_n) if len(mask_n) >= 2 else None
        if n_mask is not None and (len(mask_n) < 3 or max(
                abs(wrap(v - n_mask)) for v in mask_n) > math.radians(st.dock_mask_spread_deg)):
            n_mask = None              # too few outlines, or they disagree (an oblique "L")
        n_qr = BD.circular_median(qr_n) if qr_n else None
        n_qr_ok = self._qr_direction(qr_n)
        n_img, how_img = None, ''
        # the prior direction that fitted (the matching may have needed another one), and
        # box -> robot (base_link) from where the camera sees the box now
        if self._match_fits:
            n0 = BD.circular_median([f.normal for f in self._match_fits])
        seen = [BD.box_center(f, self.spec.depth) for f in self._match_fits]
        if seen:
            sx = float(np.median([q[0] for q in seen]))
            sy = float(np.median([q[1] for q in seen]))
            away = math.atan2(-sy, -sx)
        else:
            away = math.atan2(-expect[1], -expect[0])

        def faces_robot(a):
            return math.cos(wrap(a - away)) > 0.3       # a face the camera can see
        if n_mask is not None:
            n_img, how_img = n_mask, 'bottom edge'
            if n_qr is not None:
                # the QR code is on the front face: the edge of that face (a visible one)
                ks = [j for j in range(-1, 3) if faces_robot(n_mask + j * math.pi / 2)]
                k = min(ks or [0], key=lambda j: abs(wrap(n_mask + j * math.pi / 2 - n_qr)))
                if k:
                    how_img = f'bottom edge, turned {90 * k:+d} deg to the QR face'
                n_img = wrap(n_mask + k * math.pi / 2)
        elif n_qr_ok is not None:
            n_img, how_img = n_qr_ok, 'QR plane'        # consistent sightings only
        elif n_qr is not None and n_map is None and box.level == 0:
            # a floor box only: a shelf box stands square to its rack (one rough QR
            # plane turned the robot 40 deg off a rack box in the sim)
            n_img, how_img = n_qr, 'QR plane (rough)'
        if n_img is not None and not faces_robot(n_img):
            n_img = None                                # not a face it can be looking at
        if n_qr is not None:
            box.front_yaw = wrap(pose[2] + n_qr)
        # a box's faces are 90 deg apart: the image's face vs the rack axis, modulo that
        d_mod = None
        if n_img is not None and n_map is not None:
            d_mod = wrap(n_img - n_map)
            d_mod -= round(d_mod / (math.pi / 2)) * (math.pi / 2)
        if n_map is not None and (d_mod is None or abs(d_mod) <=
                                  math.radians(st.dock_map_agree_deg)):
            normal, how = n_map, 'map (rack axis)'
            if d_mod is not None:
                how += f'; the {how_img} says {math.degrees(d_mod):+.1f} deg'
        elif n_map is not None:
            # turned against the rack / wall (a box on the floor next to it): its face
            # toward the free floor, from the image
            normal = wrap(n_map + d_mod)
            how = f'{how_img} ({math.degrees(d_mod):+.0f} deg off the rack axis)'
        elif n_img is not None:
            normal, how = n_img, how_img
        else:
            normal = n0 if faces_robot(n0) else away
            how = 'the last look' if box.yaw is not None else 'facing the robot (no edge, no QR)'
        if how != 'map (rack axis)' and n_qr is None:
            # No QR code and not a rack: is the face seen the 12 cm one or a 10 cm side?
            # The wrong one puts the box 20 % off in range, and the box's top and bottom
            # in the image then miss by far more than a calibration error makes them.
            side = self._side_face(cam, matched, z, normal)
            if side is not None:
                a = wrap(normal + math.pi / 2)
                b = wrap(normal - math.pi / 2)
                normal = a if math.cos(wrap(a - away)) >= math.cos(wrap(b - away)) else b
                how += '; ' + side
        # pass 2: every matched frame with that direction; then the LiDAR and the level
        # (again with the other level if the image says the level was wrong)
        lv_note = ''
        for attempt in range(2):
            fits = []
            for t, c, frame in matched:
                f = BD.fit_face(cam, c['box'], frame, self.spec, z, normal)
                if f is not None and BD.plausible(f):
                    fits.append(f)
            if len(fits) < st.dock_min_frames:
                if len(qrs['pts']) >= st.dock_min_qr and qrs['size']:
                    return self._measure_qr(stage, cam, pose, odom, qrs, n_map, n0, msgs)
                return {'why': f'{len(fits)} usable frames'}
            x, y, _ = BD.fuse(fits)
            good = BD.inliers(fits, (x, y), 0.03 if stage == 'far' else 0.015)
            if len(good) >= st.dock_min_frames:
                fits = good
            x, y, spread = BD.fuse(fits)
            x, y, lid_note = self._lidar_correct(odom, x, y, normal)
            new = self._level_from_image(cam, matched, x, y, normal, z)
            if new is None or attempt:
                break
            lv_note = new[1]
            box.level = new[0]
            z = self._level_z(box.level)
        qr_note = self._qr_size_note(cam, qrs, x, y)
        weak = sum(1 for _, c, _ in matched if c['weak'])
        src = (f'{len(fits)}/{len(msgs)} box frames' + (f' ({weak} weak)' if weak else ''))
        return self._finish_measure(stage, pose, odom, x, y, normal, how, spread, src,
                                    lv_note + lid_note + qr_note, qr_text, located)

    def _look_streams(self):
        """The box detectors a look reads (dock_streams), the tracking one first."""
        out = [self.s.dock_stream]
        for v in self.s.dock_streams or ():
            if v and v not in out:
                out.append(v)
        return out

    def _qr_size(self):
        """Side of the QR codes [m]: qr_size_m, else what the looks measured (or None)."""
        if self.s.qr_size_m > 0:
            return self.s.qr_size_m
        est = getattr(self, 'qr_size_seen', [])
        return float(np.median(est)) if est else None

    def _qr_points(self, cam, qr_msgs, expect, normal, radius, gate=None):
        """The QR codes of this look near where our box is: {'pts': [(x, y, z, normal,
        quad, text)], 'size': the side used, or None}. Without a size they are placed at
        a nominal 5 cm, only to match them to the box (and to measure their size)."""
        size = self._qr_size()
        nominal = size or 0.05
        out = []
        half = 0.5 * self.spec.depth
        for _, q in qr_msgs:
            quads = [(c.get('corners'), str(c.get('text', '')).strip().lower())
                     for c in q.get('codes', []) if c.get('corners')]
            for quad in q.get('located') or []:
                if quad and not any(np.allclose(np.asarray(quad, float), np.asarray(c, float),
                                                atol=3.0) for c, _ in quads if c):
                    quads.append((quad, ''))
            for quad, text in quads:
                if not quad or len(quad) != 4:
                    continue
                r = BD.qr_face(cam, quad, nominal)
                if r is None:
                    continue
                n = r[3] if r[3] is not None else normal
                ctr = (r[0] - half * math.cos(n), r[1] - half * math.sin(n))
                if gate is not None and not gate(ctr):
                    continue                      # a neighbour's code
                if self._match_error(ctr, expect) <= radius:
                    out.append((r[0], r[1], r[2], r[3], quad, text))
        return {'pts': out, 'size': size}

    def _measure_qr(self, stage, cam, pose, odom, qrs, n_map, n0, msgs):
        """The face from the QR code alone (the box detectors missed the box)."""
        st, box = self.s, self.box
        pts = qrs['pts']
        x = float(np.median([p[0] for p in pts]))
        y = float(np.median([p[1] for p in pts]))
        keep = [p for p in pts if math.hypot(p[0] - x, p[1] - y) <= 0.03]
        if len(keep) >= st.dock_min_qr:
            pts = keep
            x = float(np.median([p[0] for p in pts]))
            y = float(np.median([p[1] for p in pts]))
        spread = max(math.hypot(p[0] - x, p[1] - y) for p in pts)
        away = math.atan2(-y, -x)
        normals = [p[3] for p in pts if p[3] is not None]
        n_qr = self._qr_direction(normals)
        if n_qr is not None and math.cos(wrap(n_qr - away)) <= 0.3:
            n_qr = None                                 # not a face it can be looking at
        if n_qr is not None:
            box.front_yaw = wrap(pose[2] + n_qr)
        d_mod = None
        if n_qr is not None and n_map is not None:
            d_mod = wrap(n_qr - n_map)
            d_mod -= round(d_mod / (math.pi / 2)) * (math.pi / 2)
        if n_map is not None and (d_mod is None or abs(d_mod) <=
                                  math.radians(st.dock_map_agree_deg)):
            normal, how = n_map, 'map (rack axis)'
            if d_mod is not None:
                how += f'; the QR plane says {math.degrees(d_mod):+.1f} deg'
        elif n_map is not None:
            normal = wrap(n_map + d_mod)
            how = f'QR plane ({math.degrees(d_mod):+.0f} deg off the rack axis)'
        elif n_qr is not None:
            normal, how = n_qr, 'QR plane'
        else:
            normal = n0 if math.cos(wrap(n0 - away)) > 0.3 else away
            how = 'the last look' if box.yaw is not None else 'facing the robot'
        x, y, lid_note = self._lidar_correct(odom, x, y, normal)
        texts = [p[5] for p in pts if p[5] in st.companies]
        src = (f'QR code ({len(pts)} sightings, {100 * qrs["size"]:.1f} cm; box detectors: '
               f'none of {len(msgs)} frames)')
        return self._finish_measure(stage, pose, odom, x, y, normal, how, spread, src,
                                    lid_note, texts, len(pts))

    def _qr_direction(self, normals):
        """The QR plane's outward normal (base_link) from several sightings, when they
        agree (at least 3, half of them within dock_qr_spread_deg of the median: the sim's
        1920 px camera gives ~1 deg at the pre-pose); else None."""
        if len(normals) < 3:
            return None
        n = BD.circular_median(normals)
        dev = sorted(abs(wrap(v - n)) for v in normals)
        if dev[len(dev) // 2] > math.radians(self.s.dock_qr_spread_deg):
            return None
        return n

    def _qr_size_note(self, cam, qrs, x, y):
        """Measure the QR codes' size with the box: the box's width puts the face; a QR
        code placed at a nominal size lands along the same ray, too near or too far by
        the ratio of the sizes. Kept for looks without a box detection (qr_size_m 0)."""
        pts = qrs['pts']
        if not pts:
            return ''
        nominal = qrs['size'] or 0.05
        cx, cy, cz = (float(v) for v in cam.T[:3, 3])
        est = []
        for px_, py_, pz_, _, _, _ in pts:
            d_qr = math.sqrt((px_ - cx) ** 2 + (py_ - cy) ** 2 + (pz_ - cz) ** 2)
            d_box = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (pz_ - cz) ** 2)
            if d_qr > 0.05:
                est.append(nominal * d_box / d_qr)
        if not est:
            return ''
        size = float(np.median(est))
        self.qr_size_seen = (getattr(self, 'qr_size_seen', []) + [size])[-20:]
        note = f'; QR code {100 * size:.1f} cm across by the box\'s width'
        if self.s.qr_size_m > 0 and abs(size - self.s.qr_size_m) > 0.1 * self.s.qr_size_m:
            note += f' (qr_size_m says {100 * self.s.qr_size_m:.1f}: measure it)'
        return note

    def _finish_measure(self, stage, pose, odom, x, y, normal, how, spread, src, notes,
                        qr_text, located):
        """The face line from the face (base_link x, y, normal): odometry and map frames,
        the box's new place, the QR votes and the log line."""
        st, box = self.s, self.box
        line = BD.to_frame(odom, x, y, normal)
        a, e, psi = BD.line_coords(odom, line)
        gap = a - st.robot_front_x
        line_map = BD.to_frame(pose, x, y, normal)
        # the box on the map: half a box behind the face
        half = 0.5 * self.spec.depth
        box.x = line_map[0] - half * math.cos(line_map[2])
        box.y = line_map[1] - half * math.sin(line_map[2])
        box.yaw = line_map[2]
        for txt in qr_text:
            self.dock['qr'][txt] = self.dock['qr'].get(txt, 0) + 1
        votes = self.dock['qr']
        qr_note = ('; QR ' + ', '.join(f'{k} x{v}' for k, v in votes.items()) if votes else
                   ('; QR code seen, not read' if located else '; no QR code seen'))
        text = (f'{box.id} look ({"Sendero stop" if stage == "far" else "pre-pose"}): '
                f'{src}, face {100 * gap:.1f} cm ahead of the fork tips, {100 * e:+.1f} cm '
                f'off its center line, {math.degrees(psi):+.1f} deg off square; direction '
                f'from {how}; spread {100 * spread:.1f} cm; level {box.level}' + notes
                + qr_note)
        return {'line': line, 'line_map': line_map, 'text': text, 'spread': spread}

    def _match_diag_text(self, radius):
        """For the log, why the boxes in view were not ours: how many outlines gave no
        plausible box face, were outside the spotted band, or how far the nearest was."""
        d = getattr(self, '_match_diag', None)
        if not d or not d['cands']:
            return ''
        parts = [f"{d['cands']} box outlines"]
        if d['unfit']:
            parts.append(f"{d['unfit']} with no plausible face")
            bad = d.get('bad') or []

            def med(i):
                v = [b[i] for b in bad if b[i] is not None]
                return float(np.median(v)) if v else None
            if bad:
                r, top, bot, hpx = med(0), med(1), med(2), med(3)
                parts.append(
                    'their median: ' + ', '.join(t for t in (
                        None if r is None else f'{r:.2f}x the height a box should have',
                        None if top is None else f'top edge {top:+.0f} px',
                        None if bot is None else f'bottom edge {bot:+.0f} px',
                        None if hpx is None else f'{hpx:.0f} px tall') if t))
            else:
                parts.append('no fit at all (cut by the image side or too narrow)')
        if d['gated']:
            parts.append(f"{d['gated']} outside the spotted band")
        if d['errs']:
            parts.append(f"nearest {100 * min(d['errs']):.0f} cm from where ours is tracked "
                         f"(accepted: {100 * radius:.0f} cm)")
        return '; ' + ', '.join(parts)

    def _match_frames(self, cam, msgs, expect, z, n0, radius, unique, normals=(),
                      gate=None):
        """([(t, candidate, frame)], [why]) of the frames in which our box is found: the
        candidate nearest to where we track it (_match_error) within `radius`; unique:
        and no other candidate nearly as near (no mix-up with a neighbour). Each is fitted
        with the face direction n0, else the first of `normals` that gives a plausible
        fit (the prior direction can be off)."""
        matched, why = [], []
        diag = self._match_diag = {'cands': 0, 'unfit': 0, 'gated': 0, 'errs': []}
        for t, d in msgs:
            frame = d.get('frame') or [2 * cam.cx, 2 * cam.cy]
            errs = []
            for c in self._candidates(d, frame):
                diag['cands'] += 1
                f = None
                bad = None
                for n in (n0,) + tuple(normals):
                    f = BD.fit_face(cam, c['box'], frame, self.spec, z, n)
                    if f is not None and BD.plausible(f):
                        break
                    bad = f if f is not None else bad
                    f = None
                if f is None:
                    diag['unfit'] += 1        # no plausible box face for this outline
                    if bad is not None:       # why: its height and edges against the box's
                        diag.setdefault('bad', []).append(
                            (bad.height_ratio, bad.top_err, bad.bottom_err, bad.seen_h))
                    continue
                ctr = BD.box_center(f, self.spec.depth)
                if gate is not None and not gate(ctr):
                    diag['gated'] += 1
                    continue                  # not where ours was spotted: a neighbour
                err = self._match_error(ctr, expect)
                errs.append((err + (0.03 if c['weak'] else 0.0), c, f))
            errs.sort(key=lambda ec: ec[0])
            if errs:
                diag['errs'].append(errs[0][0])
            ok = errs and errs[0][0] <= radius and (
                not unique or len(errs) == 1 or errs[1][0] > 1.5 * errs[0][0] + 0.05)
            if ok:
                matched.append((t, errs[0][1], frame))
                self._match_fits.append(errs[0][2])
            elif d.get('found') or d.get('all') or d.get('weak') or d.get('weak_target'):
                why.append('none of the boxes is where ours is')
            else:
                dr = d.get('dropped')
                why.append('no box ' + self._dropped_text(dr) if dr else 'no box')
        return matched, why

    def _side_face(self, cam, matched, z, normal):
        """A note when the face seen with outward normal `normal` fits as a 10 cm SIDE
        of the box clearly better than as its 12 cm face (top and bottom edges), else
        None."""
        sw = G.BoxSpec(self.spec.depth, self.spec.width, self.spec.height,
                       self.spec.level_heights)
        e_face, e_side = [], []
        for _, c, frame in matched:
            f = BD.fit_face(cam, c['box'], frame, self.spec, z, normal)
            g = BD.fit_face(cam, c['box'], frame, sw, z, normal)
            ef = None if f is None else f.vertical_error()
            eg = None if g is None else g.vertical_error()
            if ef is not None and eg is not None:
                e_face.append(ef)
                e_side.append(eg)
        if len(e_face) < 2:
            return None
        ef, eg = float(np.median(e_face)), float(np.median(e_side))
        if eg < 0.4 * ef and ef - eg > 10.0 * BD.px_scale(matched[0][2]):
            return (f'the face seen is a {100 * self.spec.depth:.0f} cm side (top/bottom '
                    f'{eg:.0f} px off as a side, {ef:.0f} px as the face): the '
                    f'{100 * self.spec.width:.0f} cm face next to it')
        return None

    def _lidar_correct(self, odom, x, y, normal):
        """The face (base_link x, y) moved toward the robot by what the LiDAR says, and
        the log note."""
        st = self.s
        mode, shift, depth = self._lidar((x, y, normal))
        if mode is None:
            return x, y, ''
        self.dock['lidar'] = mode
        cam_gap = BD.line_coords(odom, BD.to_frame(odom, x, y, normal))[0] - st.robot_front_x
        what = 'a panel / wall' if mode == 'behind' else 'the box'
        if shift > 0.005:
            note = (f'; LiDAR: {what} {100 * depth:+.1f} cm behind the face: the face cannot '
                    f'be farther than {100 * (cam_gap - shift):.1f} cm, camera said '
                    f'{100 * cam_gap:.1f}')
        else:
            shift = 0.0
            note = f'; LiDAR: {what} {100 * depth:.1f} cm behind the face (agrees)'
        if shift == 0.0:
            return x, y, note
        # The camera's direction to the face is exact, its distance is what is off: slide
        # the face along the camera's ray (its sideways place scales with it), so that it
        # comes `shift` closer along its normal.
        cam = self.p.camera()
        nx, ny = math.cos(normal), math.sin(normal)
        if cam is not None:
            cx, cy = float(cam.T[0, 3]), float(cam.T[1, 3])
            r = math.hypot(cx - x, cy - y)
            k = ((cx - x) * nx + (cy - y) * ny) / r if r > 1e-6 else 0.0
            if k > 0.3:
                lam = shift / k
                return x + lam * (cx - x) / r, y + lam * (cy - y) / r, note
        return x + shift * nx, y + shift * ny, note

    def _level_from_image(self, cam, matched, x, y, normal, z):
        """(level, note) when the box's top and bottom in the image clearly fit another
        level close in height (floor vs the 2 cm shelf: too close to tell from far away),
        at the face's final place; else None."""
        box = self.box
        if int(self.spec.force_level) >= 0:
            return None               # the level is fixed (force_level): nothing to tell
        verr = {}
        for k, hgt in enumerate(self.spec.level_heights):
            if abs(hgt - z) > 0.06:
                continue
            for _, c, frame in matched:
                sil = BD.silhouette(cam, (x, y), normal, self.spec, hgt, frame)
                if sil is None:
                    continue
                y1, y2 = c['box'][1], c['box'][3]
                e = []
                if y1 > 2.0 and not sil.top_cut:
                    e.append(abs(y1 - sil.v_min))
                if y2 < frame[1] - 3.0 and not sil.bottom_cut:
                    e.append(abs(y2 - sil.v_max))
                if e:
                    verr.setdefault(k, []).append(sum(e) / len(e))
        med = {k: float(np.median(v)) for k, v in verr.items() if len(v) >= 2}
        if len(med) < 2 or box.level not in med:
            return None
        best = min(med, key=med.get)
        k_px = BD.px_scale(matched[0][2]) if matched else 1.0
        if best != box.level and med[best] < 0.4 * med[box.level] and \
                med[box.level] - med[best] > 12.0 * k_px:
            return best, (f'; level {box.level} -> {best} (image: top/bottom '
                          f'{med[box.level]:.0f} px off at level {box.level}, '
                          f'{med[best]:.0f} px at {best})')
        return None

    def _line_base(self, odom):
        """The face line (odometry frame) in base_link."""
        fx, fy, n = self.dock['line']
        rel = G.relative(odom, (fx, fy, 0.0))
        return rel[0], rel[1], wrap(n - odom[2])

    def _turn_hint(self, cam, msgs, expect):
        """Bearing [rad, base_link] to turn by so that a box cut by the image's side (or
        seen off where we track ours) comes into the middle: the detection nearest in
        bearing to ours, median over the frames; None without one."""
        want = math.atan2(expect[1], expect[0])
        seen = []
        for _, d in msgs:
            frame = d.get('frame') or [2 * cam.cx, 2 * cam.cy]
            best = None
            for c in self._candidates(d, frame):
                x1, y1, x2, y2 = c['box']
                b = cam.bearing(0.5 * (x1 + x2), y2)
                if abs(wrap(b - want)) > math.radians(self.s.dock_hint_deg):
                    continue                  # a neighbour, not a cut-off view of ours
                if best is None or abs(wrap(b - want)) < abs(wrap(best - want)):
                    best = b
            if best is not None:
                seen.append(best)
        return BD.circular_median(seen) if len(seen) >= 2 else None

    def _look_failed(self, stage, why, turn=None, others=False):
        """No measurement from this look. turn: the bearing of a box in the image that
        could be ours (cut by the image's side, or off where we track it). others: boxes
        were seen, but none where ours should be."""
        box, st = self.box, self.s
        if stage != 'far' and self.dock.get('line') is not None:
            if not others:
                # the detectors missed it (nothing in the image where ours should be):
                # the measurement from the Sendero stop, carried by odometry, holds
                self._event(f'{box.id}: no measurement at the pre-pose ({why}): rolling in '
                            f'on the one from the Sendero stop (pick_back measures again)')
                self._roll(self._a_goal(st.dock_handoff_gap), 'pick')
                return
            # boxes in view, none where ours is: the first look may have been of another
            # box. Never roll in on it: step back and look again, else give the box up.
            if self.dock['backoffs'] < 1:
                self.dock['backoffs'] += 1
                self._event(f'{box.id}: at the pre-pose no box is where ours should be '
                            f'({why}): backing off {100 * st.dock_backoff_m:.0f} cm to look '
                            f'again')
                self._await(self.p.drive_straight(-st.dock_backoff_m), st.drive_timeout_s,
                            lambda: self._goto('BOX_LOOK', stage='near'),
                            lambda r: self._box_end('failed', r), 'dock: back off')
                return
            self._box_end('lost', f'the box measured from the Sendero stop is not there '
                                  f'({why})')
            return
        if stage == 'far' and others and self._reanchor():
            return
        pose = self.p.slam_pose()
        if turn is not None and abs(turn) > math.radians(6) and self.dock['turns'] < 2:
            self.dock['turns'] += 1
            self._event(f'{box.id}: not measured ({why}): a box at {math.degrees(turn):+.0f} '
                        f'deg in the image, turning to it')
            self._await(self.p.rotate(turn), st.drive_timeout_s,
                        lambda: self._goto('BOX_LOOK', stage='far'),
                        lambda r: self._box_end('failed', r), 'dock: turn to the box')
            return
        if pose is not None and self.dock['turns'] < 2:
            rel = G.relative(pose, (box.x, box.y, 0.0))
            b = math.atan2(rel[1], rel[0])
            if abs(b) > math.radians(20):
                self.dock['turns'] += 1
                self._event(f'{box.id}: not in the image ({why}): turning '
                            f'{math.degrees(b):+.0f} deg toward it')
                self._await(self.p.rotate(b), st.drive_timeout_s,
                            lambda: self._goto('BOX_LOOK', stage='far'),
                            lambda r: self._box_end('failed', r), 'dock: turn to the box')
                return
        if self.dock['backoffs'] < 1:
            self.dock['backoffs'] += 1
            self._event(f'{box.id}: not measured ({why}): backing off '
                        f'{100 * st.dock_backoff_m:.0f} cm to look again')
            self._await(self.p.drive_straight(-st.dock_backoff_m), st.drive_timeout_s,
                        lambda: self._goto('BOX_LOOK', stage='far'),
                        lambda r: self._box_end('failed', r), 'dock: back off')
            return
        self._box_end('lost', f'the camera does not find the box in front of the robot ({why})')

    def _reanchor(self):
        """First look: no box inside the band where ours was spotted, but one box seen
        steadily beside it (self._gate_misses: along/across of every box seen, against the
        spotting ray). Take that box as ours, once, and look again. False if the boxes seen
        do not agree on one place, it is too far from the spot, it lies in the drop zone,
        or another box we handled stands there."""
        box, st = self.box, self.s
        spot, misses = self.dock.get('spot'), list(self._gate_misses or [])
        if spot is None or self.dock.get('reanchors', 0) >= 1 or len(misses) < st.dock_min_frames:
            return False
        # the largest group of sightings within 8 cm of each other: one box, not neighbours
        groups = [[m for m in misses if math.hypot(m[0] - c[0], m[1] - c[1]) <= 0.08]
                  for c in misses]
        best = max(groups, key=len)
        if len(best) < st.dock_min_frames:
            return False
        al = float(np.median([m[0] for m in best]))
        ac = float(np.median([m[1] for m in best]))
        sx, sy, ux, uy, _, _, _ = spot
        nx, ny = sx + al * ux - ac * uy, sy + al * uy + ac * ux
        if math.hypot(nx - sx, ny - sy) > st.dock_reanchor_m:
            return False
        dz = self.world.drop_zone if self.world is not None else None
        if dz is not None and dz.contains(nx, ny):
            return False
        if any(b is not box and b.status in ('carried', 'in_dock', 'delivered', 'on_floor')
               and math.hypot(b.x - nx, b.y - ny) < 0.15 for b in self.boxes):
            return False
        self.dock['reanchors'] += 1
        self._event(f'{box.id}: no box where it was spotted, but one stands '
                    f'{100 * al:+.0f} cm along / {100 * ac:+.0f} cm across ({len(best)} '
                    f'frames): docking to that one')
        box.x, box.y = nx, ny
        here = self.p.slam_pose()
        if here is not None:
            dx, dy = nx - here[0], ny - here[1]
            r = math.hypot(dx, dy)
            if r > 1e-3:
                self.dock['spot'] = (nx, ny, dx / r, dy / r, r, here[0], here[1])
        self.dock['others'] = []
        self._goto('BOX_LOOK', stage='far')
        return True

    # ── what next after a look ───────────────────────────────────────────
    def _dock_decide(self, stage):
        box, st = self.box, self.s
        odom = self._odom()
        if odom is None:
            # no pose at all right now (the measurement itself had one): look again
            # rather than drive on nothing
            self._event(f'{box.id}: no odometry or SLAM pose to place the face line: '
                        'looking again')
            self._goto('BOX_LOOK', stage=stage)
            return
        a, e, psi = BD.line_coords(odom, self.dock['line'])
        a_pre, a_hand = self._a_goal(st.dock_pre_gap), self._a_goal(st.dock_handoff_gap)
        near_line = abs(e) <= st.dock_roll_m and abs(psi) <= math.radians(st.dock_roll_deg)
        if stage == 'far':
            if near_line and abs(a - a_pre) <= 0.03:
                self._goto('BOX_LOOK', stage='near')
            elif near_line and a > a_pre:
                self._roll(a_pre, 'look')
            else:
                self._goto('BOX_MOVE', a_goal=a_pre)
            return
        if box.company is None:
            self._read_company(final=False)
        ok_in = abs(e) <= st.dock_in_m and abs(psi) <= math.radians(st.dock_in_deg)
        if ok_in and a - a_hand < st.dock_roll_min_m and \
                (abs(e) > 0.006 or abs(psi) > math.radians(2.5)):
            ok_in = False         # too close to the face to straighten out on the way in
        if ok_in:
            self._roll(a_hand, 'pick')
        elif self.dock['moves'] < st.dock_max_moves:
            self._goto('BOX_MOVE', a_goal=a_pre)
        else:
            self._event(f'{box.id}: still {100 * e:+.1f} cm / {math.degrees(psi):+.1f} deg off '
                        f'after {self.dock["moves"]} moves: rolling in anyway (the line '
                        f'follower corrects on the way)')
            self._roll(a_hand, 'pick')

    def _close_qr_votes(self):
        """Votes from the QR codes read since this phase began, from close up in front
        of the box (rolling in, picking): in each frame the largest code near the middle
        of the image, which is ours (a neighbour's is off to the side)."""
        if not self.dock:
            return 0
        n = 0
        for _, d in self._messages('qr'):
            width = float((d.get('frame') or [640, 480])[0])
            best = None
            for c in d.get('codes') or []:
                txt = str(c.get('text', '')).strip().lower()
                pts = c.get('corners') or []
                if txt not in self.s.companies or len(pts) < 4:
                    continue
                us = [q[0] for q in pts]
                cu, size = sum(us) / len(us), max(us) - min(us)
                if abs(cu - 0.5 * width) > 0.25 * width:
                    continue
                if best is None or size > best[1]:
                    best = (txt, size)
            if best is not None:
                self.dock['qr'][best[0]] = self.dock['qr'].get(best[0], 0) + 1
                n += 1
        return n

    def _read_company(self, final=True):
        """The box's company from the QR votes. final=False (the look at the pre-pose):
        no votes yet decides nothing - the code is read again from closer, while rolling
        in and during the pick, where it is twice as large in the image."""
        box = self.box
        votes = self.dock.get('qr') or {}
        fallback = str(self.s.no_qr_company or '').strip().lower()
        if votes:
            box.company = max(votes, key=votes.get)
            self._event(f'{box.id}: QR "{box.company}"')
        elif not final:
            if not self.dock.get('qr_deferred'):
                self.dock['qr_deferred'] = True
                self._event(f'{box.id}: QR code not read yet: reading it from closer, '
                            f'while rolling in and during the pick')
        elif fallback in self.s.companies:
            box.company = fallback
            self._event(f'{box.id}: no QR code read on the front face: picked anyway, it '
                        f'goes to {fallback} (no_qr_company)')
        else:
            box.data_missing = True
            self._event(f'{box.id}: no QR code read: "data missing"')

    # ── BOX_MOVE: turn - drive - turn onto the line, at the pre-pose ─────
    def _enter_BOX_MOVE(self, a_goal):
        box = self.box
        self.dock['moves'] += 1
        self._vision()                              # the models only run in the looks
        odom = self._odom()
        px, py, heading = BD.pose_on_line(self.dock['line'], a_goal)
        a, e, psi = BD.line_coords(odom, self.dock['line'])
        self.detail = (f'{box.id}: moving onto the face\'s center line '
                       f'({100 * e:+.1f} cm, {math.degrees(psi):+.1f} deg off)')
        self._event(self.detail)
        self._move_to(odom, px, py, heading, lambda: self._goto('BOX_LOOK', stage='near'),
                      'dock move')

    def _move_to(self, pose, px, py, heading, ok, what, fail=None):
        """Turn - drive - turn by odometry to (px, py) facing `heading` (pose's frame)."""
        t = self.s.drive_timeout_s
        if fail is None:
            fail = lambda r: self._box_end('failed', r)      # noqa: E731
        dx, dy = px - pose[0], py - pose[1]
        run = math.hypot(dx, dy)
        to_p = wrap(math.atan2(dy, dx) - pose[2]) if run > 0.02 else 0.0
        if abs(to_p) > math.pi / 2:                     # behind: back up to it instead
            to_p, run = wrap(to_p + math.pi), -run
        self.p.send_velocity(0.0, 0.0)

        def turn_to_face():
            self._await(self.p.rotate(wrap(heading - pose[2] - to_p)), t, ok, fail,
                        f'{what}: final turn')

        def drive():
            if abs(run) <= 0.02:
                turn_to_face()
                return
            self._await(self.p.drive_straight(run), t, turn_to_face, fail, f'{what}: drive')
        self._await(self.p.rotate(to_p), t, drive, fail, f'{what}: turn')

    # ── BOX_ROLL: along the line (odometry), to the pre-pose or the hand-off ──
    def _roll(self, a_goal, then):
        self._goto('BOX_ROLL', a_goal=a_goal, then=then)

    def _enter_BOX_ROLL(self, a_goal, then='pick'):
        st = self.s
        if then == 'pick' and self.box.company is None:
            self._vision('qr')                      # the company: read from closer
            self.ph['look_from'] = self.p.now()
        else:
            self._vision()                          # the models only run in the looks
        odom = self._odom()
        a, _, _ = BD.line_coords(odom, self.dock['line'])
        if a < a_goal - 0.005 and then == 'pick':
            # already closer than the hand-off (a look from close up): no rolling back
            # here, pick_back's window is wide enough
            a_goal = a
        self.ph.update(a_goal=a_goal, then=then, log_next=0.0,
                       until=self.p.now() + st.dock_timeout_s)
        gap = a_goal - st.robot_front_x
        self.detail = (f'{self.box.id}: rolling in along the face line to '
                       f'{100 * gap:.0f} cm' + (' (pre-pose)' if then == 'look' else
                                                ' (forklift hand-off)'))

    def _tick_BOX_ROLL(self, now):
        box, st, ph = self.box, self.s, self.ph
        odom = self._odom()
        if odom is None or now > ph['until']:
            self.p.send_velocity(0.0, 0.0)
            self._box_end('failed', 'dock roll: no odometry' if odom is None else
                          'dock roll timed out')
            return
        # The LiDAR's word on the face, live: what it sees over the box is at least
        # dock_lidar_behind behind the face (or it is the face): if the face must be
        # closer than the line says, the line moves toward the robot and it stops earlier.
        mode, shift, depth = self._lidar(self._line_base(odom))
        if mode is not None and shift > 0.003:
            fx, fy, n = self.dock['line']
            self.dock['line'] = (fx + shift * math.cos(n), fy + shift * math.sin(n), n)
            ph['lidar_shift'] = ph.get('lidar_shift', 0.0) + shift
            if ph['lidar_shift'] - ph.get('lidar_logged', 0.0) >= 0.01:
                ph['lidar_logged'] = ph['lidar_shift']
                self._event(f'{box.id}: LiDAR: ' + ('the box' if mode == 'box' else
                            'a panel / wall') + f' {100 * depth:+.1f} cm behind the face: '
                            f'the face is {100 * ph["lidar_shift"]:.1f} cm closer than '
                            f'measured, stopping earlier')
        v, w, left = BD.follow_line(odom, self.dock['line'], ph['a_goal'], st.dock_speed,
                                    st.dock_min_speed, st.dock_finish_m, st.dock_max_w)
        if left <= 0.003:
            self.p.send_velocity(0.0, 0.0)
            a, e, psi = BD.line_coords(odom, self.dock['line'])
            gap = a - st.robot_front_x
            self.dock['gap'] = gap
            moved = ph.get('lidar_shift', 0.0)
            self._event(f'{box.id}: stopped: face {100 * gap:.1f} cm ahead of the fork tips, '
                        f'{100 * e:+.1f} cm off its center line, {math.degrees(psi):+.1f} deg '
                        f'off square (odometry' + (f'; the LiDAR moved the face '
                                                   f'{100 * moved:.1f} cm closer' if moved
                                                   else '') + ')')
            if ph['then'] == 'look':
                self._goto('BOX_LOOK', stage='near')
            else:
                if box.company is None:
                    self._close_qr_votes()
                    if self.dock.get('qr'):
                        self._read_company()
                if box.company is None:
                    self._vision('qr')              # still unknown: read during the pick
                else:
                    self._vision()
                self._goto('PICK')
            return
        self.p.send_velocity(v, w)
        if now >= ph['log_next']:
            ph['log_next'] = now + st.servo_log_s
            a, e, psi = BD.line_coords(odom, self.dock['line'])
            li = '-' if mode is None else (('panel ' if mode == 'behind' else 'box ') +
                                           f'{100 * depth:+.1f} cm behind the face')
            self._event(f'{box.id} roll: {100 * left:.1f} cm to go, {100 * e:+.1f} cm off the '
                        f'line, {math.degrees(psi):+.1f} deg, LiDAR {li} -> v {v:.2f} m/s, '
                        f'w {w:+.2f} rad/s')

    def _enter_ACQUIRE(self, again=False, retried=False):
        self.ph.update(again=again, retried=retried)
        self.detail = f'{self.box.id}: near detector'
        self._start_look(('box_target',), self.s.acquire_s)

    def _tick_ACQUIRE(self, now):
        if not self._look_done(now):
            return
        box, ph = self.box, self.ph
        target = self._latest_target()
        if target is None:
            if not ph['retried']:
                self._event(f'{box.id}: not seen from the approach pose; looking again')
                self._goto('ACQUIRE', again=ph['again'], retried=True)
            else:
                self._box_end('lost', 'lost during the approach')
            return
        cam, pose = self.p.camera(), self.p.slam_pose()
        sg = G.locate_box(cam, pose, target['box'], self.spec)
        jump = math.hypot(sg.x - box.x, sg.y - box.y)
        box.x, box.y, box.level = sg.x, sg.y, sg.level
        box.yaw = wrap(pose[2] + math.pi)        # pick face looks at the robot (open floor)
        if box.level == 0:
            fit = self._face_fit()
            if fit is not None:
                dist, yaw_err = fit
                box.yaw = wrap(pose[2] + math.pi + yaw_err)
                c = dist + self.spec.depth / 2
                box.x = pose[0] + c * math.cos(pose[2])
                box.y = pose[1] + c * math.sin(pose[2])
        if jump > self.s.refine_jump and not ph['again']:
            self._event(f'{box.id}: {jump:.2f} m from the first estimate; approaching again')
            self._goto('APPROACH', again=True)
            return
        self._event(f'{box.id}: at ({box.x:.2f}, {box.y:.2f}), level {box.level}, pick face '
                    f'{math.degrees(box.yaw):.0f} deg')
        self._begin_inspect(on_floor=False)

    def _latest_target(self):
        msgs = [d for _, d in self._messages('box_target') if d.get('found')]
        return msgs[-1] if msgs else None

    def _begin_inspect(self, on_floor):
        box = self.box
        foot = G.BoxFootprint(box.x, box.y, box.yaw, self.spec)
        views = G.face_viewpoints(foot, self.world.grid, self.world.trav,
                                  standoff=self._base_dist(self.s.inspect_gap)
                                  - self.spec.depth / 2,
                                  max_off_axis=math.radians(self.s.max_off_axis_deg))
        here = self.p.slam_pose()
        others = [(n, p) for n, p in views if n != 'front' and p is not None]
        if not self.s.inspect_other_faces:
            others = []                        # only the face in front of the robot
        self.inspect = {'on_floor': on_floor, 'queue': G.order_viewpoints(here, others),
                        'tried': ['front'], 'reachable': 1 + len(others)}
        self._goto('INSPECT_READ', face='front')

    def _enter_INSPECT_GO(self):
        q = self.inspect['queue']
        if not q:
            self._inspect_finished()
            return
        name, pose = q[0]
        self.detail = f'{self.box.id}: going to the {name} face'

        def skip(reason):
            self._event(f'{self.box.id}: {name} face skipped ({reason})')
            q.pop(0)
            self._goto('INSPECT_GO')

        def arrived():
            q.pop(0)
            self.inspect['tried'].append(name)
            self._goto('INSPECT_READ', face=name)
        self._nav(pose, self.s.profile_patrol, arrived, skip, f'{name} face')

    def _enter_INSPECT_READ(self, face='front'):
        self.ph['face'] = face
        self.detail = f'{self.box.id}: reading the QR code ({face} face)'
        self._start_look(('box_target', *self._qr_if_needed()), self.s.read_s)

    def _tick_INSPECT_READ(self, now):
        if not self._look_done(now):
            return
        company = self._read_qr()
        if company:
            self.box.company = company
            self._event(f'{self.box.id}: QR "{company}" on the {self.ph["face"]} face')
            self._inspect_finished()
            return
        self._goto('INSPECT_GO')

    def _read_qr(self):
        """Company of the QR code that lies inside the target box's outline, or None."""
        targets = [(d.get('stamp', t), d) for t, d in self._messages('box_target')
                   if d.get('found')]
        if not targets:
            return None
        for t, d in self._messages('qr'):
            stamp = d.get('stamp', t)
            near = min(targets, key=lambda td: abs(td[0] - stamp))
            if abs(near[0] - stamp) > self.s.qr_pair_dt:
                continue
            poly = G.box_polygon(near[1])
            for code in d.get('codes', []):
                text = str(code.get('text', '')).strip().lower()
                if text in self.s.companies and G.qr_belongs_to_box(code.get('corners', []), poly):
                    return text
        return None

    def _inspect_finished(self):
        box, ins = self.box, self.inspect
        self._vision()
        fallback = str(self.s.no_qr_company or '').strip().lower()
        if box.company is None and fallback in self.s.companies:
            box.company = fallback
            self._event(f'{box.id}: no QR code read on the {", ".join(ins["tried"])} face: '
                        f'picked anyway, it goes to {fallback} (no_qr_company)')
        if box.company is None:
            if ins['on_floor']:
                self._box_end('unknown', 'no QR code readable on the open floor: left in the '
                              'free area')
                return
            box.data_missing = True
            self._event(f'{box.id}: no QR code on {len(ins["tried"])}/{ins["reachable"]} '
                        'faces: "data missing", it is read again in the free area')
        self.ph['align_tries'] = 0
        # Read from the pick face's side (always, with inspect_other_faces false): the
        # Align action squares the robot up from here, no navigation goal near the box.
        self._goto('ALIGN', tries=0, near=ins['tried'][-1] == 'front')

    # =====================================================================
    # BOX TASK: align, close in, pick
    # =====================================================================
    def _face_pose(self, box):
        """Center of the pick face, x axis pointing out of the box."""
        return (box.x + self.spec.depth / 2 * math.cos(box.yaw),
                box.y + self.spec.depth / 2 * math.sin(box.yaw), box.yaw)

    def _enter_ALIGN(self, tries=0, near=False):
        box = self.box
        self._vision()
        self.ph['tries'] = tries
        standoff = self.s.robot_front_x + self.s.align_gap
        face = self._face_pose(box)
        goal = G.pose_facing(face[:2], face[2], standoff)
        here = self.p.slam_pose()
        if not near and here is not None and (
                math.hypot(goal[0] - here[0], goal[1] - here[1]) > 0.25
                or abs(wrap(goal[2] - here[2])) > math.radians(35)):
            # Away from the pick face (e.g. after reading the back): drive there first.
            self.detail = f'{box.id}: back to the pick face'
            pose = self._approach_pose(box, self.s.approach_gap)
            if pose is None:
                self._box_end('failed', 'the pick face cannot be reached')
                return
            self._nav(pose, self.s.profile_patrol,
                      lambda: self._goto('ALIGN', tries=tries, near=True),
                      lambda r: self._box_end('failed', r), 'to the pick face')
            return
        self.detail = f'{box.id}: aligning with the pick face'
        h = self.p.align(face, standoff, self.s.profile_patrol)
        self._await(h, self.s.align_timeout_s, lambda: self._goto('ALIGN_CHECK', tries=tries),
                    lambda r: self._align_failed(r, tries), f'{box.id} align')

    def _align_failed(self, reason, tries):
        if tries + 1 < self.s.align_tries:
            self._event(f'{reason}; approaching again')
            pose = self._approach_pose(self.box, self.s.approach_gap)
            if pose is None:
                self._box_end('failed', reason)
                return
            self._nav(pose, self.s.profile_patrol,
                      lambda: self._goto('ALIGN', tries=tries + 1, near=True),
                      lambda r: self._box_end('failed', r), 'realign')
        else:
            self._box_end('failed', reason)

    def _enter_ALIGN_CHECK(self, tries=0):
        box = self.box
        gap = self.s.align_gap
        if box.level == 0:
            fit = self._face_fit()
            if fit is not None:
                dist, yaw_err = fit
                gap = dist - self.s.robot_front_x
                if abs(yaw_err) > math.radians(self.s.align_yaw_tol_deg):
                    pose = self.p.slam_pose()
                    box.yaw = wrap(pose[2] + math.pi + yaw_err)
                    if tries + 1 < self.s.align_tries:
                        self._event(f'{box.id}: {math.degrees(yaw_err):.1f} deg off the face; '
                                    'aligning again')
                        self._goto('ALIGN', tries=tries + 1, near=True)
                        return
                    self._event(f'{box.id}: still {math.degrees(yaw_err):.1f} deg off; '
                                'continuing (the forklift fine-aligns)')
        self._goto('CLOSE_IN', gap=gap)

    def _enter_CLOSE_IN(self, gap=None):
        gap = self.s.align_gap if gap is None else gap
        dist = gap - self.s.ready_gap
        self.detail = f'{self.box.id}: closing in {100 * dist:.0f} cm by odometry'
        self._await(self.p.drive_straight(dist), self.s.drive_timeout_s,
                    lambda: self._goto('PICK'), lambda r: self._box_end('failed', r), 'close in')

    def _face_fit(self):
        """(distance along x, yaw error) of the box face in front of the robot, or None
        (the Sendero path's checks): the LiDAR when it sees the boxes, else the bottom
        edge of the near model's outline of the box."""
        if self.s.lidar_sees_boxes:
            return self.p.scan_face()
        cam = self.p.camera()
        if cam is None:
            return None
        msgs = [d for _, d in self.p.messages('box_target', self.p.now() - 0.6)
                if d.get('found') and d.get('polygon')]
        if not msgs:
            return None
        d = msgs[-1]
        level = self.box.level if self.box is not None else 0
        return G.face_from_mask(cam, d['polygon'], d.get('frame') or [2 * cam.cx, 2 * cam.cy],
                                self._level_z(level))

    def _forks_up(self):
        """The lift's height when the forks are above forks_down_mm, else None (down,
        or no lift height known)."""
        h = getattr(self.p, 'lift_height', None)
        try:
            h = float(h)
        except (TypeError, ValueError):
            return None
        return h if h > self.s.forks_down_mm else None

    def _forks_down_then(self, then, why):
        """Lower the forks (SetDownBox) when they are up, then then(); a failure to lower
        stops for the operator (a pick with raised forks hits the box or the rack)."""
        h = self._forks_up()
        if h is None:
            then()
            return
        box_id = self.box.id if self.box else '-'
        self._event(f'{box_id}: forks still up at {h:.0f} mm {why}: lowering them first')
        self.detail = f'{box_id}: lowering the forks ({h:.0f} mm)'
        self._await(self.p.set_down(box_id, 'forks_down'), self.s.set_down_timeout_s,
                    then,
                    lambda r: self._hold_error(f'{box_id}: cannot lower the forks ({r}); '
                                               'check the lift', self.phase),
                    'lower the forks')

    def _enter_PICK(self):
        if self._forks_up() is not None and not self.ph.get('forks_checked'):
            self.ph['forks_checked'] = True
            self._forks_down_then(self._start_pick, 'before the pick')
            return
        self._start_pick()

    def _start_pick(self):
        box = self.box
        gap = self.s.ready_gap
        if self._vision_mode() and self.dock.get('gap') is not None:
            gap = max(0.0, self.dock['gap'])            # where the dock roll stopped
        else:
            fit = self._face_fit()
            if fit is not None:
                gap = max(0.0, fit[0] - self.s.robot_front_x)
        box.picks += 1
        self.ph['look_from'] = self.p.now()        # QR codes read during the pick
        self.detail = f'{box.id}: PickBox (forklift), attempt {box.picks}'
        self._await(self.p.pick(box.id, box.level, self._face_pose(box), gap),
                    self.s.pick_timeout_s, self._picked, self._pick_failed, f'{box.id} PickBox')

    def _picked(self):
        box = self.box
        if box.company is None and self.dock:
            self._close_qr_votes()
            self._read_company()                    # final: the fallback if still unread
            self._vision()
        box.status = 'carried'
        self.p.set_carrying(True)
        self._event(f'{box.id}: picked')
        self._goto('POST_PICK')

    def _enter_POST_PICK(self):
        self._await(self.p.drive_straight(-self.s.back_off), self.s.drive_timeout_s,
                    lambda: self._goto('DELIVER_GO'),
                    lambda r: (self._event(r), self._goto('DELIVER_GO')), 'back off')

    def _pick_failed(self, reason):
        box = self.box
        self._event(f'{box.id}: {reason}')
        if 'FAULT' in reason:
            # the lift itself failed (lost its reference, encoder fault): more tries only
            # wait for a height that never comes. Stop here for the operator.
            self._hold_error(f'{box.id}: the lift is in FAULT ({reason}); check the lift, '
                             'then restart the program (X, then S)', 'BOX_LOOK', stage='near')
            return
        # A pick can fail with the forks already under the box and partly raised (the
        # lift stalls under the load): lower them first (SetDownBox: forks to 0 mm), so
        # backing off does not drag the box, then go on as before.
        self.detail = f'{box.id}: pick failed: lowering the forks before backing off'
        self._await(self.p.set_down(box.id, 'pick_failed'), self.s.set_down_timeout_s,
                    lambda: self._after_pick_failed(),
                    lambda r: (self._event(f'{box.id}: lowering the forks: {r}'),
                               self._hold_error(f'{box.id}: the lift is in FAULT ({r}); check '
                                                'the lift, then restart the program (X, then S)',
                                                'BOX_LOOK', stage='near')
                               if 'FAULT' in str(r) else self._after_pick_failed()),
                    'lower the forks')

    def _after_pick_failed(self):
        box = self.box
        if self._vision_mode() and self.dock.get('line') is not None:
            # back to the pre-pose along the face line, measure again, roll in again
            odom = self._odom()
            if odom is not None:
                a, _, _ = BD.line_coords(odom, self.dock['line'])
                back = max(0.0, self._a_goal(self.s.dock_pre_gap) - a)
            else:                    # no fresh odometry: from the hand-off it stood at
                back = max(0.0, self.s.dock_pre_gap - self.s.dock_handoff_gap)
            self.dock.update(moves=0, gap=None)

            def look():
                if box.picks < self.s.pick_tries:
                    self._goto('BOX_LOOK', stage='near')
                else:
                    self._box_end('failed', f'PickBox failed {box.picks} times')
            self._await(self.p.drive_straight(-back), self.s.drive_timeout_s, look,
                        lambda r: (self._event(r), look()), 'back to the pre-pose')
            return
        back = self.s.align_gap - self.s.ready_gap

        def again():
            if box.picks < self.s.pick_tries:
                self._goto('ALIGN', tries=0)
            else:
                self._box_end('failed', f'PickBox failed {box.picks} times')

        self._await(self.p.drive_straight(-back), self.s.drive_timeout_s, again,
                    lambda r: (self._event(r), again()), 'back off')

    # =====================================================================
    # DELIVERY
    # =====================================================================
    def _enter_DELIVER_GO(self, dock=None, tried=()):
        box = self.box
        self._vision()
        if self.s.deliver_to == 'drop_zone' and self.world.drop_zone is not None:
            self._goto('FLOOR_GO', why='to the drop zone')
            return
        if dock is None and box.company is not None and box.company not in self.world.docks \
                and self.world.openings:
            self._goto('OPENING_GO', tried=list(tried))
            return
        if dock is None and (box.company is None or box.company not in self.world.docks):
            why = 'data missing' if box.company is None else f'no dock known for {box.company}'
            self._no_dock(why)
            return
        d = self.world.docks[dock or box.company]
        tried = list(tried)
        # Sendero stopping short of the entrance (close and still): take over from there
        self.ph.update(goal=d.entrance, dock=d.company, still_pose=None,
                       still_since=self.p.now())
        self.detail = f'{box.id}: carrying it to the {d.company} dock'
        self._nav(d.entrance, self.s.profile_carrying,
                  lambda: self._at_dock(d.company, tried),
                  lambda r: self._hold_error(f'{box.id}: cannot reach the dock ({r})',
                                             'DELIVER_GO', dock=d.company, tried=tried),
                  'to the dock')

    # ── an opening whose company is not known: read its logo ─────────────
    def _opening_look_pose(self, o):
        th = o.entrance[2]                          # facing into the opening
        mouth = (0.5 * (o.entrance[0] + o.inside[0]), 0.5 * (o.entrance[1] + o.inside[1]))
        d = self.s.opening_look_standoff
        return (mouth[0] - d * math.cos(th), mouth[1] - d * math.sin(th),
                wrap(th + math.radians(self.s.opening_look_turn_deg)))

    def _enter_OPENING_GO(self, tried=()):
        box = self.box
        here = self.p.slam_pose() or (0.0, 0.0, 0.0)
        left = [o for o in self.world.openings if tuple(o.entrance) not in
                [tuple(t) for t in tried]]
        if not left:
            self._no_dock(f'no opening shows the {box.company} logo')
            return
        o = min(left, key=lambda q: math.hypot(q.entrance[0] - here[0], q.entrance[1] - here[1]))
        goal = self._opening_look_pose(o)
        self.ph.update(opening=o, goal=goal, still_pose=None, still_since=self.p.now())
        self.detail = f'{box.id}: to a dock opening, to read its logo'
        self._nav(goal, self.s.profile_carrying,
                  lambda: self._goto('OPENING_LOOK', opening=o, tried=list(tried)),
                  lambda r: (self._event(f'{box.id}: opening unreachable ({r})'),
                             self._goto('OPENING_GO', tried=list(tried) + [o.entrance])),
                  'to the opening')

    def _watch_opening_leg(self, now):
        """Carrying a box, Sendero may not reach the exact pose in front of an opening
        (the box makes the robot longer, the opening is near walls): once the robot is
        close and has stood still for dock_still_s, read the logo from there, after
        turning to the pose's heading."""
        pose, ph, st = self.p.slam_pose(), self.ph, self.s
        goal = ph.get('goal')
        if pose is None or goal is None or ph.get('took_over'):
            return
        sp = ph.get('still_pose')
        if sp is None or math.hypot(pose[0] - sp[0], pose[1] - sp[1]) > 0.02 or \
                abs(wrap(pose[2] - sp[2])) > 0.05:
            ph['still_pose'], ph['still_since'] = pose, now
            return
        if now - ph['still_since'] < st.dock_still_s:
            return
        off = math.hypot(pose[0] - goal[0], pose[1] - goal[1])
        if off > st.opening_near_m:
            return                      # far from it: Sendero's own recoveries go on
        w, self.wait = self.wait, None
        try:
            w['h'].cancel()
        except Exception:                      # noqa: BLE001
            pass
        self.p.cancel_motion()
        ph['took_over'] = True
        tried = list(ph.get('_args', {}).get('tried', []))
        turn = wrap(goal[2] - pose[2])
        if self.phase == 'DELIVER_GO':              # a known dock: check its logo, square up
            dock = ph['dock']
            where = f'the {dock} dock entrance'
            after = lambda: self._at_dock(dock, tried)  # noqa: E731
        else:
            o = ph['opening']
            where = 'the pose in front of the opening'
            after = lambda: self._goto('OPENING_LOOK', opening=o, tried=tried)  # noqa: E731
        self._event(f'{self.box.id}: Sendero stopped {100 * off:.0f} cm from {where}: '
                    f'reading its logo from here (turning {math.degrees(turn):+.0f} deg first)')
        if abs(turn) < math.radians(8):
            after()
            return
        self._await(self.p.rotate(turn), st.drive_timeout_s, after, lambda r: after(),
                    'turn to the logo')

    def _enter_OPENING_LOOK(self, opening=None, tried=(), scan=0):
        self.ph.update(opening=opening, tried=list(tried), scan=scan)
        self.detail = f'{self.box.id}: reading the logo of the opening' + (
            f' (look {scan + 1}/{1 + 2 * (self.s.logo_scan_deg > 0)})' if scan else '')
        self._start_look(('logos',), self.s.logo_look_s)

    def _tick_OPENING_LOOK(self, now):
        if not self._look_done(now):
            return
        box, ph = self.box, self.ph
        o = ph['opening']
        counts, right, placed = self._logo_reads(o)
        ignored = set()
        if not placed:
            # No camera / pose to place the logos: a company whose dock is already known
            # at another opening is a neighbour's logo (the logos hang beside the
            # openings, so the next opening's is often in view): it never names this one.
            elsewhere = {c for c, d in self.world.docks.items()
                         if math.hypot(d.entrance[0] - o.entrance[0],
                                       d.entrance[1] - o.entrance[1]) > 0.30}
            ignored = {c for c in counts if c in elsewhere}
            counts = {c: n for c, n in counts.items() if c not in elsewhere}
        self._vision()
        tried = ph['tried'] + [o.entrance]
        if ignored and not ph.get('ignored_logged'):
            ph['ignored_logged'] = True
            self._event(f'{box.id}: at this opening the camera also sees '
                        f'{", ".join(sorted(ignored))} - another opening\'s dock: ignored')
        if right and not ph.get('right_logged'):
            ph['right_logged'] = True
            self._event(f'{box.id}: right of this opening the camera sees '
                        f'{", ".join(sorted(right))}: the next opening\'s logo, not this one\'s')
        if not counts:
            # not in view (Sendero's heading, the logo's place beside the opening): look
            # a little to the left, then to the right, before the next opening
            scan, step = ph.get('scan', 0), math.radians(self.s.logo_scan_deg)
            turns = [step, -2.0 * step] if step > 0 else []
            if scan < len(turns):
                self._event(f'{box.id}: no logo in view at the opening: turning '
                            f'{math.degrees(turns[scan]):+.0f} deg to look again')
                nxt = dict(opening=o, tried=ph['tried'], scan=scan + 1)
                self._await(self.p.rotate(turns[scan]), self.s.drive_timeout_s,
                            lambda: self._goto('OPENING_LOOK', **nxt),
                            lambda r: self._goto('OPENING_LOOK', **nxt), 'logo scan turn')
                return
            self._event(f'{box.id}: no logo read at the opening ({o.entrance[0]:.2f}, '
                        f'{o.entrance[1]:.2f})')
            self._goto('OPENING_GO', tried=tried)
            return
        company = max(counts, key=counts.get)
        self._name_dock(o, company)
        self._event(f'{box.id}: the opening at ({o.entrance[0]:.2f}, {o.entrance[1]:.2f}) is '
                    f'the {company} dock')
        if company == box.company:
            self._goto('DOCK_ALIGN', dock=company)
        else:
            self._goto('OPENING_GO', tried=tried)

    def _at_dock(self, dock, tried=()):
        """At a dock's entrance: square up, after checking its logo (not for a dock
        from fixed_logos: it is known for certain)."""
        if dock in self.fixed_docks:
            self._goto('DOCK_ALIGN', dock=dock)
        else:
            self._goto('CONFIRM_LOGO', dock=dock, tried=tried)

    def _enter_CONFIRM_LOGO(self, dock=None, tried=()):
        dock = dock or self.box.company
        if dock in self.fixed_docks:              # fixed_logos: known, nothing to check
            self._goto('DOCK_ALIGN', dock=dock)
            return
        self.ph.update(dock=dock, tried=list(tried))
        self.detail = f'{self.box.id}: confirming the {dock} logo'
        self._start_look(('logos',), self.s.logo_look_s)

    def _tick_CONFIRM_LOGO(self, now):
        if not self._look_done(now):
            return
        self._vision()
        box, ph = self.box, self.ph
        d = self.world.docks.get(ph['dock'])
        own, right, placed = self._logo_reads(d) if d is not None else ({}, {}, False)
        expected = (self.s.fallback_dock if self._fallback_for == box.id
                    else box.company)
        if expected in own or (not own and not right and not self.s.require_logo) or \
                (placed and not own and right and expected not in right
                 and not self.s.require_logo):
            if not own:
                self._event(f'{box.id}: no logo seen left of the {ph["dock"]} opening'
                            + (f' (right of it: {", ".join(sorted(right))}, the next '
                               'opening\'s)' if right else '') + '; entering anyway')
            self._goto('DOCK_ALIGN', dock=ph['dock'])
            return
        tried = ph['tried'] + [ph['dock']]
        reads = sorted(own) or 'nothing'
        self._event(f'{box.id}: the logo at the {ph["dock"]} dock reads {reads}'
                    + (f' (right of it: {", ".join(sorted(right))})' if right else '')
                    + f', expected {expected}')
        if placed and own and d is not None:
            # its own logo names it: stage 2 put this company's dock at the wrong opening
            self._name_dock(d, max(own, key=own.get))
            tried = ph['tried'] + [ph['dock'], d.company]
        here = self.p.slam_pose() or (d.entrance if d is not None else (0.0, 0.0, 0.0))
        left = [q for c, q in self.world.docks.items() if c not in tried and c == expected]
        if not left and expected not in self.world.docks and self.world.openings:
            self._goto('OPENING_GO', tried=[])
            return
        left = left or [q for c, q in self.world.docks.items() if c not in tried]
        if not left:
            self._no_dock(f'no dock shows the {expected} logo')
            return
        nxt = min(left, key=lambda q: math.hypot(q.entrance[0] - here[0],
                                                 q.entrance[1] - here[1]))
        dock = nxt
        self._nav(dock.entrance, self.s.profile_carrying,
                  lambda: self._at_dock(dock.company, tried),
                  lambda r: self._no_dock(f'other dock unreachable ({r})'),
                  'to the next dock')

    def _logo_reads(self, dock):
        """The logos of the current look, by where they hang: (own, right, placed).
        own / right: {company: frames} left of the opening's middle (its own logo) / right
        of it (the next opening's); placed: False when there is no camera or pose to
        tell (or logo_side_check is off): then every logo counts as `own`."""
        cam, pose = self.p.camera(), self.p.slam_pose()
        can = bool(self.s.logo_side_check and cam is not None and pose is not None
                   and dock is not None)
        placed = False
        own, right = {}, {}
        cam_xy = G.transform_point(pose, (cam.T[0, 3], cam.T[1, 3])) if can else None
        for _, msg in self._messages('logos'):
            for det in msg.get('detections', []):
                if float(det.get('conf', 0.0)) < self.s.logo_min_conf:
                    continue
                c = str(det.get('company'))
                side = 'own'
                if can and det.get('center'):
                    u, v = (float(x) for x in det['center'][:2])
                    off = logo_offset(cam_xy, wrap(pose[2] + cam.bearing(u, v)), dock)
                    if off is not None:
                        placed = True
                        if not own_logo(off, dock.width, self.s.logo_side_max_m):
                            side = 'right' if off <= 0 else 'far'
                if side == 'own':
                    own[c] = own.get(c, 0) + 1
                elif side == 'right':
                    right[c] = right.get(c, 0) + 1
        return own, right, placed

    def _name_dock(self, dock, company):
        """`dock` is `company`'s (its own logo says so). A dock that had that company
        before, or this dock's old company, is corrected: the other opening goes back
        to the unnamed openings."""
        w = self.world
        old = dock.company if w.docks.get(dock.company) is dock else None
        if old == company:
            return
        if old:
            del w.docks[old]
        other = w.docks.pop(company, None)
        if other is not None and other is not dock:
            other.company = ''
            w.openings.append(other)
            self._event(f'the opening at ({other.entrance[0]:.2f}, {other.entrance[1]:.2f}) '
                        f'was taken for the {company} dock: its logo is elsewhere, '
                        'so its company is not known now')
        if old:
            self._event(f'the {old} dock at ({dock.entrance[0]:.2f}, {dock.entrance[1]:.2f}) '
                        f'shows the {company} logo on its left: it is the {company} dock')
        dock.company = company
        w.docks[company] = dock
        w.openings = [q for q in w.openings if q is not dock]
        self._save_docks()
        self._show_zones(0.0, force=True)

    def _enter_DOCK_ALIGN(self, dock=None, tries=0):
        """Square up in front of the trailer: turn - drive - turn by odometry to the
        entrance pose (Planisferio says where we are), the same moves as the box docking
        (a turn in place gets the break-away speed: the sim base does not turn slower).
        Again while more than dock_align_xy_m / dock_align_deg off (dock_align_tries).
        dock_align_mode 'sendero': Sendero's Align action instead."""
        d = self.world.docks[dock]
        self.ph['dock'] = dock
        if tries == 0:
            _, k, fits = self._dock_slot(dock)
            if not fits and self.s.dock_overflow:
                self._event(f'{self.box.id}: the {dock} trailer looks full ({k} boxes in it): '
                            f'taking it in anyway, {100 * self.s.dock_overflow_in_m:.0f} cm '
                            'past the mouth')
            elif not fits:
                self._event(f'{self.box.id}: the {dock} trailer is full ({k} boxes in it)')
                self._goto('FLOOR_GO', why=f'the {dock} trailer is full')
                return
            elif k:
                short = 100 * k * (self.spec.depth + self.s.dock_slot_gap)
                self._event(f'{self.box.id}: {k} box(es) already in the {dock} trailer: '
                            f'this one goes {short:.0f} cm short of the first')
        self.detail = f'{self.box.id}: squaring up to the {dock} trailer'
        if str(self.s.dock_align_mode).lower() == 'sendero':
            mouth_d = 0.35
            mouth = (d.entrance[0] + mouth_d * math.cos(d.entrance[2]),
                     d.entrance[1] + mouth_d * math.sin(d.entrance[2]),
                     wrap(d.entrance[2] + math.pi))
            self._await(self.p.align(mouth, mouth_d, self.s.profile_carrying),
                        self.s.align_timeout_s, lambda: self._goto('DOCK_IN', dock=dock),
                        lambda r: (self._event(f'{r}; entering from the entrance pose'),
                                   self._goto('DOCK_IN', dock=dock)), 'dock align')
            return
        pose = self.p.slam_pose()
        if pose is None:
            self._event(f'{self.box.id}: no Planisferio pose: entering from here')
            self._goto('DOCK_IN', dock=dock)
            return
        ex, ey, eth = d.entrance
        c, s_ = math.cos(eth), math.sin(eth)
        along = (pose[0] - ex) * c + (pose[1] - ey) * s_
        side = -(pose[0] - ex) * s_ + (pose[1] - ey) * c
        yaw = wrap(pose[2] - eth)
        off = (f'{100 * along:+.1f} cm along, {100 * side:+.1f} cm across, '
               f'{math.degrees(yaw):+.1f} deg')
        if abs(side) <= self.s.dock_align_xy_m and abs(along) <= 2 * self.s.dock_align_xy_m \
                and abs(yaw) <= math.radians(self.s.dock_align_deg):
            self._event(f'{self.box.id}: square to the {dock} trailer ({off})')
            self._goto('DOCK_IN', dock=dock)
            return
        if tries >= self.s.dock_align_tries:
            self._event(f'{self.box.id}: still {off} off the {dock} entrance after {tries} '
                        'moves: entering from here')
            self._goto('DOCK_IN', dock=dock)
            return
        self._event(f'{self.box.id}: squaring up to the {dock} trailer ({off} off the '
                    'entrance pose)')
        self._move_to(pose, ex, ey, eth,
                      lambda: self._goto('DOCK_ALIGN', dock=dock, tries=tries + 1),
                      'dock align',
                      fail=lambda r: (self._event(f'{r}; entering from here'),
                                      self._goto('DOCK_IN', dock=dock)))

    def _dock_count(self, dock):
        """Boxes this run already left in that trailer."""
        return sum(1 for b in self.boxes if b is not self.box and b.dock == dock
                   and b.status in ('in_dock', 'delivered'))

    def _dock_slot(self, dock):
        """Where the next box goes in that trailer (x, y), its slot number, and whether
        it still fits (its near face dock_min_inside_m past the mouth)."""
        d = self.world.docks[dock]
        k = self._dock_count(dock)
        th = d.entrance[2]
        step = self.spec.depth + self.s.dock_slot_gap
        back = k * step - self.s.dock_extra_in_m        # >0: toward the mouth
        x = d.inside[0] - back * math.cos(th)
        y = d.inside[1] - back * math.sin(th)
        along = (x - d.entrance[0]) * math.cos(th) + (y - d.entrance[1]) * math.sin(th)
        past_mouth = along - self.spec.depth / 2 - self.s.dock_entrance_standoff_m
        fits = past_mouth >= self.s.dock_min_inside_m
        if not fits and self.s.dock_overflow:
            # looks full: just past the mouth (dock_overflow_in_m), in front of the rest
            along = (self.s.dock_entrance_standoff_m + self.spec.depth / 2
                     + self.s.dock_overflow_in_m)
            x = d.entrance[0] + along * math.cos(th)
            y = d.entrance[1] + along * math.sin(th)
        return (x, y), k, fits

    def _dock_capacity(self, d):
        """How many boxes fit one behind the other in trailer d (Dock)."""
        th = d.entrance[2]
        along0 = (d.inside[0] - d.entrance[0]) * math.cos(th) + \
            (d.inside[1] - d.entrance[1]) * math.sin(th) + self.s.dock_extra_in_m
        room = along0 - self.spec.depth / 2 - self.s.dock_entrance_standoff_m \
            - self.s.dock_min_inside_m
        return max(0, int(room // (self.spec.depth + self.s.dock_slot_gap)) + 1) \
            if room >= 0 else 0

    def _dock_in_distance(self, dock):
        d = self.world.docks[dock]
        (x, y), _, _ = self._dock_slot(dock)
        here = self.p.slam_pose() or d.entrance
        dist = math.hypot(x - here[0], y - here[1])
        return max(0.0, dist - (self.s.robot_front_x + self.s.carry_gap + self.spec.depth / 2))

    def _enter_DOCK_IN(self, dock=None, tries=0):
        dist = self._dock_in_distance(dock)
        self.ph['dock'] = dock
        self.detail = f'{self.box.id}: driving {100 * dist:.0f} cm into the {dock} trailer'
        line = self.world.docks[dock].entrance if self.s.dock_in_line else None
        self.ph['start'] = self._odom()
        self._await(self.p.drive_straight(dist, centered=True, line=line),
                    self.s.drive_timeout_s,
                    lambda: self._goto('SET_DOWN', where='dock', dock=dock, dist=dist,
                                       tries=tries),
                    lambda r: self._dock_in_failed(r, dock, dist, tries),
                    'into the trailer')

    def _dock_in_failed(self, reason, dock, dist, tries):
        """The drive into the trailer stopped short (timed out, stuck). Far enough in:
        set the box down there. Else back out to the entrance and wait for the operator
        (DELIVER_GO from inside the trailer finds no path: run of 2026-12-07)."""
        box = self.box
        self.p.send_velocity(0.0, 0.0)
        start, now = self.ph.get('start'), self._odom()
        done = (math.hypot(now[0] - start[0], now[1] - start[1])
                if start is not None and now is not None else 0.0)
        done = min(done, dist)
        if dist > 0 and done >= self.s.dock_in_set_down_frac * dist:
            self._event(f'{box.id}: {reason} after {100 * done:.0f} of {100 * dist:.0f} cm '
                        f'into the {dock} trailer: setting the box down here')
            self._goto('SET_DOWN', where='dock', dock=dock, dist=done, tries=tries)
            return
        self._event(f'{box.id}: {reason} after {100 * done:.0f} of {100 * dist:.0f} cm: '
                    'backing out to the entrance')

        def hold(r=None):
            self._hold_error(f'{box.id}: {reason}' + (f'; backing out: {r}' if r else ''),
                             'DELIVER_GO', dock=dock)
        if done < 0.01:
            hold()
            return
        self._await(self.p.drive_straight(-done), self.s.drive_timeout_s, hold, hold,
                    'out of the trailer')

    def _enter_SET_DOWN(self, where='dock', dock=None, dist=0.0, tries=0, spot=None):
        box = self.box
        self.ph['_args'] = dict(where=where, dock=dock, dist=dist, tries=tries, spot=spot)
        self.detail = f'{box.id}: SetDownBox ({where})'
        self._await(self.p.set_down(box.id, where), self.s.set_down_timeout_s,
                    lambda: self._set_down_ok(where, dock, dist, spot),
                    lambda r: self._set_down_failed(r, where, dock, dist, tries, spot),
                    f'{box.id} SetDownBox')

    def _set_down_ok(self, where, dock, dist, spot=None):
        box = self.box
        self._event(f'{box.id}: set down ({where})')
        if where == 'dock':
            box.dock = dock
            box.status = 'in_dock'
            self._await(self.p.drive_straight(-dist), self.s.drive_timeout_s,
                        lambda: self._after_dock(), lambda r: (self._event(r), self._after_dock()),
                        'out of the trailer')
        else:
            self.p.set_carrying(False)
            box.status = 'on_floor'
            if spot is not None:
                box.x, box.y = spot
            self.world.dropped.append((box.x, box.y))
            self._goto('FLOOR_BACK')

    def _after_dock(self):
        self.p.set_carrying(False)
        self._box_end('delivered', f'delivered to the {self.box.dock} dock')

    def _set_down_failed(self, reason, where, dock, dist, tries, spot=None):
        box = self.box
        tries += 1
        self._event(f'{box.id}: {reason}')
        if tries >= self.s.set_down_tries:
            self._hold_error(f'{box.id}: SetDownBox failed {tries} times; the robot is still '
                             'holding the box', 'SET_DOWN', where=where, dock=dock, dist=dist,
                             tries=0, spot=spot)
            return
        if where == 'dock':
            self._await(self.p.drive_straight(-dist), self.s.drive_timeout_s,
                        lambda: self._goto('DOCK_IN', dock=dock, tries=tries),
                        lambda r: self._hold_error(r, 'SET_DOWN', where=where, dock=dock,
                                                   dist=dist, tries=0), 'back out')
        else:
            self._goto('SET_DOWN', where=where, dock=dock, dist=dist, tries=tries, spot=spot)

    def _no_dock(self, why):
        """No dock for this box: the fallback company's dock (fallback_dock), once;
        else (or when that fails too) the drop zone / free area."""
        box, fb = self.box, self.s.fallback_dock
        if fb and fb in self.world.docks and self._fallback_for != box.id:
            self._fallback_for = box.id
            self._event(f'{box.id}: {why}: taking it to the {fb} dock instead')
            self._goto('DELIVER_GO', dock=fb)
            return
        self._goto('FLOOR_GO', why=why)

    # ── the free area by the docks (QR fallback, or no dock) ─────────────
    def _enter_FLOOR_GO(self, why=''):
        box = self.box
        spot = self.world.free_spot(self.spec)
        if spot is None:
            self._hold_error(f'{box.id}: no free area near the docks to set the box down',
                             'FLOOR_GO', why=why)
            return
        self.ph['why'] = why
        self._floor_why = why
        centroid = [d.entrance[:2] for d in self.world.docks.values()]
        z = self.world.drop_zone
        if z is not None and z.contains(*spot):
            heading = wrap(z.yaw + math.pi)              # from the arena toward the wall
        elif centroid:
            cx = sum(p[0] for p in centroid) / len(centroid)
            cy = sum(p[1] for p in centroid) / len(centroid)
            heading = math.atan2(spot[1] - cy, spot[0] - cx)
        else:
            heading = 0.0
        d = self.s.robot_front_x + self.s.carry_gap + self.spec.depth / 2
        pose = (spot[0] - d * math.cos(heading), spot[1] - d * math.sin(heading), heading)
        where = 'drop zone' if z is not None and z.contains(*spot) else 'free area'
        self._event(f'{box.id}: {why}: taking it to the {where} ({spot[0]:.2f}, {spot[1]:.2f})')
        self.detail = f'{box.id}: to the {where} ({why})'
        self._nav(pose, self.s.profile_carrying,
                  lambda: self._goto('SET_DOWN', where='floor', spot=spot),
                  lambda r: self._hold_error(f'{box.id}: cannot reach the free area ({r})',
                                             'FLOOR_GO', why=why), 'to the free area')

    def _enter_FLOOR_BACK(self):
        self._await(self.p.drive_straight(-self.s.back_off), self.s.drive_timeout_s,
                    self._floor_next, lambda r: (self._event(r), self._floor_next()), 'back off')

    def _floor_next(self):
        box = self.box
        if self.s.deliver_to == 'drop_zone' and self.world.drop_zone is not None:
            self._box_end('delivered', 'left in the drop zone')
            return
        if box.company is not None:                       # no dock for it: leave it here
            where = 'drop zone' if self.world.drop_zone is not None else 'free area'
            why = getattr(self, '_floor_why', '') or f'no dock for {box.company}'
            self._box_end('no_dock', f'left in the {where} ({why})')
            return
        pose = self.p.slam_pose()
        box.yaw = math.atan2(pose[1] - box.y, pose[0] - box.x)
        self._event(f'{box.id}: on the open floor; circling it to read the QR code')
        self._begin_inspect(on_floor=True)

    # =====================================================================
    # end of a box
    # =====================================================================
    def _box_end(self, status, reason):
        box = self.box
        if box is None:
            self._goto('RESUME_GO')
            return
        if box.status == 'carried':
            # Never forget a box that is still on the forks.
            self._hold_error(f'{box.id}: {reason} while carrying it', 'DELIVER_GO')
            return
        box.status = status
        box.notes.append(reason)
        self._vision()
        self._event(f'{box.id}: {status.upper()} - {reason}')
        if self.log:
            self.log.box(box.record())
        if str(self.s.debug_carry or '').strip():
            self._finish(f'COMPLETE: deliver_only: {box.company} box {status} ({reason})')
            return
        # never drive on to the next box with the forks up (it would hit that box)
        self._forks_down_then(lambda: self._goto('RESUME_GO'), 'after this box')

    def _finish(self, outcome):
        self._vision()
        self.outcome = outcome
        self.done = True
        self.phase = 'COMPLETE'
        self.detail = outcome
        if self.log:
            self.log.progress(min(self.idx, len(self.route)), len(self.route))
            self.log.finish(outcome)
        self._event(outcome)

    # =====================================================================
    # status
    # =====================================================================
    def _event(self, text):
        self.events.append((time.strftime('%H:%M:%S'), text))
        self.p.log('[restock] ' + text)
        if self.log and not text.startswith(('PATROL', 'IDLE')) and '->' not in text:
            self.log.event(text)

    @property
    def state(self):
        if self.done:
            return COMPLETE
        return PHASE_STATE.get(self.phase, BOX_TASK if self.box is not None else self.phase)

    def counts(self):
        out = collections.Counter(b.status for b in self.boxes)
        return dict(out)

    def per_company(self):
        out = {c: 0 for c in self.s.companies}
        for b in self.boxes:
            if b.status == 'delivered' and b.company in out:
                out[b.company] += 1
        return out

    def snapshot(self):
        box = self.box
        return {
            'state': self.state, 'phase': self.phase, 'detail': self.detail,
            'paused': self.paused, 'error': self.error, 'done': self.done,
            'outcome': self.outcome, 'folder': self.folder,
            'route': {'total': len(self.route), 'next': self.idx, 'uncovered': self.uncovered,
                      'coverage': self.route_info.get('coverage'),
                      'length_m': self.route_info.get('length_m')},
            'box': box.record() if box is not None else None,
            'boxes': self.counts(), 'delivered': self.per_company(),
            'docks': sorted(self.world.docks) if self.world else [],
            'events': list(self.events)[-8:],
        }
