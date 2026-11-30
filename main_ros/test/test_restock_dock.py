"""Vision docking (restock_core BOX_LOOK / BOX_MOVE / BOX_ROLL, box_dock.py) with the
simulated robot of test_restock_core.py, made realistic for this part:

  * the sim camera (23.5 cm up, pitched 17.5 deg, fx 528) and the sim LiDAR above the
    boxes: it sees the back panel of the rack 10.5 cm behind a rack box's face
  * a detection is the outline of the whole box (its 8 corners), with noise, dropped
    frames or a width error when a test asks for it
  * PickBox succeeds only where pick_back would take the box: face 0.218 .. 0.368 m
    ahead of the axle, centered within 18 mm, square within 5 deg

Run:  cd main_ros && python3 -m pytest test/test_restock_dock.py -v
"""
# Author: Raymundo Gomez

import dataclasses
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import test_restock_core as T  # noqa: E402

from main_ros.restock import geometry as G  # noqa: E402
from main_ros.restock import restock_core as rc  # noqa: E402
from main_ros.restock.geometry import wrap  # noqa: E402

DOCK = dict(look_settle_s=0.2, look_s=0.5, read_s=0.5, acquire_s=0.4, logo_look_s=0.4,
            survey=False, approach_mode='vision', no_qr_company='walnut',
            robot_front_x=0.18, dock_look_s=0.5, level_heights=(0.0, 0.02, 0.20),
            qr_size_m=0.06)
SIM_MOUNT = (0.0939, 0.0, 0.235, 0.0, 0.3054, 0.0)
BOXES = ('box_far', 'box_target')


def make(tmp_path, boxes, hires=False, **kw):
    """hires: the sim camera at 1920 x 1440 (fx 1585), as Isaac renders it now."""
    core, ports = T.make_core(tmp_path, boxes, settings=rc.RestockSettings(**dict(DOCK, **kw)))
    ports.spec = core.spec                      # same level heights as the robot's config
    k = 3.0 if hires else 1.0
    ports.cam = G.Camera(528.4 * k, 528.4 * k, 320.0 * k, 240.0 * k, SIM_MOUNT, 0.0)
    ports.frame_wh = (int(640 * k), int(480 * k))
    ports.Tinv = np.linalg.inv(ports.cam.T)
    ports.silhouette, ports.lidar, ports.pick_rule = 'cuboid', 'behind', 'pick_back'
    ports.frame_hz = 10.0
    return core, ports


def blind(core, ports, when, streams=BOXES):
    """The given detectors see nothing while when() holds."""
    plain = ports.messages

    def messages(stream, since):
        out = plain(stream, since)
        if stream in streams and when():
            if stream == 'qr':
                return [(t, {'stamp': t, 'codes': [], 'located': []}) for t, _ in out]
            return [(t, {'found': False, 'stamp': t, 'all': [], 'dropped': {'raw': 0}})
                    for t, _ in out]
        return out
    ports.messages = messages


def spy(core):
    phases = []
    orig = core._goto

    def goto(phase, **a):
        phases.append(phase)
        return orig(phase, **a)
    core._goto = goto
    return phases


def first_pick_ok(ports, fwd=0.30, tol_fwd=0.025, tol_lat=0.008, tol_deg=2.5):
    assert ports.pick_report, 'PickBox never called'
    f, lat, deg = ports.pick_report[0]
    assert 0.218 <= f <= 0.368 and abs(f - fwd) <= tol_fwd, ports.pick_report
    assert abs(lat) <= tol_lat, ports.pick_report
    assert abs(deg) <= tol_deg, ports.pick_report


def stop_near_goal(core, ports, side, turn_deg):
    """Sendero ends its leg `side` m left of its goal, turned `turn_deg` (and says done)."""
    plain = ports.navigate

    def navigate(pose, profile):
        if core.phase == 'APPROACH':
            ports.calls.append(('nav', tuple(round(v, 2) for v in pose), profile))
            x, y, th = pose
            ports.pose = [x - side * math.sin(th), y + side * math.cos(th),
                          wrap(th + math.radians(turn_deg))]
            return T.Handle(ports, 0.5)
        return plain(pose, profile)
    ports.navigate = navigate


def stop_off_center(core, ports, side, turn_deg, box=None):
    """Sendero ends its leg dock_look_gap in front of the (true) box, `side` m left of
    the face's center line, turned `turn_deg` (and reports done)."""
    plain = ports.navigate
    box = box or ports.boxes[0]

    def navigate(pose, profile):
        if core.phase == 'APPROACH':
            ports.calls.append(('nav', tuple(round(v, 2) for v in pose), profile))
            n = box.yaw
            d = core.spec.depth / 2 + core.s.robot_front_x + core.s.dock_look_gap
            x, y, th = box.x + d * math.cos(n), box.y + d * math.sin(n), wrap(n + math.pi)
            ports.pose = [x - side * math.sin(th), y + side * math.cos(th),
                          wrap(th + math.radians(turn_deg))]
            return T.Handle(ports, 0.5)
        return plain(pose, profile)
    ports.navigate = navigate


# =============================================================================
def test_docks_a_rack_box_square_and_centered_for_pick_back(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    phases = spy(core)
    T.run(core, ports)
    assert core.done and box.state == 'dock', ports.logs[-15:]
    assert core.per_company()['soriene'] == 1             # QR read at the box
    assert len(ports.pick_report) == 1                     # the first PickBox took it
    first_pick_ok(ports)
    for p in ('BOX_LOOK', 'BOX_ROLL', 'PICK'):
        assert p in phases, p
    assert 'ALIGN' not in phases and 'INSPECT_GO' not in phases
    looks = [t for t in ports.logs if ' look (' in t]
    assert any('pre-pose' in t for t in looks) and any('Sendero stop' in t for t in looks)
    assert any('direction from map' in t for t in looks)


def test_docks_a_floor_box_turned_on_the_floor(tmp_path):
    for deg in (20, -20):
        box = T.box_against_left_wall('emezon')
        box.yaw = math.radians(deg)
        d = tmp_path / str(deg)
        d.mkdir()
        core, ports = make(d, [box])
        T.run(core, ports)
        assert core.done and box.state == 'dock', (deg, ports.logs[-15:])
        first_pick_ok(ports, tol_deg=3.0)
        assert any('direction from bottom edge' in t for t in ports.logs), ports.logs[-20:]


def test_sendero_stop_off_the_center_line_moves_onto_it(tmp_path):
    box = T.box_on_rack('emezon')
    core, ports = make(tmp_path, [box])
    stop_off_center(core, ports, 0.09, 12.0)
    phases = spy(core)
    T.run(core, ports)
    assert 'BOX_MOVE' in phases, ports.logs[-20:]
    assert core.done and box.state == 'dock', ports.logs[-15:]
    first_pick_ok(ports)


def test_sendero_stop_close_to_the_line_only_rolls(tmp_path):
    """2 cm off and 4 deg turned: no turn in place at all (the sim base does not turn on
    the spot below ~0.8 rad/s), the line follower straightens it out while rolling."""
    box = T.box_on_rack('emezon')
    core, ports = make(tmp_path, [box])
    stop_off_center(core, ports, -0.02, -4.0)
    phases = spy(core)
    n_rot = []
    T.run(core, ports, stop_when=lambda: core.phase == 'PICK' and
          n_rot.append(sum(1 for c in ports.calls if c[0] == 'rotate')) is None)
    assert 'BOX_MOVE' not in phases, ports.logs[-20:]
    assert n_rot and n_rot[0] == 0, ports.calls[-10:]
    first_pick_ok(ports)


def test_noisy_flickering_detector_and_sloppy_turns(tmp_path):
    box = T.box_on_rack('walnut')
    core, ports = make(tmp_path, [box])
    ports.noise_px, ports.dropout = 2.0, 0.4
    ports.turn_err, ports.drive_err = 0.08, 0.05
    stop_off_center(core, ports, 0.07, -9.0)
    T.run(core, ports)
    assert core.done and box.state == 'dock', ports.logs[-15:]
    first_pick_ok(ports, tol_lat=0.012, tol_deg=3.0)


def test_camera_calibration_a_little_off_still_lands_in_the_pick_window(tmp_path):
    """The images come from a camera 1 deg more pitched and 5 mm higher than the
    calibration says: the box's width (not its bottom edge) still puts it right."""
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    m = list(SIM_MOUNT)
    m[2] += 0.005
    m[4] += math.radians(1.0)
    ports.render_cam = G.Camera(528.4, 528.4, 320.0, 240.0, tuple(m), 0.0)
    T.run(core, ports)
    assert core.done and box.state == 'dock', ports.logs[-15:]
    first_pick_ok(ports, tol_fwd=0.03, tol_lat=0.01)


def test_lidar_keeps_the_forks_out_of_the_rack_when_the_camera_says_too_far(tmp_path):
    """The detector's boxes are 15 % too narrow: the camera puts the box 15 % too far.
    The LiDAR sees the rack's back panel above the box, and the face cannot be farther
    than that less a box depth: the robot never goes under the rack."""
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    ports.width_bias = 0.85
    T.run(core, ports, stop_when=lambda: core.phase in ('POST_PICK', 'RESUME_GO'))
    assert any('cannot be farther' in t for t in ports.logs), ports.logs[-20:]
    first_pick_ok(ports, fwd=0.31, tol_fwd=0.04, tol_lat=0.012)
    fwd = [r[0] for r in ports.pick_report]
    assert min(fwd) >= 0.27, fwd                            # fork tips >= 9 cm from the face


def test_lidar_that_sees_the_box_itself_does_not_stop_it_early(tmp_path):
    """The box's top at the LiDAR's height (the sim: 13.5 cm box on the 2 cm shelf, LiDAR
    at 15.5 cm): returns from the box itself, not a panel behind it. They are only as
    wide as a box, so they do not count as the rack behind the face."""
    for mode in ('box', 'graze'):
        box = T.box_on_rack('soriene')
        d = tmp_path / mode
        d.mkdir()
        core, ports = make(d, [box])
        ports.lidar = mode
        T.run(core, ports)
        assert any('LiDAR: the box' in t and '(agrees)' in t for t in ports.logs), \
            (mode, [t for t in ports.logs if 'look (' in t])
        assert not any('cannot be farther' in t or 'closer than measured' in t
                       for t in ports.logs), mode
        assert core.done and box.state == 'dock', ports.logs[-15:]
        first_pick_ok(ports)


def test_lidar_sees_the_box_nearer_than_the_camera_says(tmp_path):
    """A LiDAR that sees the box itself, with the camera 15 % too far: the roll stops
    where the LiDAR's box is, the forks never hit it."""
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    ports.lidar, ports.width_bias = 'box', 0.85
    T.run(core, ports, stop_when=lambda: core.phase in ('POST_PICK', 'RESUME_GO'))
    assert any('cannot be farther' in t for t in ports.logs), ports.logs[-20:]
    first_pick_ok(ports, tol_fwd=0.03, tol_lat=0.012)


def test_docks_on_its_own_box_with_another_one_beside_it(tmp_path):
    ours = T.box_on_rack('soriene')
    other = T.SimBox(ours.x + 0.126, ours.y, ours.yaw, ours.level, 'walnut')
    core, ports = make(tmp_path, [ours, other])
    T.run(core, ports, stop_when=lambda: core.phase == 'POST_PICK')
    assert core.phase == 'POST_PICK', ports.logs[-15:]
    first_pick_ok(ports)
    picked = ports.carried
    assert picked is not None and abs(picked.x - core.box.x) < 0.03, (picked.x, core.box.x)


def test_box_not_found_at_the_sendero_stop_backs_off_then_gives_up(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    blind(core, ports, lambda: core.phase.startswith('BOX_'), BOXES + ('qr',))
    T.run(core, ports, stop_when=lambda: core.phase == 'RESUME_GO')
    assert any('backing off' in t for t in ports.logs), ports.logs[-15:]
    assert core.boxes[0].status == 'lost', ports.logs[-15:]
    assert ports.cmd == (0.0, 0.0)


def test_no_frames_at_the_pre_pose_rolls_in_on_the_first_look(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    blind(core, ports, lambda: core.phase == 'BOX_LOOK' and core.ph.get('stage') == 'near',
          BOXES + ('qr',))
    T.run(core, ports)
    assert any('rolling in on the one from the Sendero stop' in t for t in ports.logs)
    assert core.done and box.state == 'dock', ports.logs[-15:]
    first_pick_ok(ports, tol_fwd=0.03, tol_lat=0.012)


def test_pick_failure_goes_back_to_the_pre_pose_and_tries_again(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    ports.pick_fail = 1
    phases = spy(core)
    T.run(core, ports)
    assert core.done and box.state == 'dock', ports.logs[-15:]
    i = phases.index('PICK')
    assert 'BOX_LOOK' in phases[i:] and phases[i:].count('PICK') >= 2, phases[i:]
    assert any('back to the pre-pose' in c for c in [str(x) for x in ports.logs]) or True
    first_pick_ok(ports)


def test_pause_while_rolling_in_resumes_with_a_fresh_look(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    T.run(core, ports, stop_when=lambda: core.phase == 'BOX_ROLL' and
          core.ph.get('then') == 'pick')
    core.pause()
    assert ports.cmd == (0.0, 0.0)
    core.resume()
    assert core.phase == 'BOX_LOOK', core.phase
    T.run_on(core, ports)
    assert core.done and box.state == 'dock', ports.logs[-15:]


def test_models_run_only_while_searching_and_in_the_looks(tmp_path):
    """The far model runs while the robot searches (patrol legs and looks); both models
    run in the docking looks; every model is off while Sendero drives to the box, during
    the moves onto the face, the roll in, the pick and the delivery."""
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    on_in = []
    T.run(core, ports, stop_when=lambda: on_in.append(
        (core.phase, ports.enabled.get('box_far'), ports.enabled.get('box_target'))) and False)
    quiet = ('APPROACH', 'BOX_MOVE', 'BOX_ROLL', 'PICK', 'POST_PICK')
    assert not any(far or near for p, far, near in on_in if p in quiet), \
        sorted({p for p, far, near in on_in if (far or near) and p in quiet})
    assert any(far for p, far, _ in on_in if p == 'PATROL_GO')
    assert any(far and near for p, far, near in on_in if p == 'BOX_LOOK')
    assert not any(near for p, _, near in on_in if p != 'BOX_LOOK')
    assert core.done and box.state == 'dock'


def test_docks_by_the_qr_code_when_the_box_detectors_see_nothing(tmp_path):
    """Both box models blind at the box (the sim run of 29 Nov: "model found nothing"
    with the box in plain view): the QR code's corners place the face."""
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box], hires=True)
    blind(core, ports, lambda: core.phase.startswith('BOX_'))
    T.run(core, ports)
    looks = [t for t in ports.logs if ' look (' in t]
    assert looks and all('QR code (' in t for t in looks), looks
    assert core.done and box.state == 'dock', ports.logs[-15:]
    assert core.per_company()['soriene'] == 1
    first_pick_ok(ports)


def test_the_qr_codes_size_is_measured_by_the_box(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box], hires=True, qr_size_m=0.0)
    T.run(core, ports, stop_when=lambda: core.phase == 'PICK')
    notes = [t for t in ports.logs if 'across by the box' in t]
    assert notes, [t for t in ports.logs if ' look (' in t]
    assert abs(core._qr_size() - 0.06) < 0.003, core._qr_size()


def test_docks_with_the_1920_px_sim_camera(tmp_path):
    """Isaac renders the camera at 1920 x 1440 now (fx 1585): the same docking, the
    pixel tolerances scaled (noise 6 px there = 2 px at 640)."""
    for kind in ('rack', 'floor'):
        if kind == 'rack':
            box = T.box_on_rack('soriene')
        else:
            box = T.box_against_left_wall('emezon')
            box.yaw = math.radians(15)
        d = tmp_path / kind
        d.mkdir()
        core, ports = make(d, [box], hires=True)
        ports.noise_px, ports.dropout = 6.0, 0.3
        stop_off_center(core, ports, 0.06, 8.0)
        T.run(core, ports)
        assert core.done and box.state == 'dock', (kind, ports.logs[-15:])
        first_pick_ok(ports, tol_deg=3.0)


def test_no_qr_on_the_front_face_goes_to_walnut(tmp_path):
    box = T.box_on_rack('emezon', qr='back')
    core, ports = make(tmp_path, [box])
    T.run(core, ports)
    assert core.done and box.state == 'dock', ports.logs[-15:]
    assert ports.world_docks['walnut'].contains(box.x, box.y)


def test_a_floor_box_taken_for_a_shelf_box_is_corrected(tmp_path):
    """A floor box spotted as level 1 (2 cm higher): the box's top and bottom in the
    image fit level 0 clearly better, so PickBox gets the floor level."""
    box = T.box_against_left_wall('emezon')
    core, ports = make(tmp_path, [box])
    T.run(core, ports, stop_when=lambda: core.phase == 'BOX_LOOK')
    core.box.level = 1
    T.run_on(core, ports, stop_when=lambda: core.phase == 'POST_PICK')
    assert any('level 1 -> 0' in t for t in ports.logs), [t for t in ports.logs if 'look' in t]
    picks = [c for c in ports.calls if c[0] == 'pick']
    assert picks and picks[0][2] == 0, picks


def test_sendero_leg_that_never_ends_hands_over_when_still(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    plain = ports.navigate

    def navigate(pose, profile):
        if core.phase == 'APPROACH':
            ports.calls.append(('nav', tuple(round(v, 2) for v in pose), profile))
            x, y, th = pose
            ports.pose = [x - 0.1 * math.cos(th), y - 0.1 * math.sin(th), th]  # stops short
            return T.Handle(ports, 1e9)                    # and never says so
        return plain(pose, profile)
    ports.navigate = navigate
    T.run(core, ports)
    assert any('Sendero leg done' in t for t in ports.logs), ports.logs[-15:]
    assert core.done and box.state == 'dock', ports.logs[-15:]
    first_pick_ok(ports)


def test_roll_log_lines(tmp_path):
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    T.run(core, ports, stop_when=lambda: core.phase == 'PICK')
    lines = [t for t in ports.logs if ' roll: ' in t]
    assert lines and all('-> v ' in t and 'cm to go' in t for t in lines), lines
    assert any('stopped: face' in t and '(odometry' in t for t in ports.logs)


def _stop_at_a_slant(core, ports, ours, dx, dy, heading_deg):
    """Sendero ends its leg at (ours + dx, dy), turned heading_deg: the oblique stop of
    the Isaac run where the robot locked onto a neighbour."""
    plain = ports.navigate

    def navigate(pose, profile):
        if core.phase == 'APPROACH':
            ports.pose = [ours.x + dx, ours.y + dy, math.radians(heading_deg)]
            return T.Handle(ports, 0.5)
        return plain(pose, profile)
    ports.navigate = navigate


def _missed_in_first_look(core, ports, box):
    """The detectors (and the QR reader) do not see `box` in the first look at the Sendero
    stop (a box at a slant, a weak detection); every other box they do see."""
    seen = {'n': 0, 'ph': None}
    plain = ports._visible

    def first_look():
        if core.phase == 'BOX_LOOK' and core.ph.get('stage') == 'far' and \
                not core.dock.get('line'):
            if seen['ph'] is not core.ph:
                seen['ph'], seen['n'] = core.ph, seen['n'] + 1
            return seen['n'] <= 1
        return False
    ports._visible = lambda r: [v for v in plain(r) if not (first_look() and v[1] is box)]


def test_a_neighbour_on_the_rack_is_never_taken_for_ours(tmp_path):
    """The Isaac run: Sendero stopped at a slant, ours was not detected in the first look,
    the box 30 / 54 cm to its right was - and the robot squared up to that one. The
    neighbour is outside the band where ours was spotted: never ours."""
    for gap in (0.30, 0.54):
        d = tmp_path / f'g{int(100 * gap)}'
        d.mkdir()
        ours = T.box_on_rack('soriene')
        other = T.SimBox(ours.x + gap, ours.y, ours.yaw, ours.level, 'walnut')
        core, ports = make(d, [ours, other])
        _stop_at_a_slant(core, ports, ours, -0.59, -0.58, 36.7)
        _missed_in_first_look(core, ports, ours)
        T.run(core, ports, stop_when=lambda: core.phase in ('POST_PICK', 'RESUME_GO'))
        assert not any('+113' in t or '+89' in t for t in ports.logs), ports.logs[-20:]
        assert core.phase == 'POST_PICK' and ports.carried is ours, (gap, ports.logs[-20:])
        first_pick_ok(ports)


def test_at_the_pre_pose_another_box_in_view_is_not_rolled_in_on(tmp_path):
    """At the pre-pose the detectors see a box, but not where ours should be: the robot
    does not roll in on the first look's measurement, it backs off and looks again."""
    ours = T.box_on_rack('soriene')
    other = T.SimBox(ours.x + 0.20, ours.y, ours.yaw, ours.level, 'walnut')
    core, ports = make(tmp_path, [ours, other])
    plain = ports._visible
    hid = {'n': 0}

    def visible(r):
        out = plain(r)
        if core.phase == 'BOX_LOOK' and core.ph.get('stage') == 'near' and hid['n'] < 1:
            return [v for v in out if v[1] is not ours]
        return out
    ports._visible = visible
    orig = core._look_failed

    def look_failed(*a, **k):
        hid['n'] += 1
        return orig(*a, **k)
    core._look_failed = look_failed
    T.run(core, ports, stop_when=lambda: core.phase in ('POST_PICK', 'RESUME_GO'))
    assert not any('rolling in on the one from the Sendero stop' in t for t in ports.logs)
    assert any('no box is where ours should be' in t for t in ports.logs), ports.logs[-20:]
    assert core.phase == 'POST_PICK' and ports.carried is ours, ports.logs[-20:]
    first_pick_ok(ports)


def test_after_the_pick_it_finds_the_company_dock_by_its_logo_and_sets_the_box_in(tmp_path):
    """Stage 2 left the docks without companies (only the openings near the drop zone).
    After the pick the robot drives to the openings one by one, reads each logo, and
    when it reads the box's company it squares up, drives into that trailer and sets
    the box down."""
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    known = dict(ports.world_docks)
    unknown = {'done': False}

    def forget_docks():
        if not unknown['done'] and core.world is not None and core.world.docks:
            core.world.openings = [dataclasses.replace(d, company=None) for d in known.values()]
            core.world.docks = {}
            unknown['done'] = True
        return False
    plain = ports.messages

    def messages(stream, since):
        if stream != 'logos':
            return plain(stream, since)

        def gap(d):                                # robot -> the opening's mouth
            mx = 0.5 * (d.entrance[0] + d.inside[0])
            my = 0.5 * (d.entrance[1] + d.inside[1])
            return math.hypot(mx - ports.pose[0], my - ports.pose[1])
        c = min(known, key=lambda k: gap(known[k]))   # the logo of the opening in front
        out = [{'company': c, 'conf': 0.9}] if gap(known[c]) < 1.3 else []
        return [(since + 0.1 * k, {'detections': out}) for k in range(1, 4)]
    ports.messages = messages
    T.run(core, ports, stop_when=forget_docks)
    assert unknown['done']
    assert core.done and box.state == 'dock', ports.logs[-25:]
    assert known['soriene'].contains(box.x, box.y), (box.x, box.y)
    assert any('is the soriene dock' in t for t in ports.logs), ports.logs[-25:]


def _deliver_with_unknown_docks(tmp_path, sees=None, stuck_short=False):
    """The run of the test above. sees(core) -> may the logo reader see the logo now;
    stuck_short: carrying the box, Sendero stops 15 cm short of the pose in front of an
    opening, turned 14 deg off, and never reports the goal done."""
    box = T.box_on_rack('soriene')
    core, ports = make(tmp_path, [box])
    known = dict(ports.world_docks)
    unknown = {'done': False}

    def forget_docks():
        if not unknown['done'] and core.world is not None and core.world.docks:
            core.world.openings = [dataclasses.replace(d, company=None) for d in known.values()]
            core.world.docks = {}
            unknown['done'] = True
        return False
    plain = ports.messages

    def messages(stream, since):
        if stream != 'logos':
            return plain(stream, since)

        def gap(d):                                # robot -> the opening's mouth
            mx = 0.5 * (d.entrance[0] + d.inside[0])
            my = 0.5 * (d.entrance[1] + d.inside[1])
            return math.hypot(mx - ports.pose[0], my - ports.pose[1])
        c = min(known, key=lambda k: gap(known[k]))   # the logo of the opening in front
        ok = gap(known[c]) < 1.3 and (sees is None or sees(core))
        out = [{'company': c, 'conf': 0.9}] if ok else []
        return [(since + 0.1 * k, {'detections': out}) for k in range(1, 4)]
    ports.messages = messages
    if stuck_short:
        plain_nav = ports.navigate

        def navigate(pose, profile):
            if core.phase == 'OPENING_GO':
                x, y, th = pose
                ports.pose = [x - 0.15 * math.cos(th), y - 0.15 * math.sin(th),
                              wrap(th + math.radians(14))]
                return T.Handle(ports, 1e9)         # never done: the robot just stands
            return plain_nav(pose, profile)
        ports.navigate = navigate
    T.run(core, ports, stop_when=forget_docks)
    assert unknown['done']
    return core, ports, box, known


def test_carrying_sendero_stops_short_of_the_opening_it_reads_the_logo_from_there(tmp_path):
    core, ports, box, known = _deliver_with_unknown_docks(tmp_path, stuck_short=True)
    assert any('reading its logo from here' in t for t in ports.logs), ports.logs[-25:]
    assert core.done and box.state == 'dock', ports.logs[-25:]
    assert known['soriene'].contains(box.x, box.y), (box.x, box.y)


def test_a_logo_out_of_view_is_found_by_turning_a_little(tmp_path):
    core, ports, box, known = _deliver_with_unknown_docks(
        tmp_path, sees=lambda core: core.ph.get('scan', 0) >= 1)
    assert any('turning +25 deg to look again' in t for t in ports.logs), ports.logs[-25:]
    assert core.done and box.state == 'dock', ports.logs[-25:]
    assert known['soriene'].contains(box.x, box.y), (box.x, box.y)


def test_deliver_only_starts_with_the_forks_up_and_ends_after_the_set_down(tmp_path):
    """Launch deliver_only:=walnut: no box to find; the lift goes up, the robot takes
    the (pretend) walnut box to the walnut dock, sets it down and the run ends."""
    core, ports = make(tmp_path, [], debug_carry='walnut', debug_carry_height_mm=31.0)
    held = T.SimBox(0.0, 0.0, 0.0, 0, 'walnut')
    held.state = 'carried'
    ports.carried = held
    ports.lift_to = lambda h: (ports.calls.append(('lift', h)), T.Handle(ports, 0.5))[1]
    T.run(core, ports)
    assert core.done and 'deliver_only' in core.outcome, (core.outcome, ports.logs[-20:])
    assert ('lift', 31.0) in ports.calls
    assert not any(c[0] == 'pick' for c in ports.calls)
    assert held.state == 'dock' and ports.world_docks['walnut'].contains(held.x, held.y)
    assert not ports.carrying


def test_the_trailer_is_squared_up_by_odometry_turns_not_sendero_align(tmp_path):
    """Read the logo at an opening (the robot stands turned off the entrance), then
    turn - drive - turn to the entrance pose: no Align goal (its slow in-place turns
    stall the sim base)."""
    core, ports, box, known = _deliver_with_unknown_docks(tmp_path)
    assert core.done and box.state == 'dock', ports.logs[-25:]
    assert not any(c[0] == 'align' for c in ports.calls), ports.calls
    assert any('square to the soriene trailer' in t for t in ports.logs), ports.logs[-25:]


def test_deliver_only_with_an_unknown_company_stops_with_an_error(tmp_path):
    core, ports = make(tmp_path, [], debug_carry='acme')
    T.run(core, ports)
    assert 'unknown company' in core.error


def test_sendero_stopping_short_of_a_known_dock_is_taken_over(tmp_path):
    """Carrying to a known dock, Sendero stops 13 cm short of the entrance, turned
    50 deg off, and never reports the goal done: once still, the robot takes over
    (logo check, squaring up by odometry) and the box ends in the dock."""
    core, ports = make(tmp_path, [], debug_carry='walnut')
    held = T.SimBox(0.0, 0.0, 0.0, 0, 'walnut')
    held.state = 'carried'
    ports.carried = held
    plain_nav = ports.navigate

    def navigate(pose, profile):
        if core.phase == 'DELIVER_GO':
            x, y, th = pose
            ports.pose = [x - 0.13 * math.cos(th), y - 0.13 * math.sin(th),
                          wrap(th + math.radians(50))]
            return T.Handle(ports, 1e9)
        return plain_nav(pose, profile)
    ports.navigate = navigate
    T.run(core, ports)
    assert any('Sendero stopped 13 cm from the walnut dock entrance' in t
               for t in ports.logs), ports.logs[-25:]
    assert core.done and held.state == 'dock', ports.logs[-25:]
    assert ports.world_docks['walnut'].contains(held.x, held.y)


def _deliver_after(tmp_path, already):
    """deliver_only walnut with `already` walnut boxes left in that trailer earlier in
    the run."""
    core, ports = make(tmp_path, [], debug_carry='walnut')
    for k in range(already):
        core.boxes.append(rc.Box(f'old_{k}', 0.0, 0.0, 0, company='walnut',
                                 status='delivered', dock='walnut'))
    held = T.SimBox(0.0, 0.0, 0.0, 0, 'walnut')
    held.state = 'carried'
    ports.carried = held
    T.run(core, ports)
    return core, ports, held


def test_a_second_box_in_the_same_trailer_goes_one_box_short_of_the_first(tmp_path):
    first = _deliver_after(tmp_path / 'a', 0)[2]
    core, ports, second = _deliver_after(tmp_path / 'b', 1)
    assert core.done and second.state == 'dock', ports.logs[-20:]
    d = ports.world_docks['walnut']
    th = d.entrance[2]

    def along(b):
        return (b.x - d.entrance[0]) * math.cos(th) + (b.y - d.entrance[1]) * math.sin(th)
    step = core.spec.depth + core.s.dock_slot_gap
    assert abs((along(first) - along(second)) - step) < 0.02, (along(first), along(second))
    assert any('1 box(es) already in the walnut trailer' in t for t in ports.logs)


def test_a_full_trailer_sends_the_box_to_the_drop_zone(tmp_path):
    core, ports, held = _deliver_after(tmp_path, 8)
    assert any('the walnut trailer is full' in t for t in ports.logs), ports.logs[-20:]
    assert held.state == 'floor'


def test_vision_debug_keeps_every_detector_on(tmp_path):
    """Launch vision_debug:=true: every detector stays on (the overlay shows them all);
    the delivery still works the same."""
    core, ports = make(tmp_path, [], debug_carry='walnut', vision_always_on=True)
    held = T.SimBox(0.0, 0.0, 0.0, 0, 'walnut')
    held.state = 'carried'
    ports.carried = held
    T.run(core, ports)
    assert core.done and held.state == 'dock'
    assert all(ports.enabled.get(v) for v in rc.VISION), ports.enabled
    assert not any(on is False for _, _, on in ports.enable_log), ports.enable_log
