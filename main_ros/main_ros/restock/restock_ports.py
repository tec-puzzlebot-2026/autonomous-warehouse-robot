"""
restock_ports.py — the ROS 2 side of the restocking state machine
==================================================================
RestockPorts gives restock_core.RestockCore everything it uses, on top of the
Program Manager's node (no extra node, no extra thread):

  motion      Sendero actions (/navigate_to_pose, /align), short odometry drives and
              turns of our own (/wheel/odom in, cmd_vel out: closing in on a box,
              into a trailer, the start-up search)
  forklift    /forklift/pick_box and /forklift/set_down_box (warehouse_msgs); the lift
              height straight (/forklift/target_height_mm, current_height_mm: deliver_only)
  poses       /slam/pose (Planisferio), /ekf/pose and /ekf/status (Chris's EKF),
              /slam/set_pose (seed), /ekf/relocalize
  perception  the JSON topics of box_far, box_target, qr_reader, logo_detector and the
              landmark mapper; each detector is switched with its ~/enable topic
  LiDAR       the raw scan (box face fit, open direction for the start-up search)
  carrying    /restock/carrying (scan filter mask)

Every topic name is a setting (config/restock.yaml, section ports).
"""
# Author: Raymundo Gomez

import collections
import json
import math
import time

import numpy as np
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.qos import (QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import CameraInfo, LaserScan
from std_msgs.msg import Bool, Empty, Float64, String

from main_ros.restock import geometry as G
from main_ros.restock.break_away import BreakAway
from main_ros.restock.landmark_mapper_node import load_mount, yaw_of

DEFAULT_TOPICS = {
    'navigate_action': '/navigate_to_pose',
    'align_action': '/align',
    'pick_action': '/forklift/pick_box',
    'set_down_action': '/forklift/set_down_box',
    'lift_goal': '/forklift/target_height_mm',
    'lift_height': '/forklift/current_height_mm',
    'slam_pose': '/slam/pose',
    'slam_set_pose': '/slam/set_pose',
    'ekf_pose': '/ekf/pose',
    'ekf_status': '/ekf/status',
    'ekf_relocalize': '/ekf/relocalize',
    'odom': '/wheel/odom',
    'scan': '/laser_scan',
    'camera_info': '/camera/camera_info',
    'carrying': '/restock/carrying',
    'landmarks': '/landmark_mapper/landmarks',
    'cmd_vel': '/cmd_vel',
    'route_markers': '/restock/route_markers',   # the planned tour / route (Foxglove, RViz)
    'zone_markers': '/restock/zones',            # the ArUco zones of the mission (drop zone)
    # stream: (output topic, enable topic)
    'box_far': ['/box_far/target', '/box_far/enable'],
    'box_target': ['/box_target/target', '/box_target/enable'],
    'qr': ['/qr_reader/codes', '/qr_reader/enable'],
    'logos': ['/logo_detector/detections', '/logo_detector/enable'],
}
STREAMS = ('box_far', 'box_target', 'qr', 'logos')
SUCCEEDED = 4                                   # action_msgs/GoalStatus.STATUS_SUCCEEDED


def _yaw_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def _pose_stamped(node, pose, frame='map'):
    ps = PoseStamped()
    ps.header.frame_id = frame
    ps.header.stamp = node.get_clock().now().to_msg()
    ps.pose.position.x, ps.pose.position.y = float(pose[0]), float(pose[1])
    q = _yaw_quat(float(pose[2]))
    (ps.pose.orientation.x, ps.pose.orientation.y,
     ps.pose.orientation.z, ps.pose.orientation.w) = q
    return ps


class _Done:
    """An already finished handle."""

    def __init__(self, ok, msg=''):
        self._r = (ok, msg)

    def done(self):
        return True

    def result(self):
        return self._r

    def cancel(self):
        pass


class _LiftHandle:
    """Done when the measured lift height is within tol_mm of the goal. The goal is sent
    again until then (a new publisher may miss its first message), and the publisher is
    removed when done: pick_back refuses to run while anyone else can drive the lift."""

    def __init__(self, ports, goal_mm, tol_mm):
        self.p, self.goal, self.tol = ports, goal_mm, tol_mm
        self._canceled = self._closed = False

    def _close(self):
        if not self._closed:
            self._closed = True
            self.p._drop_lift_pub()

    def done(self):
        h = self.p.lift_height
        reached = h is not None and abs(h - self.goal) <= self.tol
        if self._canceled or reached:
            self._close()
            return True
        self.p._send_lift(self.goal)
        return False

    def result(self):
        return (False, 'canceled') if self._canceled else (True, '')

    def cancel(self):
        self._canceled = True
        self._close()


class _ActionHandle:
    """send_goal_async -> done() / result() -> (ok, msg) / cancel()."""

    def __init__(self, client, goal, judge, feedback=None):
        self.judge = judge
        self.goal_handle = None
        self.result_future = None
        self._final = None
        self._cancel = False
        self.goal_future = client.send_goal_async(goal, feedback_callback=feedback)
        self.goal_future.add_done_callback(self._on_goal)

    def _on_goal(self, fut):
        try:
            gh = fut.result()
        except Exception as exc:                # noqa: BLE001
            self._final = (False, f'goal not sent: {exc}')
            return
        if gh is None or not gh.accepted:
            self._final = (False, 'goal rejected')
            return
        self.goal_handle = gh
        if self._cancel:
            gh.cancel_goal_async()
        self.result_future = gh.get_result_async()
        self.result_future.add_done_callback(self._on_result)

    def _on_result(self, fut):
        try:
            res = fut.result()
            self._final = self.judge(res.status, res.result)
        except Exception as exc:                # noqa: BLE001
            self._final = (False, f'no result: {exc}')

    def done(self):
        return self._final is not None

    def result(self):
        return self._final or (False, 'not finished')

    def cancel(self):
        self._cancel = True
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()


class _MotionJob:
    """A straight drive or an in-place turn by odometry (driven by the 20 Hz timer)."""

    def __init__(self, kind, amount, start, speed, centered=False, line=None):
        self.kind, self.amount, self.start = kind, float(amount), start
        self.speed, self.centered = speed, centered
        self._final = None
        self.turned = 0.0
        self.last_yaw = start[2]
        # line: (x, y, heading) on the map to drive along (a trailer's center line). The
        # job first waits for the base to stand still and a Planisferio pose taken after
        # that, then carries the line into the odometry frame once (`odom_line`) and
        # follows it there: no heading the last turn's overshoot left behind, no lag.
        self.line, self.odom_line = line, None
        self.still_since, self.prev, self.wait_from = None, None, None
        self.aligned = line is None       # turned onto the correcting heading first

    def done(self):
        return self._final is not None

    def result(self):
        return self._final or (False, 'not finished')

    def cancel(self):
        if self._final is None:
            self._final = (False, 'canceled')


class RestockPorts:
    """Ports of RestockCore on the Program Manager's node."""

    def __init__(self, node, cfg, log, mission_folder, slam_status, clock=None):
        """
        node: the Program Manager node. cfg: config/restock.yaml (dict).
        log: function(text). mission_folder: function() -> folder path.
        slam_status: function() -> dict of Planisferio's /slam/status.
        clock: function() -> seconds; every time of restocking and the map tour (dwell,
        looks, timeouts, sighting ages). The simulation time in the sim, so the timing
        is the robot's even when Isaac runs slower than real time. Default: wall time.
        """
        self.clock = clock or time.monotonic
        from rclpy.action import ActionClient
        self.node = node
        self.cfg = cfg
        self.log = log
        self._folder = mission_folder
        self._slam_status = slam_status
        pc = dict(cfg.get('ports', {}) or {})
        self.topics = dict(DEFAULT_TOPICS)
        self.topics.update(pc.get('topics', {}) or {})
        mc = pc.get('motion', {}) or {}
        self.drive_speed = float(mc.get('drive_speed', 0.06))
        # backing up (out of a trailer, after a pick): its own speed and floor, a bit
        # faster on the real robot so a wheel catching on the trailer does not stall it
        self.reverse_speed = float(mc.get('reverse_speed', self.drive_speed))
        self.turn_speed = float(mc.get('turn_speed', 0.5))
        # Turning in place needs a minimum speed to break away (the sim forklift does
        # not turn at all at 0.4 rad/s). It starts at turn_min_speed and rises by
        # turn_min_step whenever a commanded turn does not move the heading for 1 s.
        # The same for driving: slower than this does not move the base (sim: ~0.05 m/s).
        self.v_floor = float(mc.get('drive_min_speed', 0.03))
        self.v_floor_rev = float(mc.get('reverse_min_speed', self.v_floor))
        self.break_away = BreakAway(float(mc.get('turn_min_speed', 0.5)),
                                    float(mc.get('turn_min_max', 1.2)),
                                    float(mc.get('turn_min_step', 0.15)), log=log)
        # rad of heading per m off the trailer's middle / center line (LINE_MAX_DEG at most)
        self.center_gain = float(mc.get('center_gain', 6.0))
        self.pose_max_age = float(pc.get('pose_max_age_s', 1.0))
        self.laser_mount = tuple(float(v) for v in pc.get('laser_mount', [0.0, 0.0, 0.0]))
        # The real mount comes from TF (base_link -> the scan's frame, the URDF's
        # laser_joint: the RPLidar on the robot is turned 180 deg); laser_mount is only
        # the fallback while TF has none.
        self._laser_from_tf = False
        self._tf_buffer = None
        try:
            import tf2_ros
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)
        except Exception as exc:                  # noqa: BLE001
            self.log(f'restock: no TF listener ({exc}); LiDAR mount from restock.yaml')
        mount = tuple(float(v) for v in pc.get('camera_mount', [0.10005, 0.0, 0.178, 0.0,
                                                                0.26, -0.0124]))
        base_h = float(pc.get('base_link_height', 0.047))
        aruco_cfg = pc.get('aruco_config', '')
        if aruco_cfg:
            try:
                mount, base_h = load_mount(aruco_cfg)
            except OSError as exc:
                self.log(f'restock: cannot read {aruco_cfg} ({exc}); using the camera_mount '
                         'setting')
        self.mount, self.base_h = mount, base_h
        self.cam = None

        t = self.topics
        self._nav_cls = self._align_cls = self._pick_cls = self._set_down_cls = None
        try:
            from nav2_msgs.action import NavigateToPose
            self._nav_cls = NavigateToPose
            self.nav_client = ActionClient(node, NavigateToPose, t['navigate_action'])
        except ImportError:
            self.nav_client = None
            self.log('restock: nav2_msgs is not installed: no navigation')
        try:
            from sendero_msgs.action import Align
            self._align_cls = Align
            self.align_client = ActionClient(node, Align, t['align_action'])
        except ImportError:
            self.align_client = None
            self.log('restock: sendero_msgs is not installed: alignment uses NavigateToPose')
        try:
            from warehouse_msgs.action import PickBox, SetDownBox
            self._pick_cls, self._set_down_cls = PickBox, SetDownBox
            self.pick_client = ActionClient(node, PickBox, t['pick_action'])
            self.set_down_client = ActionClient(node, SetDownBox, t['set_down_action'])
        except ImportError:
            self.pick_client = self.set_down_client = None
            self.log('restock: warehouse_msgs is not built: no forklift actions')

        latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.cmd_pub = node.create_publisher(Twist, t['cmd_vel'], 10)
        self.carry_pub = node.create_publisher(Bool, t['carrying'], latched)
        self.lift_pub = None              # only while lift_to runs (see _LiftHandle)
        self.lift_height = None
        node.create_subscription(Float64, t['lift_height'], self._on_lift_height, 10)
        self.seed_pub = node.create_publisher(PoseWithCovarianceStamped, t['slam_set_pose'], 10)
        self.reloc_pub = node.create_publisher(Empty, t['ekf_relocalize'], 10)
        self.enable_pubs = {s: node.create_publisher(Bool, t[s][1], 10) for s in STREAMS}
        try:
            from visualization_msgs.msg import Marker, MarkerArray
            self._marker_cls = (Marker, MarkerArray)
            self.route_pub = node.create_publisher(MarkerArray, t['route_markers'], latched)
            self.zone_pub = node.create_publisher(MarkerArray, t['zone_markers'], latched)
        except ImportError:
            self._marker_cls = self.route_pub = self.zone_pub = None

        self.buffers = {s: collections.deque(maxlen=80) for s in STREAMS}
        for s in STREAMS:
            node.create_subscription(String, t[s][0], lambda m, s=s: self._on_stream(s, m), 20)
        self.landmarks_data = None
        node.create_subscription(String, t['landmarks'], self._on_landmarks, 5)
        self.slam = (None, 0.0)
        self.ekf = (None, 0.0)
        self.ekf_state = ('', 0.0)
        node.create_subscription(PoseWithCovarianceStamped, t['slam_pose'],
                                 lambda m: self._on_pose('slam', m), 20)
        node.create_subscription(PoseWithCovarianceStamped, t['ekf_pose'],
                                 lambda m: self._on_pose('ekf', m), 20)
        node.create_subscription(String, t['ekf_status'], self._on_ekf_status, 10)
        self.odom = None
        node.create_subscription(Odometry, t['odom'], self._on_odom, qos_profile_sensor_data)
        # The scan arrives as bytes and is decoded only when the docking asks for it
        # (scan_points, scan_ahead, ...): not ~10 LaserScans a second in this node's
        # one Python thread (the Program Manager) for nothing.
        self._scan_raw = self._scan_msg = self._scan_of = None
        node.create_subscription(LaserScan, t['scan'], self._on_scan_raw,
                                 qos_profile_sensor_data, raw=True)
        node.create_subscription(CameraInfo, t['camera_info'], self._on_info, 5)

        self.want = {s: False for s in STREAMS}
        self.carrying = False
        self.job = None
        self.actions = []                       # active navigation handles
        self.forklift = []                      # active forklift handles
        node.create_timer(0.05, self._motion_tick)
        node.create_timer(1.0, self._republish)

    # =====================================================================
    # subscriptions
    # =====================================================================
    def _on_stream(self, stream, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(data, dict) and not data.get('disabled'):
            self.buffers[stream].append((self.clock(), data))

    def _on_lift_height(self, msg):
        self.lift_height = float(msg.data)

    def _on_landmarks(self, msg):
        try:
            self.landmarks_data = json.loads(msg.data)
        except ValueError:
            pass

    def _on_pose(self, which, msg):
        p = msg.pose.pose
        pose = (p.position.x, p.position.y, yaw_of(p.orientation))
        setattr(self, which, (pose, self.clock()))

    def _on_ekf_status(self, msg):
        self.ekf_state = (msg.data.strip().split()[0] if msg.data.strip() else '',
                          self.clock())

    def _on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))
        self.odom_t = self.clock()

    def _on_scan_raw(self, raw):
        self._scan_raw = raw
        self.scan_t = self.clock()
        if not self._laser_from_tf and self._tf_buffer is not None:
            msg = self.scan                       # decoded until the mount is known
            if msg is not None and msg.header.frame_id:
                self._mount_from_tf(msg.header.frame_id)

    def _on_scan(self, msg):
        """A decoded scan (tests, callers that have one)."""
        self.scan = msg
        self.scan_t = self.clock()

    @property
    def scan(self):
        """The latest LaserScan, decoded once per new scan, or None."""
        raw = getattr(self, '_scan_raw', None)
        if raw is None:
            return None
        if self._scan_of is not raw:
            from rclpy.serialization import deserialize_message
            self._scan_msg = deserialize_message(raw, LaserScan)
            self._scan_of = raw
        return self._scan_msg

    @scan.setter
    def scan(self, msg):
        """A decoded scan (or None) set directly (tests)."""
        self._scan_raw = self._scan_msg = self._scan_of = msg

    def _mount_from_tf(self, frame):
        """laser_mount (x, y, yaw) from TF base_link -> frame, once it is there."""
        try:
            from rclpy.time import Time
            tf = self._tf_buffer.lookup_transform('base_link', frame, Time())
        except Exception:                          # noqa: BLE001 (not published yet)
            return
        t, q = tf.transform.translation, tf.transform.rotation
        self.laser_mount = (float(t.x), float(t.y), yaw_of(q))
        self._laser_from_tf = True
        self.log(f'restock: LiDAR mount from TF base_link -> {frame}: x {t.x:.3f} '
                 f'y {t.y:.3f} yaw {math.degrees(self.laser_mount[2]):.0f} deg')
        self._drop_tf_listener()

    def _drop_tf_listener(self):
        """The mount was the only thing read from TF: stop decoding every /tf message
        (odometry, SLAM: dozens a second) in the Program Manager's one thread."""
        listener, self._tf_listener = getattr(self, '_tf_listener', None), None
        if listener is None:
            return
        try:
            if hasattr(listener, 'unregister'):
                listener.unregister()
            else:
                for name in ('tf_sub', 'tf_static_sub'):
                    sub = getattr(listener, name, None)
                    if sub is not None:
                        self.node.destroy_subscription(sub)
        except Exception as exc:                  # noqa: BLE001
            self.log(f'restock: TF listener not closed ({exc})')

    def _on_info(self, msg):
        if self.cam is None:
            self.cam = G.Camera.from_camera_info(list(msg.k), self.mount, self.base_h, list(msg.p))
            self.log(f'restock: camera fx {self.cam.fx:.1f} fy {self.cam.fy:.1f}')

    def _republish(self):
        """Repeat switches once a second (a node that started late still gets them)."""
        for s in STREAMS:
            self.enable_pubs[s].publish(Bool(data=self.want[s]))
        self.carry_pub.publish(Bool(data=self.carrying))

    # =====================================================================
    # ports: time, log, folder
    # =====================================================================
    def now(self):
        return self.clock()

    def mission_folder(self):
        return self._folder()

    # =====================================================================
    # ports: navigation
    # =====================================================================
    def navigate(self, pose, profile):
        if self.nav_client is None or not self.nav_client.server_is_ready():
            return _Done(False, 'Sendero /navigate_to_pose is not available')
        goal = self._nav_cls.Goal()
        goal.pose = _pose_stamped(self.node, pose)
        goal.behavior_tree = profile or ''
        h = _ActionHandle(self.nav_client, goal, self._judge_nav)
        self.actions.append(h)
        return h

    @staticmethod
    def _judge_nav(status, result):
        if status == SUCCEEDED:
            return True, ''
        msg = getattr(result, 'error_msg', '') or f'status {status}'
        return False, msg

    def align(self, target, standoff, profile):
        """Square up to `target` (x axis pointing out of the face), `standoff` m in front."""
        if self.align_client is None or not self.align_client.server_is_ready():
            goal_pose = G.pose_facing(target[:2], target[2], standoff)
            return self.navigate(goal_pose, profile)
        goal = self._align_cls.Goal()
        goal.target_topic = ''
        goal.target_pose = _pose_stamped(self.node, target)
        goal.robot_pose_in_target.position.x = float(standoff)
        q = _yaw_quat(math.pi)
        (goal.robot_pose_in_target.orientation.x, goal.robot_pose_in_target.orientation.y,
         goal.robot_pose_in_target.orientation.z, goal.robot_pose_in_target.orientation.w) = q
        goal.forward_only = False
        goal.profile = profile or ''
        h = _ActionHandle(self.align_client, goal, self._judge_align)
        self.actions.append(h)
        return h

    @staticmethod
    def _judge_align(status, result):
        if status == SUCCEEDED and int(getattr(result, 'error_code', 0)) == 0:
            return True, ''
        return False, getattr(result, 'error_msg', '') or f'status {status}'

    def send_velocity(self, v, w):
        """One velocity command (the visual servo sends one per tick)."""
        if self.job is not None:
            self.job.cancel()
            self.job = None
        cmd = Twist()
        v = float(v)
        if 1e-6 < abs(v) < self.v_floor:
            v = math.copysign(self.v_floor, v)
        cmd.linear.x, cmd.angular.z = v, self._turn_cmd(v, w)
        self.cmd_pub.publish(cmd)

    def _turn_cmd(self, v, w):
        """Angular speed actually sent (a turn in place gets the break-away speed)."""
        now = self.clock()
        fresh = (self.odom is not None and getattr(self, 'odom_t', None) is not None
                 and now - self.odom_t <= 0.3)
        return self.break_away.command(v, w, self.odom[2] if fresh else None, now)

    def drive_straight(self, distance, centered=False, line=None):
        """Drive `distance` m by odometry. centered: steer to the middle between the side
        walls the LiDAR sees ahead (a trailer). line: (x, y, heading) on the map to follow
        instead of holding the start heading (forward drives only)."""
        return self._start_job('drive', distance, centered,
                               line if (line is not None and distance > 0) else None)

    def rotate(self, angle):
        return self._start_job('turn', angle, False)

    def _start_job(self, kind, amount, centered, line=None):
        if self.odom is None:
            return _Done(False, 'no wheel odometry')
        if self.job is not None:
            self.job.cancel()
        if abs(amount) < 1e-3:
            return _Done(True)
        if kind == 'drive':
            speed = self.reverse_speed if amount < 0 else self.drive_speed
        else:
            speed = self.turn_speed
        self.job = _MotionJob(kind, amount, self.odom, speed, centered, line)
        return self.job

    # line following (drive_straight(line=...)): settle, anchor, follow
    LINE_STILL_S = 0.5          # s the base must stand still before the anchor
    LINE_WAIT_MAX_S = 3.0       # s at most; then it drives holding its heading
    LINE_MAX_DEG = 15.0         # largest heading correction toward the line
    LINE_TURN_DEG = 3.0         # more off the correcting heading at the anchor: turn first

    def _line_target(self, job, x, y):
        """The heading to drive (odometry frame): the line's, turned toward it by
        center_gain per m off it (LINE_MAX_DEG at most); None without a line."""
        if job.odom_line is None:
            return None
        lx, ly, lth = job.odom_line
        off = -(x - lx) * math.sin(lth) + (y - ly) * math.cos(lth)
        lim = math.radians(self.LINE_MAX_DEG)
        return G.wrap(lth - max(-lim, min(lim, self.center_gain * off)))

    def _line_ready(self, job):
        """While the job waits to anchor its line: True once anchored (or given up)."""
        now = self.clock()
        if job.wait_from is None:
            job.wait_from = now
        x, y, th = self.odom
        if job.prev is not None:
            px, py, pth = job.prev
            moving = math.hypot(x - px, y - py) > 0.001 or abs(G.wrap(th - pth)) > 0.004
            job.still_since = None if moving else (job.still_since or now)
        job.prev = (x, y, th)
        pose, t = self.slam
        if (job.still_since is not None and now - job.still_since >= self.LINE_STILL_S
                and pose is not None and t >= job.still_since):
            job.odom_line = self._map_to_odom(job.line, pose, self.odom)
            job.start = (x, y, job.odom_line[2])
            lx, ly, lth = job.line
            off = -(pose[0] - lx) * math.sin(lth) + (pose[1] - ly) * math.cos(lth)
            self.log(f'into the trailer along its center line: {100 * off:+.1f} cm, '
                     f'{math.degrees(G.wrap(pose[2] - lth)):+.1f} deg off it')
            return True
        if now - job.wait_from > self.LINE_WAIT_MAX_S:
            self.log('into the trailer: no settled Planisferio pose, holding the heading')
            job.line = None
            return True
        self.cmd_pub.publish(Twist())
        return False

    @staticmethod
    def _map_to_odom(line, slam, odom):
        """A map-frame pose (x, y, th) in the odometry frame, given where the robot is in
        both (taken while it stands still)."""
        d = G.wrap(odom[2] - slam[2])
        c, s_ = math.cos(d), math.sin(d)
        dx, dy = line[0] - slam[0], line[1] - slam[1]
        return (odom[0] + c * dx - s_ * dy, odom[1] + s_ * dx + c * dy,
                G.wrap(line[2] + d))

    def _motion_tick(self):
        job = self.job
        if job is None:
            return
        if job.done():
            self.job = None
            self.cmd_pub.publish(Twist())
            return
        if job.kind == 'drive' and job.line is not None and job.odom_line is None:
            if not self._line_ready(job):
                return
        x, y, th = self.odom
        cmd = Twist()
        if job.kind == 'drive' and not job.aligned:
            # anchored: first turn in place onto the heading that brings it to the line
            target = self._line_target(job, x, y)
            err = 0.0 if target is None else G.wrap(target - th)
            if abs(err) <= math.radians(1.5) or job.odom_line is None:
                job.aligned = True
                job.start = (x, y, job.start[2])
            elif job.turned == 0.0 and abs(err) <= math.radians(self.LINE_TURN_DEG):
                job.aligned = True
            else:
                job.turned = 1.0                  # once turning, finish the turn
                cmd.angular.z = self._turn_cmd(
                    0.0, math.copysign(min(self.turn_speed, max(0.15, 1.5 * abs(err))), err))
                self.cmd_pub.publish(cmd)
                return
        if job.kind == 'drive':
            sx, sy, sth = job.start
            along = (x - sx) * math.cos(sth) + (y - sy) * math.sin(sth)
            left = job.amount - along
            if abs(left) < 0.004 or (left * job.amount < 0):
                job._final = (True, '')
                self.cmd_pub.publish(Twist())
                self.job = None
                return
            floor = self.v_floor_rev if job.amount < 0 else self.v_floor
            v = math.copysign(min(max(job.speed, floor), max(floor, 1.5 * abs(left))), left)
            target = sth                                      # hold the heading
            off = None                                        # m left of where to be
            if job.centered and job.amount > 0:
                off = self._centering_offset()
            if off is not None:
                lim = math.radians(self.LINE_MAX_DEG)
                target = G.wrap(sth - max(-lim, min(lim, self.center_gain * off)))
            elif job.odom_line is not None:
                target = self._line_target(job, x, y)
            w = 2.0 * G.wrap(target - th)
            cmd.linear.x, cmd.angular.z = v, max(-0.4, min(0.4, w))
        else:
            job.turned += G.wrap(th - job.last_yaw)
            job.last_yaw = th
            left = job.amount - job.turned
            if abs(left) < math.radians(1.5):
                job._final = (True, '')
                self.cmd_pub.publish(Twist())
                self.job = None
                return
            w = math.copysign(min(job.speed, max(0.15, 1.5 * abs(left))), left)
            cmd.angular.z = self._turn_cmd(0.0, w)
        self.cmd_pub.publish(cmd)

    # the trailer's side walls on the LiDAR (base_link): from beside the robot to the
    # mouth ahead; inside |y| > CENTER_MIN_Y (the carried box and the forks are nearer)
    CENTER_X = (-0.10, 0.40)
    CENTER_MIN_Y = 0.08
    CENTER_WIDTH = (0.25, 0.70)     # m between the walls: an opening, not something else

    def _centering_offset(self):
        """How far left [m] of the middle between the walls on both sides the robot is,
        from the nearest wall points beside it and ahead of it; None when both walls
        are not seen (outside the trailer, or the box blocks the view)."""
        pts = self._scan_points()
        if pts is None:
            return None
        band = pts[(pts[:, 0] > self.CENTER_X[0]) & (pts[:, 0] < self.CENTER_X[1])]
        left = band[band[:, 1] > self.CENTER_MIN_Y][:, 1]
        right = -band[band[:, 1] < -self.CENTER_MIN_Y][:, 1]
        if left.size < 3 or right.size < 3:
            return None
        lw, rw = float(np.percentile(left, 10)), float(np.percentile(right, 10))
        if not self.CENTER_WIDTH[0] <= lw + rw <= self.CENTER_WIDTH[1]:
            return None
        return 0.5 * (rw - lw)

    def cancel_motion(self):
        for h in self.actions:
            if not h.done():
                h.cancel()
        self.actions = [h for h in self.actions if not h.done()]
        if self.job is not None:
            self.job.cancel()
            self.job = None
        for _ in range(3):
            self.cmd_pub.publish(Twist())

    def clear_costmaps(self):
        pub = getattr(self.node, 'nav_pub', None)
        if pub is not None:
            pub.publish(String(data='CLEAR_COSTMAPS'))

    # =====================================================================
    # ports: forklift
    # =====================================================================
    def pick(self, box_id, level, face_pose, gap):
        if self.pick_client is None or not self.pick_client.server_is_ready():
            return _Done(False, 'forklift /forklift/pick_box is not available')
        goal = self._pick_cls.Goal()
        goal.box_id = str(box_id)
        goal.level = int(level)
        # The action wants the face pose with x pointing INTO the box.
        goal.face_pose = _pose_stamped(self.node, (face_pose[0], face_pose[1],
                                                   G.wrap(face_pose[2] + math.pi)))
        goal.distance = float(gap)
        h = _ActionHandle(self.pick_client, goal, self._judge_forklift,
                          feedback=lambda fb: self.log(f'forklift: {fb.feedback.phase}'))
        self.forklift.append(h)
        return h

    def set_down(self, box_id, where):
        if self.set_down_client is None or not self.set_down_client.server_is_ready():
            return _Done(False, 'forklift /forklift/set_down_box is not available')
        goal = self._set_down_cls.Goal()
        goal.box_id = str(box_id)
        goal.where = str(where)
        h = _ActionHandle(self.set_down_client, goal, self._judge_forklift,
                          feedback=lambda fb: self.log(f'forklift: {fb.feedback.phase}'))
        self.forklift.append(h)
        return h

    def lift_to(self, height_mm, tol_mm=3.0):
        """Lift goal straight to the lift (forklift/target_height_mm), no PickBox: the
        deliver_only debug raises the empty forks to the carrying height."""
        self._send_lift(height_mm)
        return _LiftHandle(self, float(height_mm), tol_mm)

    def _send_lift(self, height_mm):
        if self.lift_pub is None:
            self.lift_pub = self.node.create_publisher(Float64, self.topics['lift_goal'], 10)
        self.lift_pub.publish(Float64(data=float(height_mm)))

    def _drop_lift_pub(self):
        if self.lift_pub is not None:
            self.node.destroy_publisher(self.lift_pub)
            self.lift_pub = None

    @staticmethod
    def _judge_forklift(status, result):
        if status == SUCCEEDED and bool(getattr(result, 'success', False)):
            return True, ''
        return False, getattr(result, 'reason', '') or f'status {status}'

    def cancel_forklift(self):
        for h in self.forklift:
            if not h.done():
                h.cancel()
        self.forklift = [h for h in self.forklift if not h.done()]

    def set_carrying(self, on):
        self.carrying = bool(on)
        self.carry_pub.publish(Bool(data=self.carrying))

    # =====================================================================
    # ports: localization
    # =====================================================================
    # ── the planned route, for Foxglove / RViz ───────────────────────────
    ROUTE_COLORS = {'tour_preview': (0.3, 0.8, 1.0), 'map_tour': (0.0, 0.6, 1.0),
                    'route': (1.0, 0.55, 0.0)}

    def show_route(self, poses, kind='route'):
        """Publish the goals in visiting order as markers (latched, frame map): a line
        through all of them, an arrow per goal (the heading the robot stops with) and its
        number. kind: tour_preview | map_tour | route (only the color differs)."""
        if self.route_pub is None:
            return
        from geometry_msgs.msg import Point
        Marker, MarkerArray = self._marker_cls
        stamp = self.node.get_clock().now().to_msg()
        r, g, b = self.ROUTE_COLORS.get(kind, (1.0, 1.0, 1.0))
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        def base(mid, mtype, scale, alpha=1.0):
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = stamp
            m.ns, m.id, m.type, m.action = kind, mid, mtype, Marker.ADD
            m.scale.x, m.scale.y, m.scale.z = scale
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, alpha
            m.pose.orientation.w = 1.0
            return m

        line = base(0, Marker.LINE_STRIP, (0.03, 0.0, 0.0), 0.8)
        for x, y, *_ in poses:
            line.points.append(Point(x=float(x), y=float(y), z=0.02))
        arr.markers.append(line)
        for i, (x, y, th) in enumerate((tuple(p) + (0.0,))[:3] for p in poses):
            a = base(1 + 2 * i, Marker.ARROW, (0.25, 0.05, 0.05))
            a.pose.position.x, a.pose.position.y, a.pose.position.z = float(x), float(y), 0.03
            a.pose.orientation.z, a.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
            arr.markers.append(a)
            n = base(2 + 2 * i, Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.15))
            n.color.r = n.color.g = n.color.b = 1.0
            n.pose.position.x, n.pose.position.y, n.pose.position.z = float(x), float(y), 0.2
            n.text = str(i + 1)
            arr.markers.append(n)
        self.route_pub.publish(arr)

    def show_zones(self, zones):
        """Publish the mission's ArUco zones (drop zone green) on /restock/zones, with
        the docks last given to show_docks."""
        self._zones_shown = list(zones)
        self._publish_map_markers()

    def show_docks(self, docks, openings=()):
        """The docks (a square of its company's colour) and the openings not named yet
        (grey), on /restock/zones with the zones."""
        self._docks_shown = (list(docks), list(openings))
        self._publish_map_markers()

    def _publish_map_markers(self):
        if self.zone_pub is None:
            return
        from main_ros.restock.zone_viz import zone_markers
        docks, openings = getattr(self, '_docks_shown', ((), ()))
        self.zone_pub.publish(zone_markers(getattr(self, '_zones_shown', []),
                                           self.node.get_clock().now().to_msg(),
                                           docks=docks, openings=openings))

    def _fresh(self, value):
        pose, t = value
        return pose if pose is not None and self.clock() - t <= self.pose_max_age else None

    def slam_pose(self):
        return self._fresh(self.slam)

    def pose_ages(self):
        """{'SLAM pose': s, 'odometry': s} since each last arrived (None: never)."""
        now = self.clock()
        slam_t = self.slam[1] if self.slam and self.slam[0] is not None else None
        odom_t = getattr(self, 'odom_t', None) if self.odom is not None else None
        return {'SLAM pose': None if slam_t is None else now - slam_t,
                'odometry': None if odom_t is None else now - odom_t}

    def odom_pose(self):
        """Wheel odometry (x, y, yaw) in its own frame: smooth, for the docking moves."""
        if self.odom is None or self.clock() - getattr(self, 'odom_t', -1e9) > self.pose_max_age:
            return None
        return self.odom

    def slam_localized(self):
        st = self._slam_status() or {}
        flag = str(st.get('localized', '1')).strip().lower() in ('1', 'true', 'yes')
        return flag and self.slam_pose() is not None

    def ekf_status(self):
        state, t = self.ekf_state
        return state if self.clock() - t < 3.0 else ''

    def ekf_pose(self):
        return self._fresh(self.ekf) if self.ekf_status() == 'TRACK' else None

    def seed_slam(self, pose):
        msg = PoseWithCovarianceStamped()
        ps = _pose_stamped(self.node, pose)
        msg.header, msg.pose.pose = ps.header, ps.pose
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.05 ** 2
        cov[35] = math.radians(5.0) ** 2
        msg.pose.covariance = cov
        self.seed_pub.publish(msg)
        self.log(f'restock: seeding Planisferio at ({pose[0]:.2f}, {pose[1]:.2f}, '
                 f'{math.degrees(pose[2]):.0f} deg)')

    def ekf_relocalize(self):
        self.reloc_pub.publish(Empty())

    # =====================================================================
    # ports: LiDAR
    # =====================================================================
    def _scan_points(self, max_age=0.5):
        s = self.scan
        if s is None:
            return None
        r = np.asarray(s.ranges, dtype=float)
        a = s.angle_min + s.angle_increment * np.arange(r.size) + self.laser_mount[2]
        ok = np.isfinite(r) & (r > max(s.range_min, 0.02)) & (r < s.range_max)
        x = self.laser_mount[0] + r[ok] * np.cos(a[ok])
        y = self.laser_mount[1] + r[ok] * np.sin(a[ok])
        return np.column_stack([x, y])

    def scan_points(self, max_age=0.5):
        """The latest LiDAR scan as (N, 2) points in base_link, or None (no scan, or one
        older than max_age s): the docking checks the face line against it."""
        if self.scan is None or self.clock() - getattr(self, 'scan_t', -1e9) > max_age:
            return None
        return self._scan_points()

    def scan_ahead(self, half_width=0.10, max_range=1.5, min_points=1):
        """Distance [m, from base_link] to the nearest LiDAR point straight ahead, in a
        corridor `half_width` to each side, or None. min_points: the min_points-th
        nearest point (a lone noisy return does not count)."""
        pts = self._scan_points()
        if pts is None:
            return None
        ahead = pts[(pts[:, 0] > 0.0) & (np.abs(pts[:, 1]) < half_width) &
                    (pts[:, 0] < max_range)]
        if len(ahead) < max(int(min_points), 1):
            return None
        return float(np.sort(ahead[:, 0])[max(int(min_points), 1) - 1])

    def scan_face(self):
        pts = self._scan_points()
        return None if pts is None else G.face_from_scan(pts)

    def scan_free_direction(self, sector_deg=30.0):
        """(bearing, free distance) of the most open direction around the robot."""
        s = self.scan
        if s is None:
            return None
        r = np.asarray(s.ranges, dtype=float)
        r = np.where(np.isfinite(r), r, s.range_max)
        a = s.angle_min + s.angle_increment * np.arange(r.size) + self.laser_mount[2]
        a = np.arctan2(np.sin(a), np.cos(a))
        best = None
        half = math.radians(sector_deg) / 2
        for c in np.arange(-math.pi, math.pi, math.radians(15.0)):
            sel = np.abs(np.arctan2(np.sin(a - c), np.cos(a - c))) <= half
            if not sel.any():
                continue
            room = float(np.min(r[sel]))
            if best is None or room > best[1]:
                best = (float(c), room)
        return best

    # =====================================================================
    # ports: perception
    # =====================================================================
    def enable(self, stream, on):
        if self.want.get(stream) != bool(on):
            self.want[stream] = bool(on)
            self.enable_pubs[stream].publish(Bool(data=bool(on)))

    def messages(self, stream, since):
        return [(t, d) for t, d in self.buffers[stream] if t >= since]

    def camera(self):
        return self.cam

    def landmarks(self):
        return self.landmarks_data
