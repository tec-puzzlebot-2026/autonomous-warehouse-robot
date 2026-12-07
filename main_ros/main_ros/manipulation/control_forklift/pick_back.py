"""Supervised Pick & Back for physical PuzzleBot and Tang Nano 9K.

Default mode only observes. --execute enables base and lift commands after
sensor, geometry and ROS control preflight. --wait-for-ready waits for a ROS
command before starting preflight. The `controlador` process owns the Tang
serial port, and `operar` publishes the two IR readings in millimetres.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import re
import signal
import sys
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Transform, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger

from main_ros.manipulation.real_pick_trial_core import (choose_level, floor_support_valid,
                                                        verified_insert_level_mm,
                                                        verified_trial_support)

from .classical_face import measure_classical_distance, measure_classical_face
from .pick_geometry import (PickConfig, find_box, front_obstacle, image_to_bgr,
                            pose_matrix, rear_clearance, scan_points, stamp_seconds,
                            target_from_box, yaw)


def lidar_required(phase, cfg):
    """Require a scan only when this configuration explicitly uses LiDAR."""
    return (cfg.require_lidar_for_forward or cfg.carry_sensor == 'lidar' or
            (getattr(cfg, 'require_lidar_for_reverse', True) and
             phase in ('regresando', 'estabilizando')))

# Unsticking, used only where the configuration asks for it (unstick_kicks: the
# simulation). In Isaac Sim the base sometimes stops at low speed although nothing
# touches it (the wheels or the caster lose grip and stall). When the base is
# commanded but has not moved for STALL_S, a short push at KICK_SPEED_MPS is sent
# in the same direction; from the third push on, with a small alternating turn
# that frees a caster. After MAX_KICKS pushes without moving, the pick aborts.
# The real robot never pushes: there a stall means something holds it.
STALL_S = 1.0
KICK_S = 0.35
KICK_SPEED_MPS = 0.12
KICK_TURN_RADPS = 0.15
MAX_KICKS = 6



class PhysicalPickBack(Node):
    def __init__(self, cfg: PickConfig, level_mm: float, execute: bool, *, ros_args=None,
                 transform_provider=None, wait_for_ready=False, completion_check=None,
                 expected_forward_m=None, expected_support_mm=None):
        if wait_for_ready and not execute:
            raise ValueError("--wait-for-ready requiere --execute")
        super().__init__("pick_back_real", cli_args=ros_args)
        self.cfg, self.level_mm, self.execute = cfg, level_mm, execute
        self.expected_forward_m = expected_forward_m
        self.expected_support_mm = expected_support_mm
        self.completion_check = completion_check
        self.insert_height_mm = cfg.insert_height_mm(level_mm)
        self.transport_height_mm = (self.insert_height_mm +
                                    cfg.lift_travel_for_height_mm(self.insert_height_mm))
        self.drive = self.lift = self.stop_client = None
        self.stop_future = None
        self.stop_sent_at = 0.
        self.controls_ready = False
        self.status = self.create_publisher(String, "pick_back_real/status",
                                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.result = self.create_publisher(String, "pick_back_real/result",
                                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.debug = self.create_publisher(Image, "pick_back_real/debug_image", qos_profile_sensor_data)
        self.transform_provider = transform_provider
        if transform_provider is None:
            from tf2_ros import Buffer, TransformException, TransformListener
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.transform_error = TransformException
        self.samples, self.arrivals = {}, {}
        self.observations = deque(maxlen=2000)
        self.last_image_stamp = -1.
        self.start_at = self.phase_started = self._now()
        self.last_notice = 0.
        self.last_status_emit = 0.
        self.phase, self.detail = "observando", "esperando sensores"
        self.origin = None
        self.target_forward = self.target_lateral = None
        self.travel = 0.
        self.last_forward = None
        self.lift_goal = None
        self.lift_sent_at = 0.
        # Arrival order of the messages: "after the lift command" is decided by order, not
        # by clock. On the simulation clock a reply can carry the very same time as the
        # command (the sim lift answers inside the same physics step).
        self.seq, self.arrival_seq, self.lift_sent_seq = 0, {}, 0
        self.last_ir1_seq = 0
        self.lift_ack = False
        self.settle_started = None
        self.retreat_start = None
        self.stall_since, self.kick_until, self.kicks = None, 0., 0
        self.back_still_since, self.stall_warned = None, False
        self.carry_reference_mm = None
        self.carry_reference_backed = 0.
        self.carry_hits = self.static_hits = 0
        self.last_carry_sample = self.last_carry_echo = 0.
        self.load_confirmed = False
        self.ir_seen = {1: 0, 2: 0}
        for kind, topic, key, sensor in (
            (Odometry, cfg.odom_topic, "odom", True),
            (LaserScan, cfg.scan_topic, "scan", True),
            (Image, cfg.image_topic, "image", True),
            (CameraInfo, cfg.camera_info_topic, "camera_info", True),
            (Float64, "forklift/current_height_mm", "height", False),
            (String, "forklift/state", "lift_state", False),
            (Float64, "forklift/ir1_distance_mm", "ir1", False),
            (String, "forklift/ir1_state", "ir1_state", False),
            (Float64, "forklift/ir2_distance_mm", "ir2", False),
            (String, "forklift/ir2_state", "ir2_state", False),
        ):
            if key == 'scan' and not (cfg.require_lidar_for_forward or
                                      cfg.require_lidar_for_reverse or cfg.carry_sensor == 'lidar'):
                continue
            if key.startswith('ir') and cfg.camera_case_heights_mm is not None:
                continue
            self.create_subscription(kind, topic, lambda msg, name=key: self.receive(name, msg),
                                     qos_profile_sensor_data if sensor else 10)
        if cfg.camera_case_heights_mm is not None:
            self.create_subscription(String, '/forklift/support_case',
                                     lambda msg: self.receive('support_case', msg), 10)
        if wait_for_ready:
            self.create_subscription(String, "pick_back_real/command", self.on_command, 10)
            self.announce("esperando_ready", "esperando Ready Pick Up")
        else:
            if execute:
                self.enable_controls()
            self.announce("observando", "modo diagnóstico" if not execute else "validando antes de mover")

    def enable_controls(self):
        self.drive = self.create_publisher(Twist, self.cfg.cmd_vel_topic, 10)
        self.lift = self.create_publisher(Float64, "forklift/target_height_mm", 10)
        self.stop_client = self.create_client(Trigger, "forklift/stop")

    def on_command(self, msg):
        if self.phase != "esperando_ready" or msg.data != "Ready Pick Up":
            return
        self.enable_controls()
        self.start_at = self._now()
        self.announce("observando", "Validando sensores y mandos tras recibir Ready Pick Up")

    @property
    def finished(self):
        return self.phase in ("diagnostico", "completado", "abortado")

    def receive(self, key, msg):
        now = self._now()
        self.samples[key], self.arrivals[key] = msg, now
        self.seq += 1
        self.arrival_seq[key] = self.seq
        if key == "lift_state" and self.lift_goal is not None and self.seq > self.lift_sent_seq:
            if msg.data.startswith("GOAL_SENT "):
                self.lift_ack = msg.data.split()[1] == f"{self.lift_goal:.2f}"
            if msg.data.startswith(("FAULT", "GOAL_NOT_REACHED")) and not self.finished:
                if self.stall_close_enough(msg.data):
                    return
                self.abort("elevador: " + msg.data)

    def announce(self, phase, detail):
        failed_phase = self.phase if phase == "abortado" else None
        self.phase, self.detail = phase, detail
        self.phase_started, self.settle_started = self._now(), None
        self.stall_since, self.kick_until, self.kicks = None, 0., 0
        self.publish_status(failed_phase)
        if self.drive is not None:
            if phase == "completado":
                self.result.publish(String(data="Done"))
            elif phase == "abortado":
                self.result.publish(String(data=f"Error: {detail}"))
        self.get_logger().info(f"{phase}: {detail}")

    def publish_status(self, failed_phase=None):
        payload = {"estado": self.phase, "detalle": self.detail, "nivel_mm": self.level_mm,
                   "avance_m": round(self.travel, 4), "carga_confirmada": self.load_confirmed,
                   "ejecucion": self.execute}
        if failed_phase is not None:
            payload["fase_fallo"] = failed_phase
        self.status.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def missing_input(self, key, label, age, stamped=False):
        msg = self.samples.get(key)
        if msg is None:
            return f"{label}: sin mensajes"
        elapsed = self._now() - self.arrivals[key]
        if elapsed > age:
            return f"{label}: último hace {elapsed:.1f}s"
        if stamped:
            stamp = stamp_seconds(msg.header.stamp)
            stamp_age = self.get_clock().now().nanoseconds*1e-9 - stamp
            return f"{label}: sello desfasado {stamp_age:+.1f}s"
        return f"{label}: sin dato vigente"

    def fresh(self, key, age, stamped=False):
        msg = self.samples.get(key)
        if msg is None or self._now()-self.arrivals[key] > age:
            return None
        if stamped:
            stamp = stamp_seconds(msg.header.stamp)
            now_ros = self.get_clock().now().nanoseconds*1e-9
            if stamp <= 0 or not -.15 <= now_ros-stamp <= age+.25:
                return None
        return msg

    def fixed_tf(self, frame, stamp=None):
        if not frame:
            raise ValueError("Sensor sin frame_id")
        if self.transform_provider is not None:
            return self.transform_provider(frame, stamp)
        try:
            when = Time.from_msg(stamp) if stamp is not None else Time()
            result = self.tf_buffer.lookup_transform(self.cfg.base_frame, frame, when)
            return pose_matrix(result.transform)
        except self.transform_error as exc:
            pose = (self.cfg.static_transforms or {}).get(frame)
            if pose is None:
                raise ValueError(f"falta TF {self.cfg.base_frame} <- {frame}: {exc}") from exc
            transform = Transform()
            transform.translation.x, transform.translation.y, transform.translation.z = pose["translation"]
            (transform.rotation.x, transform.rotation.y,
             transform.rotation.z, transform.rotation.w) = pose["rotation"]
            return pose_matrix(transform)

    def drive_command(self, linear=0., angular=0.):
        if self.drive is not None:
            msg = Twist()
            msg.linear.x, msg.angular.z = float(linear), float(angular)
            self.drive.publish(msg)

    def drive_unstuck(self, linear, angular, speed, room):
        """drive_command for the insertion and the retreat. With unstick_kicks (the
        simulation), short pushes free a base that is commanded but stands still (see
        STALL_S); `room` is how far it may still go in this direction (m), so a push
        never overshoots. Without it, the plain command. Returns False after an abort."""
        if not self.cfg.unstick_kicks:
            self.drive_command(linear, angular)
            return True
        now = self._now()
        if abs(speed) > .005:
            self.stall_since, self.kick_until = None, 0.
        elif self.stall_since is None:
            self.stall_since = now
        if now < self.kick_until:
            push = math.copysign(max(abs(linear), min(KICK_SPEED_MPS, room/KICK_S)), linear)
            turn = KICK_TURN_RADPS*(1 if self.kicks % 2 else -1) if self.kicks >= 3 else 0.
            self.drive_command(push, angular+turn)
            return True
        if self.stall_since is not None and now-self.stall_since > STALL_S:
            if self.kicks >= MAX_KICKS:
                self.abort(f"{self.phase}: la base no se mueve tras {MAX_KICKS} empujes "
                           f"({room*100:.1f} cm por recorrer)")
                return False
            self.kicks += 1
            self.kick_until, self.stall_since = now+KICK_S, None
            self.get_logger().warning(
                f"{self.phase}: la base no se mueve ({room*100:.1f} cm por recorrer): "
                f"empuje {self.kicks}/{MAX_KICKS}")
            return self.drive_unstuck(linear, angular, speed, room)
        self.drive_command(linear, angular)
        return True

    def abort(self, reason):
        self.drive_command()
        if self.execute and self.lift_goal is not None and not self.finished:
            if self.stop_client.service_is_ready():
                self.stop_sent_at = self._now()
                self.stop_future = self.stop_client.call_async(Trigger.Request())
            else:
                self.get_logger().error("forklift/stop no disponible al abortar")
        if not self.finished:
            self.announce("abortado", reason)

    STALL_RE = re.compile(r"meta=(-?[\d.]+) mm, objetivo=(-?\d+), encoder=(-?\d+), "
                          r"error=(-?\d+) cuentas")

    def stall_close_enough(self, text):
        """GOAL_NOT_REACHED while lifting the box, at most lift_stall_accept_mm short of
        the goal: the box is up (the motor stalls under its weight near the end), so the
        pick goes on as if the lift had arrived."""
        if text.startswith("FAULT"):
            return False
        accept = float(getattr(self.cfg, "lift_stall_accept_mm", 0.0) or 0.0)
        if getattr(self, "lift_stall_ok", False):
            return True
        if (accept <= 0 and not getattr(self.cfg, "lift_stall_min_rise_mm", 0.0)) or \
                self.phase != "levantando" or \
                not text.startswith("GOAL_NOT_REACHED"):
            return False
        m = self.STALL_RE.search(text)
        if m is None:
            return False
        meta, target, err = float(m.group(1)), int(m.group(2)), int(m.group(4))
        if target <= 0 or meta <= 0:
            return False
        short_mm = abs(err) * meta / target
        reached_mm = meta - short_mm
        rise_mm = reached_mm - float(getattr(self, "insert_height_mm", 0.0) or 0.0)
        min_rise = float(getattr(self.cfg, "lift_stall_min_rise_mm", 0.0) or 0.0)
        if short_mm <= accept:
            why = f"lift_stall_accept_mm {accept:g}"
        elif min_rise > 0 and rise_mm >= min_rise:
            # the lift stalls under a box near the same height every time (~45 mm on
            # the real lift): from a rack it lifted the box this far off its support,
            # enough to back out with it
            why = f"subió {rise_mm:.1f} mm sobre la inserción >= lift_stall_min_rise_mm {min_rise:g}"
        else:
            return False
        self.lift_stall_ok = True
        self.lift_stall_mm = reached_mm
        self.get_logger().warn(f"elevador detenido {short_mm:.1f} mm bajo la meta "
                               f"({meta:.1f} mm, en {reached_mm:.1f} mm): se acepta como "
                               f"levantado ({why})")
        return True

    def lift_command(self, height_mm):
        if not 0 <= height_mm <= self.cfg.lift_max_height_mm:
            raise ValueError("Meta de elevador fuera de carrera")
        self.lift_stall_ok = False
        self.lift_goal, self.lift_ack = height_mm, False
        self.lift_sent_at = self._now()
        self.lift_sent_seq = self.seq
        self.lift.publish(Float64(data=float(height_mm)))

    ARRIVED_HEIGHT_MM = 8.0

    def lift_arrived(self):
        state, height = self.fresh("lift_state", .8), self.fresh("height", .8)
        if getattr(self, "lift_stall_ok", False):
            # stalled close below the goal (stall_close_enough): stopped is arrived
            reached = getattr(self, "lift_stall_mm", self.lift_goal)
            return (state is not None and
                    state.data.startswith(("GOAL_NOT_REACHED", "STOPPED", "READY_STOPPED")) and
                    height is not None and math.isfinite(height.data) and
                    reached - 2.0 * self.cfg.lift_tolerance_mm <= height.data)
        # ARRIVED is forklift_operate's own check (encoder within its window); the
        # height topic can sit a few mm off it after a set-down re-zeroed the reference
        # at the bottom switch (the second tries timed out in "ajustando_altura" with the
        # lift ARRIVED, run of 2026-12-07): with ARRIVED, ARRIVED_HEIGHT_MM is enough
        tol = max(self.cfg.lift_tolerance_mm, self.ARRIVED_HEIGHT_MM)
        return (self.lift_ack and state is not None and state.data == "ARRIVED" and
                self.arrival_seq.get("lift_state", 0) > self.lift_sent_seq and
                height is not None and self.arrival_seq.get("height", 0) > self.lift_sent_seq and
                math.isfinite(height.data) and
                abs(height.data-self.lift_goal) <= tol)

    def lift_report(self):
        """'; elevador: meta, altura, estado' while a lift goal is pending (timeouts)."""
        if self.lift_goal is None:
            return ""
        state, height = self.fresh("lift_state", 5.0), self.fresh("height", 5.0)
        return (f"; elevador: meta {self.lift_goal:.1f} mm, altura "
                f"{'sin datos' if height is None else f'{height.data:.1f} mm'}, estado "
                f"{'sin datos' if state is None else state.data}, "
                f"{'meta aceptada' if self.lift_ack else 'meta sin acuse'}")

    def settled(self, condition, seconds):
        if not condition:
            self.settle_started = None
            return False
        if self.settle_started is None:
            self.settle_started = self._now()
        return self._now()-self.settle_started >= seconds

    def odom_metrics(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        heading, speed = yaw(q), msg.twist.twist.linear.x
        if not all(map(math.isfinite, (p.x, p.y, heading, speed))):
            raise ValueError("Odometría no finita")
        if self.origin is None:
            return 0., 0., 0., speed
        x, y, theta = self.origin
        dx, dy = p.x-x, p.y-y
        return (dx*math.cos(theta)+dy*math.sin(theta),
                -dx*math.sin(theta)+dy*math.cos(theta),
                math.remainder(heading-theta, math.tau), speed)

    # IR states that mean "something right against the sensor" (operate.py labels)
    IR_COVERED = ("MENOR_12_CM", "LIMITE_12_CM")

    def ir_cover(self, n):
        """IR sensor n (1, 2) on the forks, for carry_sensor "ir_cover": 'covered' (the
        box on the forks covers it: closer than its 12 cm minimum, or - when ir_cover_mm
        is set - a reading within it), ('open', mm) (it sees something farther away), or
        None (no fresh reading)."""
        state = self.fresh(f"ir{n}_state", .65)
        if state is None:
            return None
        if state.data in self.IR_COVERED:
            return "covered"
        if state.data != "OK":
            return None
        dist = self.fresh(f"ir{n}", .65)
        if dist is None or not math.isfinite(dist.data):
            return None
        if self.cfg.ir_cover_mm > 0 and dist.data <= self.cfg.ir_cover_mm:
            return "covered"
        return ("open", float(dist.data))

    def ir1_mm(self):
        state, distance = self.fresh("ir1_state", .65), self.fresh("ir1", .65)
        if state is None or distance is None or state.data != "OK":
            return None
        return distance.data if math.isfinite(distance.data) and 120 <= distance.data <= 800 else None

    def observe(self, odom, points):
        if self.cfg.camera_case_heights_mm is not None:
            case = self.fresh('support_case', 2.5)
            expected_case = self.cfg.case_for_height_mm(self.level_mm)
            if case is None or case.data.strip() != expected_case:
                self.detail = f'esperando caso visual {expected_case or "válido"}'
                self.observations.clear()
                return
        fixed_gap = self.cfg.fixed_pallet_gap_m is not None
        image = self.fresh("image", .8, True)
        info = None if fixed_gap else self.fresh("camera_info", 10.)
        if image is None or (not fixed_gap and info is None):
            self.detail = ("esperando cámara" if fixed_gap else
                           "esperando RGB y camera_info")
            return
        stamp = stamp_seconds(image.header.stamp)
        if stamp <= self.last_image_stamp:
            return
        self.last_image_stamp = stamp
        if not fixed_gap and (info.header.frame_id != image.header.frame_id or
                              (info.width, info.height) != (image.width, image.height)):
            raise ValueError("camera_info no corresponde a la imagen")
        if abs(self.odom_metrics(odom)[3]) > .008:
            self.detail = "esperando base detenida"
            self.observations.clear()
            return
        forward = None
        if self.cfg.face_source == "ir":
            ir_mm = self.ir1_mm()
            if ir_mm is None:
                self.detail = "IR1 sin estado OK y distancia recientes"
                self.observations.clear()
                return
            forward = self.cfg.ir1_forward_offset_m+ir_mm/1000.
        bottom_z_mm = None
        box = None
        if fixed_gap:
            forward = self.cfg.fixed_pick_forward_m()
            if (self.expected_forward_m is not None and
                    abs(forward-self.expected_forward_m) > .001):
                self.observations.clear()
                raise ValueError('la separación fija no coincide entre prueba y bridge')
            lateral, width = 0.0, self.cfg.box_width_m
            bottom_z_mm = self.cfg.floor_level_mm
        else:
            frame = image_to_bgr(image)
            rectified = self.cfg.image_topic.endswith("/image_rect")
            if not rectified and any(info.d):
                frame = cv2.undistort(frame, np.asarray(info.k, float).reshape(3, 3), np.asarray(info.d, float))
            try:
                camera = self.fixed_tf(image.header.frame_id, image.header.stamp)
                if self.cfg.face_source == "classical":
                    intrinsic = ((info.p[0], info.p[5], info.p[2], info.p[6]) if rectified else
                                 (info.k[0], info.k[4], info.k[2], info.k[5]))
                    if self.cfg.camera_case_heights_mm is not None:
                        measured, edges = measure_classical_distance(
                            frame, intrinsic, camera, self.cfg)
                    else:
                        measured, edges = measure_classical_face(
                            frame, intrinsic, camera, self.cfg,
                            require_feet=(self.expected_support_mm is not None or
                                          self.expected_forward_m is None))
                    lateral, width, forward = measured.lateral_m, measured.width_m, measured.forward_m
                    if self.expected_forward_m is not None:
                        if abs(forward - self.expected_forward_m) > .015:
                            self.observations.clear()
                            raise ValueError('la cara de la caja cambió desde la lectura guardada')
                        bottom_z_mm = (measured.support_z_mm if self.expected_support_mm is not None and
                                       self.cfg.camera_case_heights_mm is None
                                       else self.cfg.floor_level_mm)
                    else:
                        bottom_z_mm = measured.support_z_mm
                    box = (edges.left, edges.top, edges.right, edges.bottom)
                else:
                    box = find_box(frame, self.cfg)
                    if box is None:
                        raise ValueError("RGB sin caja E80 o detección ambigua; ajusta HSV")
                    lateral, width, forward = target_from_box(box, frame.shape, camera,
                                                     (info.k[0], info.k[4], info.k[2], info.k[5]),
                                                     forward, self.cfg)
            except (ValueError, cv2.error) as exc:
                self.detail = str(exc)
                if self.cfg.face_source != 'classical':
                    self.observations.clear()
                return
        if box is not None and self.debug.get_subscription_count():
            annotated = frame.copy()
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(annotated, (x1, y1), (x2-1, y2-1), (0, 255, 0), 2)
            self.debug.publish(Image(header=image.header, width=image.width, height=image.height,
                                     encoding="bgr8", step=image.width*3, data=annotated.tobytes()))
        if not self.cfg.min_pick_distance_m <= forward <= self.cfg.max_pick_distance_m:
            self.detail = f"distancia {forward:.3f} m fuera de ventana de toma"
            self.observations.clear()
            return
        if abs(lateral) > self.cfg.max_lateral_error_m:
            self.detail = f"caja desalineada {1000*lateral:+.0f} mm"
            self.observations.clear()
            return
        if self.cfg.require_lidar_for_forward and front_obstacle(points, forward, self.cfg):
            self.detail = "LiDAR detecta obstáculo antes de la caja"
            self.observations.clear()
            return
        if (self.cfg.camera_case_heights_mm is None and self.expected_forward_m is not None
                and self.expected_support_mm is not None):
            try:
                verified_trial_support(bottom_z_mm, measured.support_visual,
                                       self.expected_support_mm, self.cfg.first_level_mm)
            except ValueError as exc:
                self.detail = str(exc)
                self.observations.clear()
                return
        now = self._now()
        self.observations.append((now, forward, lateral, bottom_z_mm))
        observation_window = (max(8.0, self.cfg.observation_seconds)
                              if self.cfg.face_source == 'classical' else self.cfg.observation_seconds)
        while self.observations and now-self.observations[0][0] > observation_window:
            self.observations.popleft()
        if self.cfg.face_source == 'classical' and len(self.observations) < 5:
            self.detail = f'confirmando {len(self.observations)}/5 lecturas visuales válidas'
            return
        if (self.cfg.face_source != 'classical' and
                (len(self.observations) < 8 or
                 now-self.observations[0][0] < .9*self.cfg.observation_seconds)):
            self.detail = f"confirmando caja con {len(self.observations)} imágenes"
            return
        faces = np.array([row[1] for row in self.observations])
        laterals = np.array([row[2] for row in self.observations])
        if np.ptp(faces) > self.cfg.observation_spread_m or np.ptp(laterals) > .018:
            self.detail = "posición RGB/IR varía demasiado"
            if self.cfg.face_source == 'classical':
                self.observations.clear()
                self.observations.append((now, forward, lateral, bottom_z_mm))
            return
        self.target_forward, self.target_lateral = float(np.median(faces)), float(np.median(laterals))
        if self.cfg.face_source == "classical" and self.cfg.camera_case_heights_mm is None:
            bottoms = np.array([row[3] for row in self.observations])
            if np.ptp(bottoms) > 8:
                self.detail = "altura de la base visual varía demasiado"
                self.observations.clear()
                self.observations.append((now, forward, lateral, bottom_z_mm))
                return
            measured_bottom = float(np.median(bottoms))
            if self.expected_support_mm is not None:
                try:
                    if self.expected_forward_m is not None:
                        insert_level = verified_trial_support(
                            measured_bottom, measured.support_visual,
                            self.expected_support_mm, self.cfg.first_level_mm)
                    else:
                        insert_level = verified_insert_level_mm(
                            measured_bottom, self.expected_support_mm, self.cfg.floor_level_mm)
                except ValueError as exc:
                    self.detail = str(exc)
                    self.observations.clear()
                    return
            else:
                level = ("floor" if floor_support_valid(measured_bottom) else
                         "first" if choose_level(measured_bottom, 0., self.cfg.first_level_mm) == "first"
                         else None)
                expected = ("floor" if self.level_mm == self.cfg.floor_level_mm else "first")
                if level != expected:
                    self.detail = f"apoyo del pallet {measured_bottom:.1f} mm no corresponde a {expected}"
                    return
                insert_level = self.cfg.floor_level_mm if level == "floor" else measured_bottom
            self.insert_height_mm = self.cfg.insert_height_mm(insert_level)
            self.transport_height_mm = (self.insert_height_mm +
                                        self.cfg.lift_travel_for_height_mm(self.insert_height_mm))
        elif self.cfg.camera_case_heights_mm is not None:
            self.insert_height_mm = self.cfg.insert_height_mm(self.level_mm)
            self.transport_height_mm = (self.insert_height_mm +
                                        self.cfg.lift_travel_for_height_mm(self.insert_height_mm))
        insert_travel = self.target_forward-self.cfg.fork_reach_m+self.cfg.insertion_depth_m
        if not .12 <= insert_travel <= .30:
            self.detail = f"recorrido de inserción {insert_travel:.3f} m fuera de 0.12–0.30 m"
            self.observations.clear()
            return
        ir2_note = ''
        if self.cfg.camera_case_heights_mm is None:
            ir2_state, ir2 = self.fresh("ir2_state", .65), self.fresh("ir2", .65)
            ir2_note = "IR2 sin lectura OK"
            if ir2_state is not None and ir2 is not None and ir2_state.data == "OK":
                difference = self.cfg.ir1_forward_offset_m+ir2.data/1000.-self.target_forward
                ir2_note = f"IR2 difiere {1000*difference:+.0f} mm"
        self.origin = (odom.pose.pose.position.x, odom.pose.pose.position.y,
                       yaw(odom.pose.pose.orientation))
        if fixed_gap:
            detail = (f"separación fija punta-pallet {self.cfg.fixed_pallet_gap_m*100:.1f} cm; "
                      f"avance por odometría {insert_travel*100:.1f} cm; "
                      f"inserción elevador {self.insert_height_mm:.1f} mm; "
                      f"sube +{self.transport_height_mm-self.insert_height_mm:.1f} mm")
        else:
            detail = (f"caja {self.target_forward:.3f} m; lateral {1000*self.target_lateral:+.0f} mm; "
                      f"ancho RGB {1000*width:.0f} mm; inserción elevador {self.insert_height_mm:.1f} mm; "
                      f"sube +{self.transport_height_mm-self.insert_height_mm:.1f} mm; {ir2_note}")
        if not self.execute:
            self.announce("diagnostico", detail)
            return
        self.lift_command(self.insert_height_mm)
        self.announce("ajustando_altura", detail)

    def lidar_face(self, points, expected):
        x = points[(abs(points[:, 1] - self.target_lateral) < .045) &
                   (abs(points[:, 0] - expected) <= .027), 0]
        return float(np.median(x)) if len(x) >= 4 else None

    def carry_check(self, backed, scan, points):
        if backed < .055 or self.cfg.carry_sensor == "none":
            return
        if self.cfg.carry_sensor == "ir_cover":
            self.carry_check_ir_cover(backed)
            return
        if self.cfg.carry_sensor == "lidar":
            stamp = stamp_seconds(scan.header.stamp)
            if stamp <= self.last_carry_sample:
                return
            self.last_carry_sample = stamp
            if self.lidar_face(points, self.carry_reference_mm / 1000) is not None:
                self.carry_hits += 1
                self.static_hits = 0
                self.last_carry_echo = self._now()
                self.load_confirmed = self.carry_hits >= 3
            else:
                self.carry_hits = 0
                if self.lidar_face(points, self.carry_reference_mm / 1000 + backed) is not None:
                    self.static_hits += 1
                else:
                    self.static_hits = 0
                if self.static_hits >= 3:
                    self.abort("LiDAR indica que la caja quedó fija")
            return
        value = self.ir1_mm()
        if value is None or self.arrival_seq.get("ir1", 0) <= self.last_ir1_seq:
            return
        self.last_ir1_seq = self.arrival_seq.get("ir1", 0)
        if self.carry_reference_mm is None:
            self.carry_reference_mm, self.carry_reference_backed = value, backed
            return
        delta = value-self.carry_reference_mm
        if abs(delta) <= 25:
            self.carry_hits, self.static_hits = self.carry_hits+1, 0
        elif abs(delta-1000*(backed-self.carry_reference_backed)) <= 35:
            self.static_hits, self.carry_hits = self.static_hits+1, 0
        else:
            self.carry_hits = self.static_hits = 0
        if self.carry_hits >= 3:
            self.load_confirmed = True
            self.last_carry_echo = self._now()
        if self.static_hits >= 3:
            self.abort("IR1 indica que la caja quedó fija al retroceder")

    def carry_check_ir_cover(self, backed):
        """While backing out: the box travels with the forks, so the IR sensors stay
        covered (their distance does not change). A box left on the shelf uncovers them
        and its face moves away as the robot backs up: they read it farther and farther.
        Three new readings in a row decide either way."""
        fresh = []
        for n in (1, 2):
            seq = self.arrival_seq.get(f"ir{n}_state", 0)
            if seq > self.ir_seen.get(n, 0):
                self.ir_seen[n] = seq
                fresh.append(self.ir_cover(n))
        if not fresh:
            return
        if "covered" in fresh:
            self.carry_hits, self.static_hits = self.carry_hits+1, 0
        elif any(isinstance(r, tuple) for r in fresh):
            # nothing against the sensors any more: the box is no longer on the forks
            self.static_hits, self.carry_hits = self.static_hits+1, 0
        else:
            return
        if self.carry_hits >= 3:
            self.load_confirmed = True
            self.last_carry_echo = self._now()
        if self.static_hits >= 3:
            far = max(r[1] for r in fresh if isinstance(r, tuple))
            self.abort(f"IR descubiertos al retroceder {1000 * backed:.0f} mm (leen {far:.0f} "
                       "mm): la caja quedó en su lugar")

    def _now(self):
        """Seconds on the node's clock: the simulation's clock with use_sim_time (Isaac
        runs slower than real time, so ages and time limits must be measured on its clock),
        the system clock on the robot."""
        return self.get_clock().now().nanoseconds * 1e-9

    def tick(self):
        if self.finished or self.phase == "esperando_ready":
            return
        now = self._now()
        if now <= 0.0:
            return                  # use_sim_time and no /clock yet
        if self.start_at <= 0.0:    # started before the first /clock message
            self.start_at = self.phase_started = now
        try:
            self.update()
        except (ValueError, cv2.error) as exc:
            self.abort(str(exc))
        if self.phase == "observando" and self._now()-self.last_notice > 4:
            self.last_notice = self._now()
            self.get_logger().info("observando: " + self.detail)
        if self.phase == "observando" and self._now()-self.last_status_emit > 1:
            self.last_status_emit = self._now()
            self.publish_status()

    def update(self):
        now = self._now()
        limits = {"observando": 60, "ajustando_altura": 20, "insertando": 18,
                  "deteniendo": 4, "levantando": 20, "regresando": 25, "estabilizando": 4}
        if now-self.start_at > 120 or now-self.phase_started > limits[self.phase]:
            self.abort(f"tiempo agotado en {self.phase}: {self.detail}" + self.lift_report())
            return
        if self.execute:
            if self.count_publishers(self.drive.topic_name) > 1 or self.count_publishers(self.lift.topic_name) > 1:
                self.abort("otro publicador controla base o elevador")
                return
            ready = (self.drive.get_subscription_count() and self.lift.get_subscription_count()
                     and self.stop_client.service_is_ready())
            if not ready:
                if self.controls_ready:
                    self.abort("se perdió la comunicación con la base o el elevador")
                else:
                    self.detail = "esperando base, operar y servicio forklift/stop"
                return
            self.controls_ready = True
        need_lidar = lidar_required(self.phase, self.cfg)
        odom = self.fresh("odom", .6, True)
        scan = self.fresh("scan", .6, True) if need_lidar else None
        height, state = self.fresh("height", .8), self.fresh("lift_state", .8)
        if any(x is None for x in (odom, height, state)) or (need_lidar and scan is None):
            missing = [self.missing_input(key, label, age, stamped)
                       for key, label, age, stamped, value in (
                           ("odom", "odometría", .6, True, odom),
                           ("height", "altura", .8, False, height),
                           ("lift_state", "estado elevador", .8, False, state))
                       if value is None]
            if need_lidar and scan is None:
                missing.append(self.missing_input("scan", "LiDAR", .6, True))
            detail = "; ".join(missing)
            if self.phase != "observando":
                self.abort(detail)
            else:
                self.detail = detail
            return
        if not math.isfinite(height.data):
            raise ValueError("Altura del elevador no finita")
        if state.data.startswith(("FAULT", "GOAL_NOT_REACHED")) and \
                not self.stall_close_enough(state.data):
            self.abort("elevador: " + state.data)
            return
        if self.phase == "observando" and state.data not in ("READY_STOPPED", "ARRIVED"):
            self.detail = "esperando elevador READY_STOPPED o ARRIVED"
            return
        if odom.child_frame_id != self.cfg.base_frame:
            raise ValueError(f"odometría child_frame_id={odom.child_frame_id}; esperado {self.cfg.base_frame}")
        points, rear = np.empty((0, 2)), None
        if need_lidar:
            try:
                laser = self.fixed_tf(scan.header.frame_id)
            except ValueError as exc:
                if self.phase == "observando":
                    self.detail = str(exc)
                else:
                    self.abort(str(exc))
                return
            points = scan_points(scan, laser)
            rear = rear_clearance(scan, laser, self.cfg)
            if rear is None:
                if self.phase == "observando":
                    self.detail = "LiDAR sin cobertura trasera válida"
                else:
                    self.abort("LiDAR sin cobertura trasera válida")
                return
        if self.phase == "observando":
            self.observe(odom, points)
            return
        if self.cfg.camera_case_heights_mm is None and self.fresh("image", .8, True) is None:
            self.abort("cámara RGB sin imágenes vigentes")
            return
        forward, lateral, heading, speed = self.odom_metrics(odom)
        self.travel = forward
        if abs(lateral) > .018 or abs(heading) > math.radians(5):
            self.abort("el robot salió del corredor alineado")
            return
        if self.last_forward is not None and abs(forward-self.last_forward) > .04:
            self.abort("salto de odometría")
            return
        self.last_forward = forward
        straight = float(np.clip(-2.5*heading, -.10, .10))
        if self.phase == "ajustando_altura":
            self.drive_command()
            if self.settled(self.lift_arrived() and abs(speed) <= .008, .3):
                self.announce("insertando", f"horquillas a {self.insert_height_mm:.1f} mm de consigna")
        elif self.phase == "insertando":
            expected_face = self.target_forward-forward
            if (self.cfg.check_ir_during_insertion and self.cfg.face_source == "ir" and
                    expected_face-self.cfg.ir1_forward_offset_m >= .14):
                ir_mm = self.ir1_mm()
                if ir_mm is None or abs(self.cfg.ir1_forward_offset_m+ir_mm/1000.-expected_face) > .045:
                    self.abort("IR1 no confirma el avance hacia la caja")
                    return
            if self.cfg.require_lidar_for_forward and front_obstacle(points, expected_face, self.cfg):
                self.abort("obstáculo frontal antes de la caja")
                return
            remaining = self.target_forward-self.cfg.fork_reach_m+self.cfg.insertion_depth_m-forward
            if remaining <= .003:
                self.drive_command()
                self.announce("deteniendo", "profundidad de inserción alcanzada")
                return
            if forward > self.target_forward+.01:
                self.abort("sobrepasó la cara estimada de la caja")
                return
            self.drive_unstuck(min(self.cfg.max_drive_speed_mps, max(self.cfg.min_drive_speed_mps, 1.4*remaining)),
                               straight, speed, remaining)
        elif self.phase == "deteniendo":
            self.drive_command()
            if self.settled(abs(speed) <= .008, .3):
                self.lift_command(self.transport_height_mm)
                self.announce("levantando", f"subiendo a {self.transport_height_mm:.1f} mm")
        elif self.phase == "levantando":
            self.drive_command()
            if self.settled(self.lift_arrived() and abs(speed) <= .008, .35):
                expected_face = self.target_forward - forward
                if self.cfg.carry_sensor == "none":
                    # The lift reaching its goal permits the odometry return, but
                    # provides no evidence that the box is on the forks.
                    self.retreat_start = forward
                    self.carry_reference_mm = None
                    self.carry_reference_backed = 0.
                    self.load_confirmed = False
                    self.announce("regresando", "elevador a meta; regresando con odometría; carga sin verificar")
                    return
                if self.cfg.carry_sensor == "ir_cover":
                    # the box now sits on the forks, right in front of the IR sensors:
                    # at least one must be covered before backing out
                    reads = [self.ir_cover(n) for n in (1, 2)]
                    if "covered" not in reads:
                        self.abort("los IR no ven la caja sobre las horquillas antes del "
                                   f"retroceso ({reads})")
                        return
                    self.retreat_start = forward
                    self.carry_reference_mm = None
                    self.carry_reference_backed = 0.
                    self.ir_seen = {1: 0, 2: 0}
                    self.announce("regresando", "elevador estabilizado, IR cubiertos por la caja")
                    return
                if self.cfg.carry_sensor == "lidar":
                    measurement = self.lidar_face(points, expected_face)
                    measured = None if measurement is None else 1000 * measurement
                else:
                    measured = self.ir1_mm()
                    if measured is not None and abs(self.cfg.ir1_forward_offset_m+measured/1000.-expected_face) > .045:
                        measured = None
                if measured is None:
                    self.abort(f"{self.cfg.carry_sensor} no confirma la cara de la caja antes del retroceso")
                    return
                self.retreat_start = forward
                self.carry_reference_mm = measured
                self.carry_reference_backed = 0.
                self.announce("regresando", "elevador estabilizado, comprobando espacio trasero")
        elif self.phase == "regresando":
            if forward <= .005:
                self.drive_command()
                detail = ("comprobando pose inicial" if self.cfg.carry_sensor == "none" else
                          "comprobando pose inicial y carga")
                self.announce("estabilizando", detail)
                return
            if self.cfg.require_lidar_for_reverse and rear <= self.cfg.rear_clearance_m:
                self.abort(f"obstáculo trasero a {rear:.3f} m del borde")
                return
            self.carry_check(self.retreat_start-forward, scan, points)
            # commanded backwards but the wheels do not turn: something holds the robot
            # (in the simulation: the lifted box against the shelf above). Said once,
            # so the log shows it; the phase limit still ends the pick.
            if abs(speed) > .005:
                self.back_still_since = None
            elif self.back_still_since is None:
                self.back_still_since = now
            elif now-self.back_still_since > 2. and not self.stall_warned:
                self.stall_warned = True
                self.get_logger().warning(
                    f"regresando: la base no se mueve ({forward*100:.1f} cm por regresar): "
                    "algo la detiene, ¿la caja levantada choca con el estante de arriba?")
            if not self.finished:
                self.drive_unstuck(-min(self.cfg.max_reverse_speed_mps, max(self.cfg.min_reverse_speed_mps, 1.4*forward)),
                                   straight, speed, forward)
        else:
            self.drive_command()
            if abs(forward) > .012 or abs(lateral) > .012 or abs(heading) > math.radians(4):
                self.abort("pose final fuera de tolerancia")
                return
            self.carry_check(self.retreat_start-forward, scan, points)
            if self.finished:
                return
            if self.settled(abs(speed) <= .008, .35):
                if self.cfg.carry_sensor != "none" and (
                        not self.load_confirmed or now-self.last_carry_echo > .8):
                    self.abort("regresó sin confirmación reciente de carga")
                else:
                    if self.completion_check is not None:
                        self.completion_check()
                    detail = ("regresó al inicio por odometría; carga no verificada"
                              if self.cfg.carry_sensor == 'none' else
                              f"regresó al inicio; carga confirmada por {self.cfg.carry_sensor}")
                    self.announce("completado", detail)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON con dimensiones medidas del robot")
    parser.add_argument("--level", choices=("floor", "first", "measured"), required=True)
    parser.add_argument("--support-height-mm", type=float,
                        help="Meta de horquillas en modo tres casos; apoyo medido en modo anterior")
    parser.add_argument("--expected-forward-m", type=float,
                        help="Distancia reciente validada por real_pick_trial en modo clásico")
    parser.add_argument("--execute", action="store_true", help="Autoriza comandos de base y elevador")
    parser.add_argument("--wait-for-ready", action="store_true",
                        help="Espera Ready Pick Up en pick_back_real/command antes de empezar")
    ros_args = sys.argv if argv is None else ["pick_back_real", *argv]
    args = parser.parse_args(remove_ros_args(ros_args)[1:])
    if args.wait_for_ready and not args.execute:
        parser.error("--wait-for-ready requiere --execute")
    try:
        cfg = PickConfig.load(args.config)
        if args.level == 'measured':
            if (cfg.face_source != 'classical' or args.support_height_mm is None or
                    not math.isfinite(args.support_height_mm) or args.support_height_mm < 0):
                raise ValueError('--level measured requiere altura finita y cara clásica')
            if cfg.camera_case_heights_mm is not None:
                if cfg.case_for_height_mm(args.support_height_mm) is None:
                    goals = ', '.join(f'{case}={height:g}' for case, height in
                                      cfg.camera_case_heights_mm.items())
                    raise ValueError(f'la meta debe ser una de {goals} mm en modo tres casos')
                level = args.support_height_mm
            else:
                level = (cfg.floor_level_mm if floor_support_valid(args.support_height_mm)
                         else args.support_height_mm)
        else:
            if args.support_height_mm is not None:
                raise ValueError('--support-height-mm requiere --level measured')
            level = cfg.floor_level_mm if args.level == "floor" else cfg.first_level_mm
        cfg.insert_height_mm(level)
        if args.expected_forward_m is not None and (
                cfg.face_source != 'classical' or args.level not in ('floor', 'measured') or
                not math.isfinite(args.expected_forward_m) or
                not cfg.min_pick_distance_m <= args.expected_forward_m <= cfg.max_pick_distance_m):
            raise ValueError('--expected-forward-m requiere cara clásica y distancia válida')
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = PhysicalPickBack(cfg, level, args.execute, wait_for_ready=args.wait_for_ready,
                            expected_forward_m=args.expected_forward_m,
                            expected_support_mm=args.support_height_mm)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    interrupted = False

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    try:
        while rclpy.ok() and not node.finished and not interrupted:
            executor.spin_once(timeout_sec=.04)
            node.tick()
        if interrupted:
            node.abort("cancelado por operador")
        return 130 if interrupted else 0 if node.phase in ("diagnostico", "completado") else 1
    finally:
        # wall time here: the sim clock may already have stopped when this process ends
        deadline = time.monotonic() + (2. if node.stop_future is not None else .3)
        while rclpy.ok() and time.monotonic() < deadline:
            node.drive_command()
            executor.spin_once(timeout_sec=.04)
            if node.stop_future is not None and node.stop_future.done():
                break
        if node.stop_future is not None:
            if not node.stop_future.done():
                node.get_logger().error("La parada del elevador no recibió respuesta")
            elif not node.stop_future.result().success:
                node.get_logger().error("La parada del elevador fue rechazada")
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
