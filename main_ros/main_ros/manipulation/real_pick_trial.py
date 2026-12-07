"""Three-case forklift trial controlled through /forklift/trial/command.

With --execute, the node waits for PICK after a recent visual case, inserts
using the fixed fork-tip gap and odometry, lifts, returns and waits for DROP.
After deposit, it backs the forks out under odometry control. STOP cancels
active motion and RESET rearms after a completed attempt.
"""

import argparse
from dataclasses import replace
import json
import math
import signal
import sys
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Transform, Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from warehouse_msgs.action import PickBox, SetDownBox

from .control_forklift.classical_face import measure_classical_distance, measure_classical_face
from .control_forklift.pick_geometry import (PickConfig, image_to_bgr, pose_matrix,
                                             rear_clearance, stamp_seconds, yaw)
from .real_pick_trial_core import (BoxMeasure, StableBox, StableClassicalFace, StableFloorFace, StableVisionFace, camera_intrinsics,
                                   choose_level, classify_trial_support,
                                   detector_frame_is_fresh, floor_face_plausible,
                                   measure_box, return_error,
                                   snapshot_unchanged)


class RealPickTrial(Node):
    DROP_BACKOFF_M = .20  # Matches restock Settings.back_off for a floor deposit.
    READY_HOLD_S = 15.0

    def __init__(self, cfg, floor_z_mm, execute, detector_image_topic, auto_face=False):
        super().__init__('real_pick_trial')
        self.cfg, self.floor_z_mm, self.execute = cfg, floor_z_mm, execute
        self.classical = cfg.face_source == 'classical'
        if auto_face and not self.classical:
            raise ValueError('--auto-face requiere face_source=classical')
        self.auto_face = auto_face
        self.assumed_floor = False
        self.detector_image_topic = detector_image_topic
        self.stage = 'WAIT_SENSORS'
        self.samples, self.received = {}, {}
        self.last_detector_stamp = -1.0
        self.measurements = StableBox()
        self.classical_faces = StableClassicalFace(first_level_mm=cfg.first_level_mm)
        self.floor_faces = StableFloorFace()
        self.vision_faces = StableVisionFace()
        self.last_case_label = None
        self.last_backup_at = 0.0
        self.backup_support_mm = None
        self.measurement = self.level = self.origin = None
        self.live_face = None
        self.live_face_at = 0.0
        self.live_face_error = 'esperando imagen y calibración de cámara'
        self.live_assumed_floor = False
        self.snapshot_pose = self.snapshot_ir_mm = self.measurement_at = None
        self.last_classical_scan_at = 0.0
        self.ready_at = None
        self.ready_requested = False
        self.pick_pending_at = None
        self.requested_level = None
        self.goal_future = self.goal_handle = self.result_future = None
        self.has_box = False
        self.drop_state = 'IDLE'
        self.drop_phase = ''
        self.drop_detail = ''
        self.drop_goal_future = self.drop_handle = self.drop_result_future = None
        self.drop_cancel_requested = False
        self.drop_origin = None
        self.drop_backed_m = 0.0
        self.drop_started_at = None
        self.drop_still_at = None
        self.pick_phase = ''
        self.last_report = 0.0
        self.last_detail = ''
        self.action = ActionClient(self, PickBox, '/forklift/pick_box')
        self.drop_action = ActionClient(self, SetDownBox, '/forklift/set_down_box')
        self.drop_drive = self.create_publisher(Twist, '/cmd_vel_in', 10)
        self.drop_stop_client = self.create_client(Trigger, '/forklift/stop')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.status_pub = self.create_publisher(String, '/forklift/trial/status', 10)
        self.detector_enable_pub = self.create_publisher(Bool, '/box_target/enable', 10)
        self.last_enable_sent = 0.0
        self.detector_enabled = None
        if self.classical:
            self.create_subscription(Image, detector_image_topic,
                                     lambda m: self.receive('image', m), qos_profile_sensor_data)
        else:
            self.create_subscription(String, '/box_target/target',
                                     lambda m: self.receive('box', m), 10)
        self.create_subscription(CameraInfo, cfg.camera_info_topic,
                                 lambda m: self.receive('camera', m), qos_profile_sensor_data)
        self.create_subscription(Odometry, cfg.odom_topic,
                                 lambda m: self.receive('odom', m), qos_profile_sensor_data)
        if cfg.require_lidar_for_reverse or cfg.require_lidar_for_forward:
            self.create_subscription(LaserScan, cfg.scan_topic,
                                     lambda m: self.receive('scan', m), qos_profile_sensor_data)
        if cfg.camera_case_heights_mm is not None:
            self.create_subscription(String, '/forklift/support_case',
                                     lambda m: self.receive('support_case', m), 10)
        for kind, topic in ((Float64, 'forklift/ir1_distance_mm'),
                            (String, 'forklift/ir1_state'),
                            (Float64, 'forklift/current_height_mm'),
                            (String, 'forklift/state')):
            if cfg.camera_case_heights_mm is not None and topic.startswith('forklift/ir'):
                continue
            self.create_subscription(kind, topic, lambda m, key=topic: self.receive(key, m), 10)
        self.create_subscription(String, '/forklift/trial/command', self.on_command, 10)
        self.create_timer(.2, self.tick)
        self.publish('WAIT_SENSORS', ('Esperando cámara, caso visual, odometría y elevador'
                                      if cfg.camera_case_heights_mm is not None else
                                      'Esperando cámara, odometría y elevador' if self.classical else
                                      'Esperando detector, cámara, IR, odometría y elevador'))

    def enable_detector(self, enabled):
        if self.classical:
            return
        now = time.monotonic()
        if self.detector_enabled != enabled or now-self.last_enable_sent > 1.0:
            self.detector_enable_pub.publish(Bool(data=enabled))
            self.detector_enabled, self.last_enable_sent = enabled, now

    def snapshot_valid(self):
        odom = self.fresh('odom', .8)
        lift = self.fresh('forklift/state', .8)
        # A moving box does not change wheel odometry. Classical observations
        # therefore need a recent *successful* image measurement, not merely
        # a fresh image from the camera.
        if self.classical:
            max_age = ((30.0 if self.ready_requested else self.READY_HOLD_S)
                       if self.stage == 'READY' else 3.0)
        else:
            max_age = 15.0
        if (self.snapshot_pose is None or self.measurement_at is None
                or time.monotonic()-self.measurement_at > max_age
                or any(v is None for v in (odom, lift))):
            return False
        if (lift.data not in ('READY_STOPPED', 'ARRIVED')
                or abs(odom.twist.twist.linear.x) > .005
                or abs(odom.twist.twist.angular.z) > .03):
            return False
        if self.cfg.camera_case_heights_mm is not None and self.level is not None:
            case = self.fresh('support_case', 2.5)
            if case is None or case.data.strip() != self.level:
                return False
        try:
            if self.classical:
                distance, heading = return_error(self.snapshot_pose, self.pose(odom))
                image = self.fresh('image', .8)
                now_ros = self.get_clock().now().nanoseconds * 1e-9
                return (image is not None and
                        detector_frame_is_fresh(now_ros, stamp_seconds(image.header.stamp), 0) and
                        distance <= .01 and heading <= math.radians(2))
            ir = self.fresh('forklift/ir1_distance_mm', .65)
            ir_state = self.fresh('forklift/ir1_state', .65)
            if ir is None or ir_state is None or ir_state.data != 'OK':
                return False
            return snapshot_unchanged(self.snapshot_pose, self.pose(odom),
                                      self.snapshot_ir_mm, float(ir.data))
        except ValueError:
            return False

    def clear_measurement(self):
        self.measurements.clear()
        self.classical_faces.clear()
        self.floor_faces.clear()
        self.vision_faces.clear()
        self.measurement = self.level = None
        self.assumed_floor = False
        self.snapshot_pose = self.snapshot_ir_mm = self.measurement_at = None
        self.pick_pending_at = None

    def ready_remaining(self):
        if self.stage != 'READY' or self.ready_at is None:
            return 0.0
        return max(0.0, self.READY_HOLD_S - (time.monotonic() - self.ready_at))

    def request_pickup(self):
        """Keep a chosen READY visible while the lift finishes its zero command."""
        if self.stage == 'READY':
            self.ready_requested = True

    def receive(self, key, msg):
        self.samples[key] = msg
        self.received[key] = time.monotonic()
        if key == 'support_case':
            label = msg.data.strip()
            if label != self.last_case_label:
                self.last_case_label = label
                if (not self.has_box and self.drop_state == 'IDLE' and
                        self.stage not in ('PICKING', 'CANCELING')):
                    self.clear_measurement()
                    self.publish('WAIT_SENSORS', 'Caso visual cambió; midiendo de nuevo')
            return
        if key == 'box':
            self.process_box(msg)
        elif key == 'image':
            self.process_image(msg, force=self.pick_pending_at is not None)

    def process_image(self, image, force=False):
        now = time.monotonic()
        if self.stage == 'READY' and not self.ready_requested and self.ready_remaining() <= 0 and not force:
            self.clear_measurement()
            self.publish('WAIT_SENSORS', 'READY venció tras 15 s; buscando imagen nueva')
        if not force and now - getattr(self, 'last_classical_scan_at', 0.0) < .4:
            return False
        self.last_classical_scan_at = now
        # Diagnóstico visual independiente de elevador, odometría, IR y permiso R.
        try:
            stamp = stamp_seconds(image.header.stamp)
            now_ros = self.get_clock().now().nanoseconds * 1e-9
            if stamp <= self.last_detector_stamp or not detector_frame_is_fresh(now_ros, stamp, 0):
                raise ValueError('sin imagen nueva de cámara')
            self.last_detector_stamp = stamp
            frame = image_to_bgr(image)
            assumed_floor = False
            if self.cfg.fixed_pallet_gap_m is not None:
                case = self.fresh('support_case', 2.5)
                if case is None or self.cfg.case_height_mm(case.data.strip()) is None:
                    raise ValueError('esperando caso visual PISO/RACK/PLATAFORMA')
                value = BoxMeasure(0.0, 0.0, self.cfg.fixed_pick_forward_m(),
                                   0.0, self.cfg.box_width_m)
                self.backup_support_mm = None
            else:
                camera = self.fresh('camera', 10.0)
                if camera is None:
                    raise ValueError('esperando camera_info reciente')
                if (camera.header.frame_id != image.header.frame_id or
                        (camera.width, camera.height) != (image.width, image.height)):
                    raise ValueError('camera_info no corresponde a la imagen')
                rectified = self.detector_image_topic.endswith('/image_rect')
                if not rectified and any(camera.d):
                    frame = cv2.undistort(frame, np.asarray(camera.k, float).reshape(3, 3),
                                          np.asarray(camera.d, float))
                intrinsic = camera_intrinsics(camera, rectified)
                camera_pose = self.camera_pose(camera.header.frame_id)
            if (self.cfg.fixed_pallet_gap_m is None and
                    self.cfg.camera_case_heights_mm is not None):
                value, _ = measure_classical_distance(frame, intrinsic, camera_pose, self.cfg)
                if now - self.last_backup_at >= 1.0:
                    self.last_backup_at = now
                    try:
                        backup, _ = measure_classical_face(frame, intrinsic, camera_pose,
                                                           self.cfg, require_feet=True)
                        self.backup_support_mm = backup.support_z_mm
                    except (ValueError, cv2.error):
                        self.backup_support_mm = None
                value = replace(value, support_z_mm=self.backup_support_mm)
            elif self.cfg.fixed_pallet_gap_m is None:
                try:
                    value, _ = measure_classical_face(frame, intrinsic, camera_pose, self.cfg)
                except ValueError as exc:
                    if not self.auto_face or str(exc) != 'No se ve la base azul del pallet en tres zonas':
                        raise
                    value, _ = measure_classical_face(frame, intrinsic, camera_pose, self.cfg,
                                                      require_feet=False)
                    if not floor_face_plausible(value, self.cfg.pallet_height_mm):
                        raise ValueError('altura de apoyo sin confirmar; rack requiere base azul visible')
                    assumed_floor = True
            self.live_face = value
            self.live_face_at = now
            self.live_face_error = ''
            self.live_assumed_floor = assumed_floor
        except (AttributeError, ValueError, TypeError, cv2.error) as exc:
            self.live_face_error = str(exc)
            self.last_detail = self.live_face_error
            if getattr(self, 'measurement', None) is not None and not self.snapshot_valid():
                self.clear_measurement()
            return False

        # La medición para mover el robot conserva sus requisitos de seguridad.
        if self.has_box or self.drop_state != 'IDLE' or self.stage in ('PICKING', 'CANCELING'):
            return False
        if self.stage == 'READY' and (self.ready_remaining() > 0 or self.ready_requested) and not force:
            return False
        if self.measurement is not None and not self.snapshot_valid():
            self.clear_measurement()
        try:
            odom = self.fresh('odom', .8)
            lift = self.fresh('forklift/state', .8)
            if odom is None or lift is None:
                raise ValueError('esperando odometría y elevador recientes para habilitar R')
            if lift.data not in ('READY_STOPPED', 'ARRIVED'):
                raise ValueError(f'elevador={lift.data}; visión disponible, R bloqueada')
            if abs(odom.twist.twist.linear.x) > .005 or abs(odom.twist.twist.angular.z) > .03:
                raise ValueError('esperando robot detenido para habilitar R')
            if (self.cfg.fixed_pallet_gap_m is None and
                    not self.cfg.min_pick_distance_m <= value.forward_m <= self.cfg.max_pick_distance_m):
                raise ValueError(f'distancia {value.forward_m:.3f} m fuera de ventana de toma')
            if self.cfg.camera_case_heights_mm is None and not assumed_floor and value.support_z_mm is None:
                raise ValueError('sin altura de apoyo del pallet')
            if (self.cfg.fixed_pallet_gap_m is None and
                    abs(value.lateral_m) > self.cfg.max_lateral_error_m):
                raise ValueError(f'caja desalineada {value.lateral_m*1000:+.0f} mm')
            now = time.monotonic()
            pose = self.pose(odom)
            if self.cfg.camera_case_heights_mm is not None:
                self.classical_faces.clear()
                self.floor_faces.clear()
                value = self.vision_faces.add(now, pose, value,
                                              self.cfg.observation_spread_m)
                if value is None:
                    what = ('caso visual' if self.cfg.fixed_pallet_gap_m is not None
                            else 'distancia')
                    self.last_detail = (f'confirmando {what} con '
                                        f'{len(self.vision_faces.samples)}/{self.vision_faces.count} imágenes')
                    return False
            elif assumed_floor:
                self.classical_faces.clear()
                value = self.floor_faces.add(now, pose, value, self.cfg.observation_spread_m)
                if value is None:
                    self.last_detail = (f'confirmando cara en piso con '
                                        f'{len(self.floor_faces.samples)}/{self.floor_faces.count} imágenes')
                    return False
            else:
                self.floor_faces.clear()
                value = self.classical_faces.add(now, pose, value,
                                                 self.cfg.observation_spread_m)
                if value is None:
                    self.last_detail = (f'confirmando altura con '
                                        f'{len(self.classical_faces.samples)}/'
                                        f'{self.classical_faces.count} lecturas válidas')
                    if self.measurement is not None:
                        self.measurements.clear()
                        self.measurement = self.level = None
                        self.snapshot_pose = self.snapshot_ir_mm = self.measurement_at = None
                        self.pick_pending_at = None
                        self.publish('WAIT_SENSORS', self.last_detail)
                    return False
            self.measurements.add(now, value)
            self.measurement = value
            self.snapshot_pose = pose
            self.measurement_at = now
            self.assumed_floor = assumed_floor
            self.last_detail = ''
            if force and self.stage == 'READY':
                self.ready_at = now
            self.tick()
            if self.pick_pending_at is not None:
                self.dispatch_pick()
            return True
        except (ValueError, TypeError, cv2.error) as exc:
            # A bad image does not erase matching valid images already gathered.
            # Missing/stale robot state still invalidates the snapshot.
            if self.measurement is not None and not self.snapshot_valid():
                self.clear_measurement()
            self.last_detail = str(exc)
            return False

    def fresh(self, key, age):
        return self.samples.get(key) if time.monotonic()-self.received.get(key, -1e9) <= age else None

    def camera_pose(self, frame):
        if not frame:
            raise ValueError('camera_info sin frame_id')
        try:
            return pose_matrix(self.tf_buffer.lookup_transform(self.cfg.base_frame, frame,
                                                                 Time()).transform)
        except TransformException:
            pass
        pose = (self.cfg.static_transforms or {}).get(frame)
        if pose is None:
            raise ValueError(f'falta la transformación de cámara para {frame} en el JSON')
        transform = Transform()
        transform.translation.x, transform.translation.y, transform.translation.z = pose['translation']
        (transform.rotation.x, transform.rotation.y,
         transform.rotation.z, transform.rotation.w) = pose['rotation']
        return pose_matrix(transform)

    def pose(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        value = (float(p.x), float(p.y), float(yaw(q)))
        if not all(map(math.isfinite, value)):
            raise ValueError('odometría inválida')
        return value

    def process_box(self, msg):
        if self.stage in ('MEASURED', 'READY', 'PICKING', 'RETURNED', 'ERROR', 'CANCELING'):
            return
        try:
            box = json.loads(msg.data)
            stamp = float(box.get('stamp', 0))
            now_ros = self.get_clock().now().nanoseconds*1e-9
            if (not box.get('found') or stamp <= self.last_detector_stamp
                    or not detector_frame_is_fresh(now_ros, stamp, float(box.get('ms', 0)))):
                raise ValueError('sin detección nueva de caja')
            self.last_detector_stamp = stamp
            if box.get('touches') and any(box['touches'].values()):
                raise ValueError('caja recortada por el borde de la imagen')
            camera = self.fresh('camera', 10.0)
            odom = self.fresh('odom', .8)
            ir = self.fresh('forklift/ir1_distance_mm', .65)
            ir_state = self.fresh('forklift/ir1_state', .65)
            lift = self.fresh('forklift/state', .8)
            if any(value is None for value in (camera, odom, ir, ir_state, lift)):
                raise ValueError('esperando camera_info, odometría, IR y elevador recientes')
            if ir_state.data != 'OK' or lift.data not in ('READY_STOPPED', 'ARRIVED'):
                raise ValueError(f'IR={ir_state.data}; elevador={lift.data}')
            if abs(odom.twist.twist.linear.x) > .005 or abs(odom.twist.twist.angular.z) > .03:
                raise ValueError('esperando robot detenido')
            if (camera.width, camera.height) != tuple(box['frame']):
                raise ValueError('camera_info no corresponde a la imagen del detector')
            pose = self.camera_pose(camera.header.frame_id)
            intrinsics = camera_intrinsics(camera,
                                           self.detector_image_topic == '/camera/image_rect')
            value = measure_box(box['box'], box['frame'], intrinsics,
                                pose, float(ir.data), self.cfg.ir1_forward_offset_m)
            if not (self.cfg.min_pick_distance_m <= value.forward_m <= self.cfg.max_pick_distance_m):
                raise ValueError(f'distancia {value.forward_m:.3f} m fuera de ventana de toma')
            if abs(value.width_m-self.cfg.box_width_m) > self.cfg.box_width_tolerance_m:
                raise ValueError(f'ancho estimado {value.width_m*1000:.0f} mm distinto al esperado')
            if abs(value.lateral_m) > self.cfg.max_lateral_error_m:
                raise ValueError(f'caja desalineada {value.lateral_m*1000:+.0f} mm')
            if not 85 <= value.height_mm <= 150:
                raise ValueError(f'altura estimada {value.height_mm:.0f} mm; bordes incompletos')
            self.measurements.add(time.monotonic(), value)
            self.snapshot_pose = self.pose(odom)
            self.snapshot_ir_mm = float(ir.data)
            self.measurement_at = time.monotonic()
            self.last_detail = ''
            self.tick()
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.clear_measurement()
            self.last_detail = str(exc)

    def tick(self):
        if self.drop_state in ('BACKING', 'SETTLING'):
            self.advance_drop_back()
            return
        if self.stage in ('PICKING', 'RETURNED', 'ERROR', 'CANCELING', 'CARRYING',
                          'DROP_LOWERING', 'DROP_CANCELING', 'DROP_ERROR',
                          'DROP_BACK_FAILED', 'DROPPED'):
            self.enable_detector(False)
            if (self.classical and self.stage in ('RETURNED', 'ERROR') and
                    self.measurement is not None and not self.snapshot_valid()):
                self.clear_measurement()
            return
        now = time.monotonic()
        if self.pick_pending_at is not None and now-self.pick_pending_at > 8.0:
            self.pick_pending_at = None
            self.requested_level = None
            self.ready_requested = False
            self.clear_measurement()
            self.publish('WAIT_SENSORS', 'R: no llegaron lecturas válidas concordantes en 8 s')
        if self.stage == 'READY' and not self.ready_requested and self.ready_remaining() <= 0:
            self.clear_measurement()
            self.publish('WAIT_SENSORS', 'READY venció tras 15 s; buscando imagen nueva')
        if self.measurement is not None and not self.snapshot_valid():
            self.clear_measurement()
            self.publish('WAIT_SENSORS', 'Medición vencida o cambió base/caso/elevador; buscando de nuevo')
        value = self.measurement or self.measurements.value(now)
        if value is None:
            self.enable_detector(True)
            if self.stage != 'WAIT_SENSORS':
                self.publish('WAIT_SENSORS', 'Esperando una detección completa y sensores recientes')
            elif now-self.last_report > 5.0 and self.last_detail:
                self.get_logger().info('Esperando: ' + self.last_detail)
                self.last_report = now
            return
        self.measurement = value
        self.enable_detector(False)
        floor_z = 0. if self.classical else self.floor_z_mm
        support = value.support_z_mm if self.classical else value.bottom_z_mm
        if self.cfg.camera_case_heights_mm is not None:
            case = self.fresh('support_case', 2.5)
            label = case.data.strip() if case is not None else None
            target_height = self.cfg.case_height_mm(label)
            self.level = label if target_height is not None else None
            height_limit = '' if self.level is not None else '; esperando PISO/RACK/PLATAFORMA'
        elif self.classical:
            try:
                if self.assumed_floor:
                    if not floor_face_plausible(value, self.cfg.pallet_height_mm):
                        raise ValueError('cara elevada sin apoyo confirmado')
                    classified = ('floor', 0.0)
                else:
                    if support is None or not math.isfinite(support):
                        raise ValueError('altura de apoyo no medida')
                    classified = classify_trial_support(
                        support, value.support_visual, self.cfg.first_level_mm)
                    if classified is None:
                        raise ValueError('apoyo fuera de 0/20/50 mm o sin confirmación visual')
                self.level, target_support = classified
                self.cfg.insert_height_mm(target_support)
                height_limit = ''
            except ValueError as exc:
                self.level = None
                height_limit = f'; {exc}'
        else:
            self.level = (choose_level(support, floor_z, self.cfg.first_level_mm)
                          if floor_z is not None else None)
            height_limit = ''
        support_detail = 'sin medir' if support is None else f'{support:.1f} mm'
        if self.assumed_floor:
            support_detail += ' (piso supuesto; altura no medida)'
        if self.classical and self.cfg.camera_case_heights_mm is None:
            support_detail += f'; visual={value.support_visual or "sin marca"}'
            if self.level == 'black_base' and value.support_visual is None:
                support_detail += ' (base negra inferida por altura)'
        if self.cfg.camera_case_heights_mm is not None:
            goal_text = f'{target_height:.1f} mm' if target_height is not None else '--'
            lift_text = (f'+{self.cfg.lift_travel_for_height_mm(target_height):.1f} mm'
                         if target_height is not None else '--')
            distance_text = ('separación fija punta-pallet' if
                             self.cfg.fixed_pallet_gap_m is not None else
                             'distancia cámara')
            distance_cm = (self.cfg.fixed_pallet_gap_m if
                           self.cfg.fixed_pallet_gap_m is not None else
                           value.forward_m) * 100
            lateral_text = ('' if self.cfg.fixed_pallet_gap_m is not None else
                            f'lateral={value.lateral_m*1000:+.0f} mm; ')
            backup_text = ('geometría respaldo desactivada' if
                           self.cfg.fixed_pallet_gap_m is not None else
                           f'altura visual respaldo={support_detail}')
            detail = (f'caso={self.level or "SIN_CLASIFICAR"}; '
                      f'horquillas={goal_text}; '
                      f'levantamiento={lift_text}; '
                      f'{distance_text}={distance_cm:.1f} cm; '
                      f'{lateral_text}'
                      f'{backup_text}'
                      f'{height_limit}')
        else:
            detail = (f'caja={value.height_mm:.1f} mm; apoyo Z={support_detail}; '
                      f'borde franjas Z={value.bottom_z_mm:.1f} mm; '
                      f'distancia={value.forward_m*100:.1f} cm; '
                      f'lateral={value.lateral_m*1000:+.0f} mm; '
                      f'nivel={self.level or "sin decidir"}{height_limit}')
        if self.classical and self.level is not None and self.cfg.camera_case_heights_mm is None:
            detail += f'; objetivo apoyo={target_support:.1f} mm; '
            detail += f'horquillas={self.cfg.insert_height_mm(target_support):.1f} mm'
        if self.classical:
            detail += f'; imagen validada hace {now - self.measurement_at:.1f} s'
        desired = 'READY' if self.level is not None else 'MEASURED'
        if self.stage != desired or now-self.last_report > 5.0:
            self.publish(desired, detail)
            self.last_report = now

    def publish(self, stage, detail):
        if stage == 'READY' and self.stage != 'READY':
            self.ready_at = time.monotonic()
        elif stage != 'READY':
            self.ready_at = None
            self.ready_requested = False
        self.stage = stage
        if stage.startswith('DROP_') or stage == 'DROPPED':
            self.drop_detail = detail
        self.status_pub.publish(String(data=json.dumps({'state': stage, 'detail': detail,
                                                       'has_box': self.has_box,
                                                       'drop_state': self.drop_state},
                                                       ensure_ascii=False)))
        self.get_logger().info(f'{stage}: {detail}')

    def on_command(self, msg):
        command = msg.data.strip().upper()
        if command == 'RESET':
            problem = self.rearm()
            if problem is not None:
                self.publish(self.stage, 'RESET bloqueado: ' + problem)
            return
        if command in ('DROP', 'DROP DOWN'):
            self.begin_drop()
            return
        if command == 'STOP' and self.drop_state in ('LOWERING', 'BACKING', 'SETTLING'):
            self.cancel_drop()
            return
        if command == 'STOP' and self.stage == 'PICKING':
            self.cancel()
            return
        if command not in ('PICK', 'READY PICK UP'):
            return
        if not self.execute or self.stage != 'READY':
            self.publish(self.stage, f'PICK bloqueado: estado {self.stage}')
            return
        if self.classical:
            self.pick_pending_at = time.monotonic()
            self.requested_level = self.level
            image = self.fresh('image', .8)
            if image is not None and stamp_seconds(image.header.stamp) > self.last_detector_stamp:
                self.process_image(image, force=True)
            else:
                self.get_logger().info('R: esperando imagen nueva y caso visual confirmado')
            return
        self.dispatch_pick()

    def dispatch_pick(self):
        if self.stage != 'READY':
            return
        if self.classical and (self.pick_pending_at is None or self.measurement_at is None or
                               time.monotonic()-self.measurement_at > .5):
            return
        if self.measurement is None or self.level is None or not self.snapshot_valid():
            self.clear_measurement()
            self.publish('WAIT_SENSORS', 'La medición cambió o venció; buscando de nuevo')
            return
        if self.classical and self.requested_level != self.level:
            self.pick_pending_at = None
            self.requested_level = None
            self.clear_measurement()
            self.publish('WAIT_SENSORS', 'R: el nivel cambió en la nueva imagen')
            return
        odom = self.fresh('odom', .8)
        if odom is None or not self.action.server_is_ready():
            self.publish('WAIT_SENSORS', 'Odometría o servidor PickBox no disponible')
            return
        self.origin = self.pose(odom)
        goal = PickBox.Goal()
        goal.box_id = 'real_pick_trial'
        if self.cfg.camera_case_heights_mm is not None:
            goal.level = PickBox.Goal.LEVEL_MEASURED
            case = self.fresh('support_case', 2.5)
            height = self.cfg.case_height_mm(case.data.strip() if case is not None else None)
            if case is None or case.data.strip() != self.level or height is None:
                self.clear_measurement()
                self.publish('WAIT_SENSORS', 'R: caso visual no confirmado')
                return
            goal.support_height_mm = float(height)
        elif self.classical and not self.assumed_floor:
            goal.level = PickBox.Goal.LEVEL_MEASURED
            classified = classify_trial_support(
                self.measurement.support_z_mm, self.measurement.support_visual,
                self.cfg.first_level_mm)
            if classified is None or classified[0] != self.level:
                self.clear_measurement()
                self.publish('WAIT_SENSORS', 'R: apoyo sin confirmar en la nueva imagen')
                return
            goal.support_height_mm = classified[1]
        else:
            goal.level = (PickBox.Goal.LEVEL_FLOOR if self.level == 'floor' else
                          PickBox.Goal.LEVEL_1)
        goal.distance = float(self.cfg.fixed_pick_forward_m() if
                              self.cfg.fixed_pallet_gap_m is not None else
                              self.measurement.forward_m)
        self.pick_pending_at = None
        self.requested_level = None
        self.pick_phase = 'enviando meta a PickBox'
        self.publish('PICKING', f'Enviando PickBox nivel={self.level}; '
                 f'horquillas={goal.support_height_mm:.1f} mm; '
                 f'levantamiento=+{self.cfg.lift_travel_for_height_mm(goal.support_height_mm):.1f} mm; '
                 f'{"distancia fija" if self.cfg.fixed_pallet_gap_m is not None else "distancia visual"}'
                 f'={goal.distance:.3f} m; origen={self.origin}')
        self.goal_future = self.action.send_goal_async(goal, feedback_callback=self.on_feedback)
        self.goal_future.add_done_callback(self.on_goal)

    def on_feedback(self, message):
        self.pick_phase = message.feedback.phase
        self.get_logger().info('Pick: ' + self.pick_phase)

    def on_goal(self, future):
        try:
            self.goal_handle = future.result()
            if not self.goal_handle.accepted:
                self.publish('ERROR', 'El bridge rechazó PickBox')
                return
            self.result_future = self.goal_handle.get_result_async()
            self.result_future.add_done_callback(self.on_result)
            if self.stage == 'CANCELING':
                self.cancel()
        except Exception as exc:
            self.publish('ERROR', f'No se pudo enviar PickBox: {exc}')

    def on_result(self, future):
        try:
            result = future.result().result
            if not result.success:
                self.publish('ERROR', 'PickBox falló: ' + result.reason)
                return
            # PickBox succeeds after the odometry return.  In camera-case mode
            # there is no sensor that confirms the box remains on the forks.
            self.has_box = True
            odom = self.fresh('odom', .8)
            if odom is None:
                raise ValueError('sin odometría reciente para verificar regreso')
            distance, heading = return_error(self.origin, self.pose(odom))
            if distance > .03 or heading > math.radians(5):
                raise ValueError(f'no regresó al inicio: {distance*100:.1f} cm, '
                                 f'{math.degrees(heading):.1f} grados')
            state = ('toma completada, carga sin verificar' if
                     self.cfg.camera_case_heights_mm is not None else 'caja tomada')
            self.publish('RETURNED', f'{state}; regreso: {distance*100:.1f} cm, '
                         f'{math.degrees(heading):.1f} grados; envía DROP para depositar')
        except Exception as exc:
            self.publish('ERROR', str(exc))

    def rear_room(self, distance_m):
        """Optional LiDAR clearance for legacy trials; the camera case uses odometry."""
        if not self.cfg.require_lidar_for_reverse:
            return math.inf
        scan = self.fresh('scan', .6)
        if scan is None:
            raise ValueError('LiDAR sin barrido reciente')
        stamp = stamp_seconds(scan.header.stamp)
        now_ros = self.get_clock().now().nanoseconds * 1e-9
        if stamp <= 0 or not -.15 <= now_ros - stamp <= .85:
            raise ValueError('sello del LiDAR desfasado')
        try:
            clearance = rear_clearance(scan, self.camera_pose(scan.header.frame_id), self.cfg)
        except (ValueError, TransformException) as exc:
            raise ValueError(f'LiDAR trasero sin TF válido: {exc}') from exc
        if clearance is None:
            raise ValueError('LiDAR sin cobertura trasera')
        required = distance_m + self.cfg.rear_clearance_m
        if clearance <= required:
            raise ValueError(f'atrás libre {clearance*100:.1f} cm; hacen falta '
                             f'{required*100:.1f} cm para salir y conservar margen')
        return clearance

    def drop_distance_remaining(self, odom):
        """Use current odometry when resuming a partly completed retreat."""
        if self.drop_origin is None:
            self.drop_backed_m = 0.0
        else:
            pose = self.pose(odom)
            dx, dy = pose[0] - self.drop_origin[0], pose[1] - self.drop_origin[1]
            along = dx*math.cos(self.drop_origin[2]) + dy*math.sin(self.drop_origin[2])
            self.drop_backed_m = max(0.0, -along)
        return max(0.0, self.DROP_BACKOFF_M - self.drop_backed_m)

    def drop_blocker(self):
        """Explain why the carried box cannot be set on the floor now."""
        if not self.execute:
            return 'falta --execute'
        if self.drop_state in ('LOWERING', 'BACKING', 'SETTLING'):
            return 'depósito en curso'
        if not self.has_box and self.drop_state not in ('BACK_PENDING', 'BACK_FAILED'):
            return 'no hay caja a bordo ni retroceso pendiente'
        odom = self.fresh('odom', .8)
        if odom is None:
            return 'sin odometría reciente'
        if abs(odom.twist.twist.linear.x) > .005 or abs(odom.twist.twist.angular.z) > .03:
            return 'base en movimiento'
        if self.count_subscribers('/cmd_vel_in') < 1:
            return 'base sin receptor de velocidad'
        if self.drop_state in ('BACK_PENDING', 'BACK_FAILED'):
            try:
                self.rear_room(self.drop_distance_remaining(odom))
            except ValueError as exc:
                return str(exc)
            return None
        lift = self.fresh('forklift/state', .8)
        height = self.fresh('forklift/current_height_mm', .8)
        if lift is None or lift.data not in ('READY_STOPPED', 'ARRIVED'):
            return 'elevador sin estado listo reciente'
        if (height is None or not math.isfinite(height.data) or
                (height.data < 5.0 and self.stage != 'DROP_ERROR')):
            return 'elevador sin altura de carga confirmada'
        if not self.drop_action.server_is_ready():
            return 'SetDownBox sin servidor'
        if self.count_publishers('/forklift/target_height_mm'):
            return 'otro publicador controla el elevador'
        try:
            self.rear_room(self.DROP_BACKOFF_M)
        except ValueError as exc:
            return str(exc)
        return None

    def begin_drop(self):
        problem = self.drop_blocker()
        if problem is not None:
            self.last_detail = 'DROP bloqueado: ' + problem
            self.publish(self.stage, self.last_detail)
            return
        if self.drop_state in ('BACK_PENDING', 'BACK_FAILED'):
            self.start_drop_back()
            return
        self.drop_state = 'LOWERING'
        self.drop_cancel_requested = False
        self.drop_phase = 'enviando SetDownBox floor'
        self.publish('DROP_LOWERING', 'Bajando caja al piso con SetDownBox')
        goal = SetDownBox.Goal()
        goal.box_id = 'real_pick_trial'
        goal.where = 'floor'
        self.drop_goal_future = self.drop_action.send_goal_async(
            goal, feedback_callback=self.on_drop_feedback)
        self.drop_goal_future.add_done_callback(self.on_drop_goal)

    def on_drop_feedback(self, message):
        self.drop_phase = message.feedback.phase

    def on_drop_goal(self, future):
        try:
            self.drop_handle = future.result()
            if not self.drop_handle.accepted:
                self.drop_state = 'IDLE'
                self.publish('DROP_ERROR', 'SetDownBox rechazó la meta; caja aún a bordo')
                return
            self.drop_result_future = self.drop_handle.get_result_async()
            self.drop_result_future.add_done_callback(self.on_drop_result)
            if self.stage == 'DROP_CANCELING':
                self.drop_handle.cancel_goal_async()
        except Exception as exc:
            self.drop_state = 'IDLE'
            self.publish('DROP_ERROR', f'No se pudo enviar SetDownBox: {exc}')

    def on_drop_result(self, future):
        try:
            result = future.result().result
            if not result.success:
                self.drop_state = 'IDLE'
                self.publish('DROP_ERROR', 'SetDownBox falló: ' + result.reason +
                             '; comprueba la caja antes de reintentar')
                return
            self.has_box = False
            self.drop_state = 'BACK_PENDING'
            self.drop_origin = None
            self.drop_backed_m = 0.0
            if self.drop_cancel_requested:
                self.drop_state = 'BACK_FAILED'
                self.publish('DROP_BACK_FAILED', 'Caja en piso; retroceso cancelado; envía DROP para salir')
                return
            self.drop_phase = 'caja en piso; iniciando retroceso'
            self.publish('DROP_BACKING', 'Caja en piso; separando horquillas 20 cm')
            self.start_drop_back()
        except Exception as exc:
            self.drop_state = 'IDLE'
            self.publish('DROP_ERROR', f'Resultado SetDownBox desconocido: {exc}')

    def start_drop_back(self):
        problem = self.drop_blocker()
        if problem is not None:
            self.drop_state = 'BACK_FAILED'
            self.publish('DROP_BACK_FAILED', 'Caja en piso; retroceso pendiente: ' + problem)
            return
        odom = self.fresh('odom', .8)
        if self.drop_origin is None:
            self.drop_origin = self.pose(odom)
            self.drop_backed_m = 0.0
        else:
            self.drop_distance_remaining(odom)
        self.drop_state = 'BACKING'
        self.drop_started_at = time.monotonic()
        self.drop_still_at = None
        self.drop_phase = 'retrocediendo 20 cm'
        self.publish('DROP_BACKING', 'Retrocediendo 20 cm para retirar horquillas')

    def stop_drop_back(self, reason):
        self.drop_drive.publish(Twist())
        self.drop_state = 'BACK_FAILED'
        self.drop_phase = reason
        self.publish('DROP_BACK_FAILED', 'Caja en piso; retroceso detenido: ' + reason +
                     '; envía DROP para reintentar')

    def advance_drop_back(self):
        """Back away at the configured trial speed using wheel odometry."""
        now = time.monotonic()
        odom = self.fresh('odom', .6)
        if odom is None or self.drop_origin is None:
            self.stop_drop_back('odometría perdida')
            return
        if self.drop_state == 'SETTLING':
            self.drop_drive.publish(Twist())
            if abs(odom.twist.twist.linear.x) <= .005:
                if self.drop_still_at is None:
                    self.drop_still_at = now
                elif now - self.drop_still_at >= .4:
                    self.drop_state = 'DONE'
                    self.drop_phase = 'caja depositada; horquillas libres'
                    self.publish('DROPPED', 'Caja depositada y horquillas retiradas 20 cm')
            else:
                self.drop_still_at = None
            if self.drop_state == 'SETTLING' and now - self.drop_started_at > 3.0:
                self.stop_drop_back('la base no terminó de detenerse')
            return
        if now - self.drop_started_at > 15.0:
            self.stop_drop_back('retroceso agotó 15 s')
            return
        try:
            pose = self.pose(odom)
            remaining = self.drop_distance_remaining(odom)
            heading_error = (self.drop_origin[2] - pose[2] + math.pi) % (2*math.pi) - math.pi
            if abs(heading_error) > math.radians(6):
                raise ValueError('base giró más de 6°')
            if remaining <= .005:
                self.drop_drive.publish(Twist())
                self.drop_state = 'SETTLING'
                self.drop_started_at = now
                self.drop_still_at = None
                self.drop_phase = 'deteniendo tras retroceso'
                self.publish('DROP_BACKING', 'Retroceso completo; esperando base quieta')
                return
            self.rear_room(remaining)
            cmd = Twist()
            cmd.linear.x = -min(self.cfg.max_reverse_speed_mps,
                                max(self.cfg.min_reverse_speed_mps, 1.4*remaining))
            cmd.angular.z = max(-.4, min(.4, 2.0*heading_error))
            self.drop_drive.publish(cmd)
            self.drop_phase = f'retrocediendo {self.drop_backed_m*100:.1f}/20 cm'
        except ValueError as exc:
            self.stop_drop_back(str(exc))

    def cancel_drop(self):
        if self.drop_state == 'LOWERING':
            self.drop_cancel_requested = True
            if self.drop_handle is not None:
                self.drop_handle.cancel_goal_async()
            if self.drop_stop_client.service_is_ready():
                self.drop_stop_client.call_async(Trigger.Request())
            self.publish('DROP_CANCELING', 'Cancelando SetDownBox; comprueba la caja')
        elif self.drop_state in ('BACKING', 'SETTLING'):
            self.stop_drop_back('cancelado por operador')

    def rearm(self, require_origin=True):
        """Resume continuous observation after a completed attempt, by operator request."""
        if self.has_box or self.drop_state in ('LOWERING', 'BACKING', 'SETTLING',
                                                'BACK_PENDING', 'BACK_FAILED'):
            return 'caja a bordo o retroceso de depósito pendiente; envía DROP'
        if self.stage not in ('ERROR', 'RETURNED', 'DROPPED'):
            return 'espera que termine la toma'
        if self.result_future is not None and not self.result_future.done():
            return 'PickBox aún no terminó'
        if self.origin is not None and require_origin and self.stage != 'DROPPED':
            odom = self.fresh('odom', .8)
            state = self.fresh('forklift/state', .8)
            if odom is None or state is None:
                return 'faltan odometría o estado del elevador recientes'
            try:
                distance, heading = return_error(self.origin, self.pose(odom))
            except ValueError:
                return 'odometría inválida'
            if distance > .03 or heading > math.radians(5):
                return f'base a {distance*100:.1f} cm del origen; retírala primero'
            if state.data not in ('READY_STOPPED', 'ARRIVED'):
                return f'elevador={state.data}'
        self.clear_measurement()
        self.origin = None
        self.goal_future = self.goal_handle = self.result_future = None
        self.pick_phase = ''
        self.drop_state = 'IDLE'
        self.drop_phase = ''
        self.drop_detail = ''
        self.drop_origin = None
        self.drop_backed_m = 0.0
        self.drop_started_at = self.drop_still_at = None
        self.drop_goal_future = self.drop_handle = self.drop_result_future = None
        self.drop_cancel_requested = False
        self.publish('WAIT_SENSORS', 'Reiniciada; esperando una nueva medición visual')
        return None

    def cancel(self):
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.publish('CANCELING', 'Cancelando PickBox; espera parada de base y elevador')
        elif self.goal_future is not None:
            self.publish('CANCELING', 'Esperando aceptación para cancelar PickBox')


def main(argv=None):
    cli = sys.argv if argv is None else ['real_pick_trial', *argv]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='pick JSON instalado en main_ros (config/forklift)')
    parser.add_argument('--floor-z-mm', type=float, help='Referencia antigua; ignorada con cara clásica')
    parser.add_argument('--execute', action='store_true', help='Permite PICK tras validar el caso')
    parser.add_argument('--auto-face', action='store_true',
                        help='Modo clásico anterior; el modo de tres casos usa /forklift/support_case')
    parser.add_argument('--detector-image-topic', default='/camera/image_rect',
                        choices=('/camera/image_rect', '/camera/image_raw'),
                        help='Imagen de cámara: rect usa P; raw usa K de camera_info')
    args = parser.parse_args(remove_ros_args(cli)[1:])
    try:
        cfg = PickConfig.load(args.config)
        if args.auto_face and cfg.face_source != 'classical':
            raise ValueError('--auto-face requiere face_source=classical')
        if args.execute and cfg.face_source != 'classical' and (args.floor_z_mm is None or not math.isfinite(args.floor_z_mm)):
            raise ValueError('--execute requiere --floor-z-mm medido con una caja en el piso')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rclpy.init(args=cli, signal_handler_options=SignalHandlerOptions.NO)
    node = RealPickTrial(cfg, args.floor_z_mm, args.execute, args.detector_image_topic,
                         args.auto_face)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    interrupted = False

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    try:
        while rclpy.ok() and not interrupted:
            executor.spin_once(timeout_sec=.1)
        if interrupted and node.stage in ('PICKING', 'CANCELING'):
            node.cancel()
            deadline = time.monotonic()+6.0
            while rclpy.ok() and time.monotonic() < deadline and node.result_future is None:
                executor.spin_once(timeout_sec=.1)
            while rclpy.ok() and time.monotonic() < deadline and node.stage == 'CANCELING':
                executor.spin_once(timeout_sec=.1)
    finally:
        if rclpy.ok():
            node.enable_detector(False)
            if node.drop_state in ('LOWERING', 'BACKING', 'SETTLING'):
                node.cancel_drop()
                node.drop_drive.publish(Twist())
                deadline = time.monotonic() + 6.0
                while (rclpy.ok() and time.monotonic() < deadline and
                       node.drop_state in ('LOWERING', 'BACKING', 'SETTLING')):
                    executor.spin_once(timeout_sec=.1)
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
