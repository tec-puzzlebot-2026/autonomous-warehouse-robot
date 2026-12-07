"""Live, single-screen monitor and keyboard control for the real pickup trial."""

import argparse
from collections import deque
import curses
import json
import math
import sys
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.logging import LoggingSeverity
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float64, String
from std_srvs.srv import Trigger
from geometry_msgs.msg import Twist

from .control_forklift.pick_geometry import PickConfig, pose_matrix, rear_clearance
from .control_forklift.wait_and_operate import readiness
from .real_pick_trial import RealPickTrial
from .real_pick_trial_core import classify_trial_support
from .trial_dashboard_core import (ZeroCoordinator, forward_progress_m,
                                   ready_blockers, sample_problem)


def stamp_seconds(msg):
    stamp = msg.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


class TrialMonitor(Node):
    """Observe data needed by pick_back without opening hardware or sending motion."""

    def __init__(self, cfg):
        super().__init__('forklift_trial_dashboard')
        self.cfg = cfg
        self.samples = {}
        self.arrivals = {}
        self.times = {}
        self.topic_publishers = {}
        self.graph_at = 0.0
        self.zero_pub = None
        self.zero_ack_at = None
        self.ready_pub = self.create_publisher(String, '/forklift/trial/command', 10)
        self.stop_client = self.create_client(Trigger, '/forklift/stop')
        self.odom_reset_client = self.create_client(Trigger, '/wheel_odometry/reset')
        self.base_stop_pub = self.create_publisher(Twist, '/cmd_vel_in', 10)
        for kind, topic, key, sensor in (
                (Float32, '/VelocityEncL', 'encoder_left', True),
                (Float32, '/VelocityEncR', 'encoder_right', True),
                (LaserScan, cfg.scan_topic, 'scan', True),
                (Float64, '/forklift/current_height_mm', 'height', False),
                (String, '/forklift/state', 'zero_state', False),
                (String, '/forklift/bottom_switch_state', 'switch_d3', False),
                (String, '/forklift/bottom_d5_switch_state', 'switch_d5', False),
                (String, '/forklift/ir2_state', 'ir2_state', False),
                (Float64, '/forklift/ir2_distance_mm', 'ir2', False),
                (String, '/box_target/status', 'detector', False),
                (String, '/pick_back_real/status', 'pick_status', False)):
            if key == 'scan' and not (cfg.require_lidar_for_forward or
                                      cfg.require_lidar_for_reverse or cfg.carry_sensor == 'lidar'):
                continue
            if cfg.camera_case_heights_mm is not None and key in ('ir2_state', 'ir2', 'detector'):
                continue
            self.create_subscription(kind, topic,
                                     lambda msg, name=key: self.receive(name, msg),
                                     qos_profile_sensor_data if sensor else 10)

    def receive(self, key, msg):
        self.samples[key] = msg
        self.arrivals[key] = time.monotonic()
        self.times.setdefault(key, deque(maxlen=30)).append(self.arrivals[key])
        if key == 'zero_state' and msg.data.startswith('GOAL_SENT 0.00 mm'):
            self.zero_ack_at = self.arrivals[key]

    def ensure_zero_publisher(self):
        if self.zero_pub is None:
            self.zero_pub = self.create_publisher(Float64, '/forklift/target_height_mm', 10)
        return self.zero_pub

    def close_zero_publisher(self):
        if self.zero_pub is not None:
            self.destroy_publisher(self.zero_pub)
            self.zero_pub = None

    def rate(self, key):
        times = self.times.get(key)
        if times is None or len(times) < 2 or times[-1] <= times[0]:
            return ''
        return f'{(len(times)-1)/(times[-1]-times[0]):.1f}Hz '

    def graph(self, topics):
        now = time.monotonic()
        if now - self.graph_at >= 1.0:
            self.topic_publishers = {topic: self.count_publishers(topic) for topic in topics}
            self.graph_at = now
        return self.topic_publishers


class Dashboard:
    def __init__(self, cfg, trial, monitor, execute, image_topic, controller_socket):
        self.cfg, self.trial, self.monitor = cfg, trial, monitor
        self.execute, self.image_topic = execute, image_topic
        self.controller_socket = controller_socket
        self.zero = ZeroCoordinator(execute)
        self.reset_state = 'IDLE'
        self.reset_at = None
        self.reset_future = None
        self.reset_odom_at = None
        self.zero_closed_at = None
        self.note = ('Esperando elevador para enviar 0 mm al iniciar' if execute
                     else 'Esperando datos recientes')
        self.pick_status = ''
        self.events = deque(maxlen=4)
        self.events.appendleft(f'{time.strftime("%H:%M:%S")}  Monitor iniciado')
        self.last_stage = trial.stage
        self.last_pick_phase = ''
        self.last_good = {}
        self.controller_checked_at = 0.0
        self.controller_reply = None
        self.controller_error = 'sin respuesta'
        self.health = {}
        self.values = {}
        self.ages = {}
        self.camera_cases = cfg.camera_case_heights_mm is not None
        self.use_lidar = (cfg.require_lidar_for_forward or cfg.require_lidar_for_reverse or
                          cfg.carry_sensor == 'lidar')
        self.required = ('Cámara', 'Encoders', 'Odometría',
                         'Altura', 'Estado elev.', 'Control FPGA', 'Operar',
                         'Bridge', 'Base', 'Mando elev.', 'Parada')
        if cfg.fixed_pallet_gap_m is None:
            self.required += ('Info cámara',)
        if self.camera_cases:
            self.required += ('Caso',)
        if self.use_lidar:
            self.required += ('LiDAR', 'TF LiDAR', 'Detrás')

    def _source(self, key, from_trial):
        obj = self.trial if from_trial else self.monitor
        return obj.samples.get(key), (obj.received if from_trial else obj.arrivals).get(key)

    def _topic(self, name, key, topic, max_age, from_trial=False, stamped=False):
        msg, arrival = self._source(key, from_trial)
        now_mono = time.monotonic()
        stamp = stamp_seconds(msg) if msg is not None and stamped else None
        problem = sample_problem(now_mono, self.monitor.get_clock().now().nanoseconds * 1e-9,
                                 arrival, stamp, max_age,
                                 self.monitor.topic_publishers.get(topic, 0))
        self.health[name] = problem
        self.ages[name] = None if arrival is None else max(0.0, now_mono - arrival)
        return msg

    def _laser_pose(self, frame):
        if not frame:
            raise ValueError('sin frame_id')
        pose = (self.cfg.static_transforms or {}).get(frame)
        if pose is not None:
            from geometry_msgs.msg import Transform
            transform = Transform()
            transform.translation.x, transform.translation.y, transform.translation.z = pose['translation']
            (transform.rotation.x, transform.rotation.y,
             transform.rotation.z, transform.rotation.w) = pose['rotation']
            return pose_matrix(transform)
        transform = self.trial.tf_buffer.lookup_transform(self.cfg.base_frame, frame, Time())
        return pose_matrix(transform.transform)

    def _controller(self):
        now = time.monotonic()
        if now - self.controller_checked_at >= 1.0:
            self.controller_checked_at = now
            try:
                self.controller_reply = readiness(self.controller_socket, timeout=.15)
                self.controller_error = ''
            except (OSError, ConnectionError, RuntimeError, ValueError, KeyError) as exc:
                self.controller_reply = None
                self.controller_error = str(exc)
        status = self.controller_reply
        if status is None:
            self.health['Control FPGA'] = self.controller_error or 'sin controlador'
            self.values['Control FPGA'] = ''
        elif not status.get('telemetry'):
            self.health['Control FPGA'] = 'sin telemetría'
            self.values['Control FPGA'] = ''
        elif not status.get('protocol_current') or not status.get('calibrated'):
            self.health['Control FPGA'] = status.get('reason', 'FPGA sin preparar')
            self.values['Control FPGA'] = ''
        else:
            self.health['Control FPGA'] = None
            self.values['Control FPGA'] = ('ocupado por operar' if status.get('occupied')
                                           else 'telemetría lista')

    def _event(self, message):
        self.events.appendleft(f'{time.strftime("%H:%M:%S")}  {message}')

    def _changes(self):
        if self.trial.stage != self.last_stage:
            self._event(f'Prueba: {self.last_stage} -> {self.trial.stage}')
            self.last_stage = self.trial.stage
        for name in (('Encoders', 'Cámara', 'Odometría', 'Control FPGA',
                      'Operar', 'Bridge', 'Base') +
                     (('Caso',) if self.camera_cases else ('LiDAR', 'Detrás'))):
            good = self.health.get(name) is None
            previous = self.last_good.get(name)
            if previous is not None and previous != good:
                self._event(f'{name}: {"recuperado" if good else self.health[name]}')
            self.last_good[name] = good

    def refresh(self):
        topics = ('/VelocityEncL', '/VelocityEncR',
                            self.image_topic, self.cfg.camera_info_topic,
                            self.cfg.odom_topic,
                            '/forklift/current_height_mm', '/forklift/state',
                            '/forklift/bottom_switch_state',
                            '/forklift/bottom_d5_switch_state',
                            '/forklift/ir1_state', '/forklift/ir2_state',
                            '/box_target/status')
        if self.camera_cases:
            topics = tuple(topic for topic in topics if topic not in
                           ('/forklift/ir1_state', '/forklift/ir2_state', '/box_target/status'))
        if self.use_lidar:
            topics += (self.cfg.scan_topic,)
        if self.camera_cases:
            topics += ('/forklift/support_case',)
        self.monitor.graph(topics)
        image = self._topic('Cámara', 'image', self.image_topic, .8, True, True)
        info = self._topic('Info cámara', 'camera', self.cfg.camera_info_topic, 10, True)
        encoder_left = self._topic('Encoder izq.', 'encoder_left', '/VelocityEncL', .6)
        encoder_right = self._topic('Encoder der.', 'encoder_right', '/VelocityEncR', .6)
        odom = self._topic('Odometría', 'odom', self.cfg.odom_topic, .6, True, True)
        scan = (self._topic('LiDAR', 'scan', self.cfg.scan_topic, .6, False, True)
                if self.use_lidar else None)
        height = self._topic('Altura', 'height', '/forklift/current_height_mm', .8)
        state = self._topic('Estado elev.', 'forklift/state', '/forklift/state', .8, True)
        switch_d3 = self._topic('SW D3', 'switch_d3', '/forklift/bottom_switch_state', .8)
        switch_d5 = self._topic('SW D5', 'switch_d5', '/forklift/bottom_d5_switch_state', .8)
        if not self.camera_cases:
            ir1 = self._topic('IR1', 'forklift/ir1_state', '/forklift/ir1_state', .65, True)
            ir2 = self._topic('IR2', 'ir2_state', '/forklift/ir2_state', .65)
        self.values['Cámara'] = f'{image.width}x{image.height}' if image else ''
        self.values['Info cámara'] = f'{info.width}x{info.height}' if info else ''
        self.health['Encoders'] = (
            'izq: ' + self.health['Encoder izq.'] if self.health['Encoder izq.'] else
            'der: ' + self.health['Encoder der.'] if self.health['Encoder der.'] else None)
        self.ages['Encoders'] = max(self.ages['Encoder izq.'] or 0,
                                    self.ages['Encoder der.'] or 0)
        self.values['Encoders'] = (f'L {encoder_left.data:+.2f} R {encoder_right.data:+.2f}'
                                    if encoder_left is not None and encoder_right is not None else '')
        self.values['Odometría'] = f'v={odom.twist.twist.linear.x:+.3f}m/s' if odom else ''
        self.values['Altura'] = (f'{self.monitor.rate("height")}{height.data:.1f} mm'
                                 if height else '')
        self.values['Estado elev.'] = state.data if state else ''
        self.values['SW D3'] = switch_d3.data if switch_d3 else ''
        self.values['SW D5'] = switch_d5.data if switch_d5 else ''
        if not self.camera_cases:
            self.values['IR1'] = self._ir_value(ir1, 'forklift/ir1_distance_mm', True)
            self.values['IR2'] = self._ir_value(ir2, 'ir2', False)
        if self.camera_cases:
            case = self._topic('Caso', 'support_case', '/forklift/support_case', 2.5, True)
            label = case.data.strip() if case is not None else None
            target = self.cfg.case_height_mm(label)
            if self.health['Caso'] is None and target is None:
                self.health['Caso'] = 'SIN_CLASIFICAR'
            self.values['Caso'] = label or 'esperando'
            self.health['Meta horq.'] = None
            self.values['Meta horq.'] = f'{target:.1f} mm' if target is not None else '--'
            self.ages['Meta horq.'] = self.ages['Caso']
            self.health['Subida'] = None
            self.values['Subida'] = (f'+{self.cfg.lift_travel_for_height_mm(target):.1f} mm'
                                     if target is not None else '--')
            self.ages['Subida'] = None
        else:
            detector = self._topic('Detector', 'detector', '/box_target/status', 2.0)
            self.values['Detector'] = ('opcional en modo clásico' if self.cfg.face_source == 'classical'
                                       else detector.data[:28] if detector is not None else 'esperando')
        if odom is not None and self.health['Odometría'] is None:
            if odom.child_frame_id != self.cfg.base_frame:
                self.health['Odometría'] = f'frame {odom.child_frame_id}'
            elif not math.isfinite(odom.twist.twist.linear.x):
                self.health['Odometría'] = 'velocidad inválida'
        if height is not None and not math.isfinite(height.data):
            self.health['Altura'] = 'lectura inválida'
        if state is not None and state.data.startswith(('FAULT', 'GOAL_NOT_REACHED')):
            self.health['Estado elev.'] = state.data
        self._controller()

        pose = None
        if self.use_lidar:
            frame = scan.header.frame_id if scan is not None else 'laser_frame'
            try:
                pose = self._laser_pose(frame)
                self.health['TF LiDAR'] = None
                self.values['TF LiDAR'] = f'{self.cfg.base_frame} <- {frame}'
            except Exception:
                self.health['TF LiDAR'] = f'sin TF {self.cfg.base_frame} <- {frame}'
                self.values['TF LiDAR'] = ''

        if scan is None or self.health['LiDAR'] is not None:
            self.health['Detrás'] = 'sin barrido reciente'
            self.values['LiDAR'] = ''
            self.values['Detrás'] = ''
        else:
            valid = [r for r in scan.ranges if math.isfinite(r) and scan.range_min <= r <= scan.range_max]
            self.values['LiDAR'] = (f'{self.monitor.rate("scan")}'
                                    f'{len(valid)}/{len(scan.ranges)} puntos')
            if not valid:
                self.health['LiDAR'] = 'sin rangos válidos'
            if pose is None or self.health['LiDAR'] is not None:
                self.health['Detrás'] = 'sin barrido/TF válido'
                self.values['Detrás'] = ''
            else:
                try:
                    rear = rear_clearance(scan, pose, self.cfg)
                    self.values['Detrás'] = ('libre' if math.isinf(rear) else
                                             f'{rear*100:.0f} cm') if rear is not None else ''
                    self.health['Detrás'] = ('sin cobertura trasera' if rear is None else
                                             f'obstáculo a {rear*100:.0f} cm'
                                             if rear <= self.cfg.rear_clearance_m else None)
                except (ValueError, TypeError) as exc:
                    self.health['Detrás'] = str(exc)
                    self.values['Detrás'] = ''

        self.health['Bridge'] = None if self.trial.action.server_is_ready() else 'PickBox sin servidor'
        self.health['Base'] = (None if self.monitor.count_subscribers('/cmd_vel_in') > 0 and
                               self.monitor.count_subscribers(self.cfg.cmd_vel_topic) > 0 else
                               'falta ruta de velocidad')
        self.health['Mando elev.'] = (None if self.monitor.count_subscribers('/forklift/target_height_mm') > 0
                                     else 'sin receptor de altura')
        self.health['Parada'] = None if self.monitor.stop_client.service_is_ready() else 'sin /forklift/stop'
        self.health['Operar'] = (self.health['Estado elev.'] or self.health['Altura'] or
                                 self.health['Parada'])
        self.values['Operar'] = state.data if state is not None else ''
        self.values['Bridge'] = '/forklift/pick_box'
        self.values['Base'] = '/cmd_vel_in'
        self.values['Mando elev.'] = 'meta de altura'
        self.values['Parada'] = '/forklift/stop'

        pick = self.monitor.samples.get('pick_status')
        if pick is not None:
            try:
                data = json.loads(pick.data)
                self.pick_status = f"{data.get('estado', '')}: {data.get('detalle', '')}"
                phase = data.get('estado', '')
                if phase and phase != self.last_pick_phase:
                    self._event('PickBox: ' + self.pick_status)
                    self.last_pick_phase = phase
            except ValueError:
                self.pick_status = pick.data
        self._changes()

    def _ir_value(self, state, distance_key, from_trial):
        if state is None:
            return ''
        distance, arrival = self._source(distance_key, from_trial)
        if (state.data == 'OK' and distance is not None and arrival is not None and
                time.monotonic() - arrival <= .65):
            return f'{distance.data:.0f} mm'
        return state.data

    def blockers(self):
        problems = ready_blockers(self.trial.stage, self.execute, self.health, self.required)
        if (not self.camera_cases and self.trial.stage == 'MEASURED' and self.trial.classical and
                self.trial.measurement is not None and
                self.trial.measurement.support_z_mm is not None):
            support = self.trial.measurement.support_z_mm
            detail = (f'apoyo Z {support:+.1f} mm fuera de la carrera segura '
                      'del elevador; revisa altura de inserción y transporte')
            problems = [detail if item == 'prueba MEASURED' else item for item in problems]
        if self.reset_state != 'IDLE':
            problems.append('reinicio I en curso')
        state = self.trial.samples.get('forklift/state')
        if state is not None and state.data not in ('READY_STOPPED', 'ARRIVED'):
            problems.append('elevador no está quieto')
        return problems

    def advance_zero(self):
        if self.reset_state in ('CANCEL_PICK', 'STOPPING', 'WAIT_LIFT', 'FAILED'):
            return
        if self.zero.state not in ('WAITING', 'SENT'):
            self.dispatch_pickup()
            return
        if self.zero.state == 'WAITING':
            self.monitor.ensure_zero_publisher()
        state = self.monitor.samples.get('zero_state')
        height = self.monitor.samples.get('height')
        odom = self.trial.fresh('odom', .8)
        safe_to_start = (self.monitor.stop_client.service_is_ready() and odom is not None and
                         abs(odom.twist.twist.linear.x) <= .005 and
                         abs(odom.twist.twist.angular.z) <= .03)
        event = self.zero.update(
            time.monotonic(), state.data if state is not None else None,
            self.monitor.arrivals.get('zero_state'), self.monitor.zero_ack_at,
            height.data if height is not None else None,
            self.monitor.arrivals.get('height'),
            self.monitor.zero_pub.get_subscription_count() if self.monitor.zero_pub else 0,
            self.monitor.count_publishers('/forklift/target_height_mm'),
            safe_to_start)
        if event == 'send':
            self.monitor.zero_pub.publish(Float64(data=0.0))
            self.note = '0 mm enviado; esperando llegada al SW'
            self._event('Cero: orden 0 mm enviada')
        elif event == 'done':
            self.monitor.close_zero_publisher()
            self.zero_closed_at = time.monotonic()
            self.note = 'Cero confirmado; esperando medición para recoger'
            self._event('Cero: llegada confirmada')
        elif event == 'failed':
            self.monitor.close_zero_publisher()
            self.trial.ready_requested = False
            self.note = 'Cero falló: ' + self.zero.error
            self._event(self.note)
        self.dispatch_pickup()

    def begin_reset(self):
        """Cancel one attempt, return the lift to its switch, then reset odom."""
        if self.reset_state not in ('IDLE', 'FAILED'):
            return
        if self.trial.has_box or self.trial.drop_state in ('LOWERING', 'BACKING', 'SETTLING',
                                                           'BACK_PENDING', 'BACK_FAILED'):
            self.note = 'I bloqueada: caja a bordo o retroceso pendiente; usa 0'
            return
        self.reset_state = 'CANCEL_PICK'
        self.trial.ready_requested = False
        self.reset_at = time.monotonic()
        self.reset_future = None
        self.zero.pick_pending = False
        if self.zero.state in ('WAITING', 'SENT'):
            self.cancel_zero()
        if self.trial.stage in ('PICKING', 'CANCELING'):
            self.monitor.ready_pub.publish(String(data='STOP'))
        self.note = 'I: cancelando toma y esperando parada'
        self._event('Reinicio I solicitado')

    def fail_reset(self, reason):
        self.reset_state = 'FAILED'
        if self.zero.state in ('WAITING', 'SENT'):
            self.zero.fail(reason)
        self.zero.pick_pending = False
        self.monitor.close_zero_publisher()
        self.note = 'I falló: ' + reason
        self._event(self.note)

    def advance_reset(self):
        """Advance cancellation, stop, switch zero and odometry zero."""
        if self.reset_state in ('IDLE', 'FAILED'):
            return
        now = time.monotonic()
        if self.reset_state == 'CANCEL_PICK':
            if self.trial.stage in ('PICKING', 'CANCELING') or (self.trial.result_future is not None and
                                                               not self.trial.result_future.done()):
                if now - self.reset_at > 12.0:
                    self.fail_reset('PickBox no confirmó cancelación; detén la base antes de reintentar')
                return
            self.monitor.base_stop_pub.publish(Twist())
            if not self.monitor.stop_client.service_is_ready():
                self.fail_reset('no responde /forklift/stop')
                return
            self.reset_future = self.monitor.stop_client.call_async(Trigger.Request())
            self.reset_at = now
            self.reset_state = 'STOPPING'
            self.note = 'I: deteniendo elevador'
            return
        if self.reset_state == 'STOPPING':
            if not self.reset_future.done():
                if now - self.reset_at > 3.0:
                    self.fail_reset('sin respuesta del elevador al detener')
                return
            try:
                result = self.reset_future.result()
                if not result.success:
                    self.fail_reset('no se pudo detener elevador: ' + result.message)
                    return
            except Exception as exc:
                self.fail_reset(f'error al detener elevador: {exc}')
                return
            self.reset_state = 'WAIT_LIFT'
            self.note = 'I: esperando elevador listo'
        if self.reset_state == 'WAIT_LIFT':
            if now - self.reset_at > 8.0:
                self.fail_reset('elevador no quedó listo tras detener')
                return
            odom = self.trial.fresh('odom', .8)
            if odom is None:
                self.note = 'I: esperando odometría reciente'
                return
            if abs(odom.twist.twist.linear.x) > .005 or abs(odom.twist.twist.angular.z) > .03:
                self.note = 'I: esperando que la base se detenga'
                return
            state = self.trial.fresh('forklift/state', .8)
            if state is None:
                self.note = 'I: esperando estado reciente del elevador'
                return
            if state.data.startswith('FAULT'):
                self.fail_reset('elevador en FAULT; revisa controlador y reinicia operar')
                return
            if state.data not in ('READY_STOPPED', 'ARRIVED'):
                self.note = 'I: esperando elevador listo tras detener: ' + state.data
                return
            self.monitor.close_zero_publisher()
            self.zero = ZeroCoordinator(True)
            self.zero_closed_at = None
            self.reset_state = 'ZERO'
            self.reset_at = now
            self.note = 'I: bajando elevador a 0 mm y switch'
            self._event('Reinicio: base quieta, bajando elevador')
            return
        if self.reset_state == 'ZERO':
            if self.zero.state == 'WAITING' and now - self.reset_at > 8.0:
                self.fail_reset('no se pudo enviar 0 mm; revisa operar y /forklift/target_height_mm')
                return
            if self.zero.state == 'FAILED':
                self.fail_reset('cero: ' + self.zero.error)
                return
            if self.zero.state != 'DONE':
                return
            if self.zero_closed_at is None or now - self.zero_closed_at < .5:
                return
            if self.trial.stage in ('ERROR', 'RETURNED'):
                problem = self.trial.rearm(require_origin=False)
                if problem is not None:
                    self.fail_reset('no se pudo rearmar la prueba: ' + problem)
                    return
            else:
                self.trial.clear_measurement()
                self.trial.origin = None
                self.trial.pick_phase = ''
                self.trial.publish('WAIT_SENSORS', 'Reinicio I; buscando nueva medición visual')
            if not self.monitor.odom_reset_client.service_is_ready():
                self.fail_reset('falta /wheel_odometry/reset; reinicia launch 1-7 con esta versión')
                return
            self.reset_odom_at = now
            self.reset_future = self.monitor.odom_reset_client.call_async(Trigger.Request())
            self.reset_at = now
            self.reset_state = 'ODOM'
            self.note = 'I: reiniciando odometría'
            return
        if self.reset_state == 'ODOM':
            if not self.reset_future.done():
                if now - self.reset_at > 3.0:
                    self.fail_reset('sin respuesta del reinicio de odometría')
                return
            try:
                result = self.reset_future.result()
                if not result.success:
                    self.fail_reset('odometría: ' + result.message)
                    return
            except Exception as exc:
                self.fail_reset(f'odometría: {exc}')
                return
            odom = self.trial.fresh('odom', .8)
            if (odom is None or self.trial.received.get('odom', 0) < self.reset_odom_at or
                    math.hypot(odom.pose.pose.position.x, odom.pose.pose.position.y) > .02):
                if now - self.reset_at > 3.0:
                    self.fail_reset('no llegó odometría nueva cerca de 0')
                return
            self.reset_state = 'IDLE'
            self.trial.clear_measurement()
            self.trial.publish('WAIT_SENSORS', 'Reinicio I; buscando nueva medición visual')
            self.note = 'I: reinicio completo; reposiciona la base antes de R'
            self._event('Reinicio completo: elevador y odometría en 0')

    def dispatch_pickup(self):
        if not self.zero.pick_pending or self.zero.state != 'DONE':
            return
        if (self.zero_closed_at is None or time.monotonic() - self.zero_closed_at < .5 or
                self.monitor.count_publishers('/forklift/target_height_mm') != 0):
            self.note = 'Cero confirmado; liberando mando del elevador'
            return
        if self.blockers():
            return
        self.zero.pick_pending = False
        self.monitor.ready_pub.publish(String(data='Ready Pick Up'))
        self.note = 'Cero confirmado; Ready Pick Up enviado'
        self._event('PickBox: Ready Pick Up enviado')

    def cancel_zero(self):
        active = self.zero.state == 'SENT'
        self.zero.fail('cancelado por operador')
        self.trial.ready_requested = False
        self.monitor.close_zero_publisher()
        future = None
        if active and self.monitor.stop_client.service_is_ready():
            future = self.monitor.stop_client.call_async(Trigger.Request())
        self.note = 'Cero cancelado; elevador detenido' if future else 'Cero cancelado'
        return future

    def key(self, key):
        if key in (ord('i'), ord('I')):
            self.begin_reset()
        elif self.reset_state != 'IDLE':
            self.note = 'I: reinicio en curso; espera la confirmación'
        elif key == ord('0'):
            problem = self.trial.drop_blocker()
            if problem:
                self.note = '0 bloqueada: ' + problem
            else:
                self.monitor.ready_pub.publish(String(data='Drop Down'))
                self.note = '0: Drop Down enviado; bajada y retroceso de 20 cm'
                self._event('Depósito solicitado con 0')
        elif key in (ord('r'), ord('R')):
            problems = self.blockers()
            if problems:
                self.note = 'R bloqueada: ' + ', '.join(problems[:3])
            else:
                self.trial.request_pickup()
                self.zero.request_pickup()
                if self.zero.state == 'WAITING':
                    self.zero_closed_at = None
                self.note = 'Iniciando cero; la toma seguirá al llegar al SW'
        elif key in (ord('n'), ord('N')):
            problem = self.trial.rearm()
            self.note = 'Buscando una nueva caja' if problem is None else 'N bloqueada: ' + problem
        elif key in (ord('s'), ord('S')):
            if self.trial.drop_state in ('LOWERING', 'BACKING', 'SETTLING'):
                self.monitor.ready_pub.publish(String(data='STOP'))
                self.note = 'Solicitada parada del depósito'
            elif self.trial.stage == 'PICKING':
                self.monitor.ready_pub.publish(String(data='STOP'))
                self.note = 'Solicitada cancelación de PickBox'
            elif self.zero.state in ('WAITING', 'SENT'):
                self.cancel_zero()
            else:
                self.note = 'No hay una toma en curso'

    @staticmethod
    def _put(screen, row, text, color=0, col=0, max_width=None):
        height, width = screen.getmaxyx()
        if row >= height or width - col < 2:
            return
        try:
            screen.addnstr(row, col, text,
                           min(width - col - 1, max_width or width), curses.color_pair(color))
        except curses.error:
            pass

    def _status_text(self, name):
        problem = self.health.get(name)
        if (name == 'Detector' and self.cfg.face_source == 'classical' and
                problem is not None and self.monitor.topic_publishers.get('/box_target/status', 0) == 0):
            return f'{name:<13} OFF   -- opcional en modo clásico', 3
        age = self.ages.get(name)
        age_text = f'{age:.1f}s' if age is not None else '--'
        value = self.values.get(name, '') if problem is None else problem
        marker = 'OK' if problem is None else 'NO'
        return f'{name:<13} {marker} {age_text:>4} {value}', 1 if problem is None else 2

    def _travel_line(self):
        stage = self.trial.stage
        if self.trial.drop_state in ('BACK_PENDING', 'BACKING', 'SETTLING', 'BACK_FAILED'):
            return (f'Depósito: retroceso {self.trial.drop_backed_m*100:.1f}/20 cm; '
                    f'{self.trial.drop_phase}', 2 if self.trial.drop_state == 'BACK_FAILED' else 3)
        if self.trial.drop_state == 'LOWERING':
            return f'Depósito: {self.trial.drop_phase}', 3
        if stage not in ('PICKING', 'CANCELING', 'ERROR', 'RETURNED'):
            return '', 3
        phase = self.trial.pick_phase.split(':', 1)[0] or 'iniciando'
        odom = self.trial.fresh('odom', .8)
        if self.trial.origin is None or odom is None:
            return f'Recorrido: {phase}; esperando odometría', 3
        try:
            forward = forward_progress_m(self.trial.origin, self.trial.pose(odom))
        except ValueError:
            return f'Recorrido: {phase}; odometría inválida', 2
        if stage == 'ERROR':
            return f'Recorrido detenido: {forward*100:+.1f} cm desde el origen', 2
        if stage == 'RETURNED':
            return f'Recorrido terminado: {forward*100:+.1f} cm desde el origen', 1
        if phase == 'regresando':
            return f'Recorrido: regresando; faltan {max(0., forward)*100:.1f} cm al origen', 3
        if phase == 'insertando' and self.trial.measurement is not None:
            goal = max(0., self.trial.measurement.forward_m - self.cfg.fork_reach_m
                       + self.cfg.insertion_depth_m)
            return f'Recorrido: insertando; {forward*100:.1f}/{goal*100:.1f} cm', 3
        return f'Recorrido: {phase}; base {forward*100:+.1f} cm desde el origen', 3

    def draw(self, screen):
        screen.erase()
        height, width = screen.getmaxyx()
        wide = width >= 84 and height >= 27
        self._put(screen, 0, 'TEAM ZERO  |  PUZZLEBOT  |  TOMA REAL', 4)
        self._put(screen, 1, 'Controles: [R] recoger  [0] depositar  [I] reiniciar  [N] medir  [S] parar  [Q] salir', 4)
        load_text = (('TOMA COMPLETADA; CARGA SIN VERIFICAR' if self.camera_cases else 'CAJA A BORDO')
                     if self.trial.has_box else
                     'CAJA EN PISO; RETROCESO PENDIENTE' if self.trial.drop_state in
                     ('BACK_PENDING', 'BACKING', 'SETTLING', 'BACK_FAILED') else
                     'SIN CARGA')
        ready_text = (f'  |  READY {self.trial.ready_remaining():.0f}s' if
                      self.trial.stage == 'READY' and not self.trial.ready_requested else
                      '  |  R solicitada' if self.trial.stage == 'READY' else '')
        self._put(screen, 2, f'Prueba: {self.trial.stage}  |  Carga: {load_text}{ready_text}',
                  1 if self.trial.stage in ('READY', 'RETURNED', 'DROPPED') else
                  2 if self.trial.stage in ('ERROR', 'DROP_ERROR', 'DROP_BACK_FAILED') else 3)
        value = (self.trial.live_face if self.trial.classical and
                 time.monotonic() - self.trial.live_face_at <= 3.0 else
                 self.trial.measurement if not self.trial.classical else None)
        if value is not None:
            if self.cfg.fixed_pallet_gap_m is not None:
                travel = self.cfg.fixed_pallet_gap_m + self.cfg.insertion_depth_m
                self._put(screen, 3, f'Separación asumida punta-pallet: '
                                  f'{self.cfg.fixed_pallet_gap_m*100:.1f} cm  |  '
                                  f'avance odometría: {travel*100:.1f} cm')
            else:
                self._put(screen, 3, f'Cámara: distancia {value.forward_m*100:.1f} cm  lateral '
                                  f'{value.lateral_m*1000:+.0f} mm')
            support = value.support_z_mm
            support_text = 'sin medir' if support is None else f'{support:+.1f} mm'
            if self.camera_cases:
                case = self.trial.fresh('support_case', 2.5)
                label = case.data.strip() if case is not None else 'SIN_CLASIFICAR'
                target = self.cfg.case_height_mm(label)
                target_text = f'{target:.1f} mm' if target is not None else '--'
                lift_text = (f'+{self.cfg.lift_travel_for_height_mm(target):.1f} mm'
                             if target is not None else '--')
                backup = ('geometría respaldo sin usar' if
                          self.cfg.fixed_pallet_gap_m is not None else
                          f'altura visual respaldo {support_text}')
                self._put(screen, 4, f'Caso: {label}  |  horquillas {target_text}  |  '
                                  f'subir {lift_text}  |  {backup}')
            else:
                assumed_floor = (self.trial.live_assumed_floor if self.trial.classical else
                                 self.trial.assumed_floor)
                if assumed_floor:
                    support_text += ' (piso supuesto; no medido)'
                selected = (('floor', 0.0) if assumed_floor else
                            classify_trial_support(support, value.support_visual,
                                                   self.cfg.first_level_mm))
                labels = {'floor': 'PISO', 'rack': 'RACK', 'black_base': 'BASE NEGRA'}
                level_text = (f'{labels[selected[0]]} -> {selected[1]:.0f} mm apoyo, '
                              f'{self.cfg.insert_height_mm(selected[1]):.1f} mm horquillas'
                              if selected is not None else 'sin nivel confirmado')
                if selected is not None and selected[0] == 'black_base' and value.support_visual is None:
                    level_text += ' (por altura)'
                self._put(screen, 4, f'Apoyo Z: {support_text}  |  {level_text}')
        else:
            self._put(screen, 3, 'Caja: ' + ((self.trial.live_face_error or 'sin medición visual reciente') if self.trial.classical
                                           else 'esperando medición visual'))
            if self.camera_cases:
                case = self.trial.fresh('support_case', 2.5)
                label = case.data.strip() if case is not None else 'SIN_CLASIFICAR'
                self._put(screen, 4, f'Caso: {label}  |  esperando cámara y caso visual'
                                  if self.cfg.fixed_pallet_gap_m is not None else
                                  f'Caso: {label}  |  esperando distancia de cámara')
        left = (('Base', 'Encoders', 'Odometría', 'Cámara', 'Info cámara',
                 'Caso', 'Control FPGA', 'Operar', 'Bridge') if self.camera_cases else
                ('Base', 'Encoders', 'Odometría', 'Cámara', 'Info cámara',
                 'Detector', 'Control FPGA', 'Operar', 'Bridge'))
        right = (('Altura', 'Estado elev.', 'SW D3', 'SW D5', 'Meta horq.',
                  'Subida', 'Mando elev.', 'Parada') if self.camera_cases else
                 ('LiDAR', 'TF LiDAR', 'Detrás', 'Altura', 'Estado elev.',
                  'IR1', 'IR2', 'Mando elev.', 'Parada'))
        if wide:
            middle = width // 2
            self._put(screen, 5, '── SISTEMA Y NODOS ──', 4)
            self._put(screen, 5, '── CÁMARA Y ELEVADOR ──' if self.camera_cases
                      else '── SENSORES Y SEGURIDAD ──', 4, middle)
            for index, name in enumerate(left):
                line, color = self._status_text(name)
                self._put(screen, 6 + index, line, color, 0, middle - 1)
            for index, name in enumerate(right):
                line, color = self._status_text(name)
                self._put(screen, 6 + index, line, color, middle, width - middle - 1)
            travel, color = self._travel_line()
            if travel:
                self._put(screen, 15, travel, color)
            self._put(screen, 16, '── EVENTOS ──', 4)
            for index, event in enumerate(self.events):
                self._put(screen, 17 + index, event, 3)
            row = 21
        else:
            self._put(screen, 5, 'ESTADO EN VIVO  |  cámara y odometría' if self.camera_cases
                      else 'ESTADO EN VIVO  |  LiDAR en retroceso', 4)
            row = 6
            for name in left + right:
                line, color = self._status_text(name)
                self._put(screen, row, line, color)
                row += 1
            travel, color = self._travel_line()
            if travel:
                self._put(screen, row, travel, color)
                row += 1
        problems = self.blockers()
        zero_text = ('R: CERO EN CURSO' if self.zero.state in ('WAITING', 'SENT') else
                     'R: LISTO' if not problems else 'R: BLOQUEADA - ' + ', '.join(problems[:2]))
        self._put(screen, row, zero_text,
                  3 if self.zero.state in ('WAITING', 'SENT') else 1 if not problems else 2)
        row += 1
        d3 = self.monitor.samples.get('switch_d3')
        d5 = self.monitor.samples.get('switch_d5')
        d3_text = d3.data if d3 is not None and self.health.get('SW D3') is None else 'SIN_DATOS'
        d5_text = d5.data if d5 is not None and self.health.get('SW D5') is None else 'SIN_DATOS'
        pressed = d3_text == 'PRESIONADO' or d5_text == 'PRESIONADO'
        both_recent = d3_text != 'SIN_DATOS' and d5_text != 'SIN_DATOS'
        switch_text = ('SW PRESIONADO' if pressed else
                       'SW LIBRE' if both_recent else 'SW SIN DATOS')
        if not both_recent:
            missing = ', '.join(name for name, state in (('D3', d3_text), ('D5', d5_text))
                                if state == 'SIN_DATOS')
            switch_text += f' (sin lectura {missing}; Tang bloquea motor)'
        self._put(screen, row, f'Switch inferior: {switch_text}',
                  1 if pressed and both_recent else 3 if pressed else 2)
        row += 1
        if self.trial.has_box or self.trial.drop_state in ('BACK_PENDING', 'BACK_FAILED'):
            drop_problem = self.trial.drop_blocker()
            self._put(screen, row,
                      '0: HABILITADO - bajar al piso y retroceder 20 cm' if not drop_problem else
                      '0: BLOQUEADA - ' + drop_problem,
                      1 if not drop_problem else 2)
            row += 1
        if self.reset_state != 'IDLE':
            self._put(screen, row, f'Reinicio I: {self.reset_state} | {self.note}',
                      2 if self.reset_state == 'FAILED' else 3)
            row += 1
        if wide and not self.camera_cases and not self.cfg.require_lidar_for_forward:
            self._put(screen, row, 'LiDAR se exigirá al iniciar el retroceso', 3)
            row += 1
        if self.trial.stage in ('WAIT_SENSORS', 'ERROR') and self.trial.last_detail:
            self._put(screen, row, 'Visión: ' + self.trial.last_detail, 3)
            row += 1
        if self.pick_status and self.trial.stage in ('PICKING', 'CANCELING', 'ERROR'):
            self._put(screen, row, 'Pick: ' + self.pick_status, 3)
            row += 1
        if self.trial.stage.startswith('DROP_') or self.trial.stage == 'DROPPED':
            self._put(screen, row, 'Depósito: ' + self.trial.drop_detail,
                      2 if self.trial.stage in ('DROP_ERROR', 'DROP_BACK_FAILED') else 3)
            row += 1
        if self.trial.has_box:
            message = ('Toma completada, carga sin verificar: pulsa 0 para bajar y retirar horquillas'
                       if self.camera_cases else
                       'Caja a bordo: pulsa 0 para bajarla y retirar horquillas')
            self._put(screen, row, message, 3)
            row += 1
        elif self.trial.drop_state == 'BACK_FAILED':
            self._put(screen, row, 'Caja en piso: revisa odometría y pulsa 0', 3)
            row += 1
        elif self.trial.stage == 'ERROR':
            self._put(screen, row, 'Para otra toma: pulsa I; reposiciona la base manualmente', 3)
            row += 1
        self._put(screen, row, self.note, 3)
        if not wide and self.events and row + 2 < height:
            self._put(screen, row + 1, self.events[0], 3)
        if height <= row + 1:
            self._put(screen, height - 1, 'Amplía la terminal para ver todo', 2)
        screen.refresh()


def main(argv=None):
    cli = sys.argv if argv is None else ['forklift_trial_dashboard', *argv]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--detector-image-topic', default='/camera/image_rect',
                        choices=('/camera/image_rect', '/camera/image_raw'))
    parser.add_argument('--floor-z-mm', type=float)
    parser.add_argument('--auto-face', action='store_true',
                        help='Modo clásico anterior; tres casos usa /forklift/support_case')
    parser.add_argument('--controller-socket', default='/tmp/control_forklift-trial.sock')
    parser.add_argument('--execute', action='store_true', help='Habilita R para iniciar la recogida')
    args = parser.parse_args(remove_ros_args(cli)[1:])
    cfg = PickConfig.load(args.config)
    if args.auto_face and cfg.face_source != 'classical':
        parser.error('--auto-face requiere face_source=classical')
    if args.execute and cfg.face_source != 'classical' and (args.floor_z_mm is None or
                                                            not math.isfinite(args.floor_z_mm)):
        parser.error('--execute requiere --floor-z-mm para visión no clásica')
    rclpy.init(args=cli, signal_handler_options=SignalHandlerOptions.NO)
    monitor = TrialMonitor(cfg)
    executor = SingleThreadedExecutor()
    executor.add_node(monitor)
    trial = None
    dashboard = None
    try:
        # A second trial would accept the same R and send a second PickBox request.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.1)
        if monitor.count_publishers('/forklift/trial/status'):
            raise RuntimeError('Ya corre real_pick_trial. Detén la terminal 8 anterior antes de abrir este panel.')
        trial = RealPickTrial(cfg, args.floor_z_mm, args.execute, args.detector_image_topic,
                              args.auto_face)
        trial.get_logger().set_level(LoggingSeverity.ERROR)
        executor.add_node(trial)
        dashboard = Dashboard(cfg, trial, monitor, args.execute, args.detector_image_topic,
                              args.controller_socket)

        def loop(screen):
            try:
                curses.curs_set(0)
            except curses.error:
                pass
            screen.nodelay(True)
            screen.keypad(True)
            if curses.has_colors():
                curses.start_color()
                curses.use_default_colors()
                for number, color in ((1, curses.COLOR_GREEN), (2, curses.COLOR_RED),
                                      (3, curses.COLOR_YELLOW), (4, curses.COLOR_CYAN)):
                    curses.init_pair(number, color, -1)
            quitting = False
            quit_deadline = 0.0
            # spin_once handles at most one ready callback.  The camera, odometry,
            # encoders and forklift publish many messages between screen redraws;
            # spinning only once per redraw makes healthy data appear stale.
            redraw_at = time.monotonic()
            while rclpy.ok():
                if time.monotonic() >= redraw_at:
                    dashboard.refresh()
                    dashboard.advance_reset()
                    dashboard.advance_zero()
                    key = screen.getch()
                    if key in (ord('q'), ord('Q')):
                        if trial.stage in ('PICKING', 'CANCELING') or trial.drop_state in (
                                'LOWERING', 'BACKING', 'SETTLING'):
                            dashboard.key(ord('s'))
                            dashboard.note = 'Cancelando; Q saldrá al terminar'
                            quitting = True
                            quit_deadline = time.monotonic() + 8.0
                        else:
                            if dashboard.zero.state in ('WAITING', 'SENT'):
                                stop_future = dashboard.cancel_zero()
                                if stop_future is not None:
                                    stop_deadline = time.monotonic() + 1.0
                                    while not stop_future.done() and time.monotonic() < stop_deadline:
                                        executor.spin_once(timeout_sec=.05)
                            break
                    elif key != -1:
                        dashboard.key(key)
                    if quitting and ((trial.stage not in ('PICKING', 'CANCELING') and
                                      trial.drop_state not in ('LOWERING', 'BACKING', 'SETTLING')) or
                                     time.monotonic() > quit_deadline):
                        break
                    dashboard.draw(screen)
                    redraw_at = time.monotonic() + .25
                executor.spin_once(timeout_sec=min(.02, max(0.0, redraw_at - time.monotonic())))

        curses.wrapper(loop)
    except KeyboardInterrupt:
        pass
    finally:
        if dashboard is not None and dashboard.zero.state == 'SENT':
            stop_future = dashboard.cancel_zero()
            if stop_future is not None:
                stop_deadline = time.monotonic() + 1.0
                while not stop_future.done() and time.monotonic() < stop_deadline:
                    executor.spin_once(timeout_sec=.05)
        monitor.close_zero_publisher()
        if trial is not None and trial.stage in ('PICKING', 'CANCELING'):
            trial.cancel()
            end = time.monotonic() + 6.0
            while rclpy.ok() and time.monotonic() < end and trial.stage in ('PICKING', 'CANCELING'):
                executor.spin_once(timeout_sec=.1)
        if trial is not None and trial.drop_state in ('LOWERING', 'BACKING', 'SETTLING'):
            trial.cancel_drop()
            trial.drop_drive.publish(Twist())
            end = time.monotonic() + 6.0
            while (rclpy.ok() and time.monotonic() < end and
                   trial.drop_state in ('LOWERING', 'BACKING', 'SETTLING')):
                executor.spin_once(timeout_sec=.1)
        if trial is not None:
            executor.remove_node(trial)
            trial.destroy_node()
        executor.remove_node(monitor)
        monitor.destroy_node()
        executor.shutdown()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
