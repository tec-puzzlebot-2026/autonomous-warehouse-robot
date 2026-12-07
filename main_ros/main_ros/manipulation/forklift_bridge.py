#!/usr/bin/env python3
"""
forklift_bridge.py — PickBox / SetDownBox (our actions) served by control_forklift
==================================================================================
The Program Manager (restock_core) asks the forklift for two things, through the
actions in warehouse_msgs:

  PickBox     the robot stands about 10 cm from the box (forks toward it): pick it.
  SetDownBox  the robot carries a box: put it down where the robot stands.

The forklift teammate's control_forklift does the pick: `forklift_pick_back` is one
supervised Pick & Back per process (camera + LiDAR/IR, align, insert the forks, lift,
back out to the start pose), on top of `forklift_operate` (the real Tang board) or
`sim_forklift` (Isaac). This bridge:

  PickBox     starts `forklift_pick_back --level floor|first|measured --execute` for the goal,
              relays its drive commands to the base, reports its phases as feedback,
              and answers success on "Done", failure on "Error: <reason>".
              The camera-case trial sends the configured direct fork goals.
              With a three-case pick config (camera_case_heights_mm, e.g.
              pick_real_10cm_classical_trial.json) a mission goal (floor / first) is
              turned into the teammate's tested camera-case pick: the bridge waits for
              a stable /forklift/support_case (PISO, RACK, PLATAFORMA, from
              forklift_support_case) and runs pick_back at that case's fork height.
  SetDownBox  the teammate's tested deposit (SimForklift check_physics: pick, carry,
              deposit): lower the forks to the bottom (set_down_height_mm, 0), wait
              for ARRIVED, then let the box settle on its runners (set_down_settle_s)
              before answering. The base does not move: the Program Manager backs
              away afterwards, slowly, and the forks slide out from under the box.

pick_back refuses to drive on a topic that anyone else publishes on, and our base
topic always has other publishers (Sendero, the Program Manager). So pick_back drives
on a topic nobody else uses (cmd_vel_topic in the pick config: /cmd_vel_in in the sim,
where the base listens on /cmd_vel), and while a pick runs the bridge copies those
commands to the base (base_cmd_topic); otherwise it is silent.

Parameters:
  pick_config         file name in share/main_ros/config/forklift/ (or a full path)
  base_cmd_topic      /cmd_vel in the sim, /cmd_vel_in on the robot (the relay)
  set_down_height_mm  lift height for the deposit (default 0: forks at the bottom)
  set_down_settle_s   still time after ARRIVED, the box settles (default 1.0, ROS time)
  pick_timeout_s      give up on a pick after this long (default 240, wall time)
  case_wait_s         three-case config: how long a mission pick waits for a stable
                      support case before it fails (default 8, wall time)
"""
# Author: Raymundo Gomez

import json
import math
import os
import re
import signal
import subprocess
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, String
from warehouse_msgs.action import PickBox, SetDownBox
from main_ros.manipulation.real_pick_trial_core import valid_trial_goal_support
from main_ros.control.direct_exec import run_argv

LEVELS = {PickBox.Goal.LEVEL_FLOOR: 'floor', PickBox.Goal.LEVEL_1: 'first',
          PickBox.Goal.LEVEL_MEASURED: 'measured'}


def config_path(name):
    if os.path.isabs(name):
        return name
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('main_ros'), 'config', 'forklift', name)


class ForkliftBridge(Node):
    def __init__(self):
        super().__init__('forklift_bridge')
        p = self.declare_parameter
        self.cfg_file = config_path(p('pick_config', 'pick_sim.json').value)
        self.base_topic = p('base_cmd_topic', '/cmd_vel').value
        self.set_down_mm = float(p('set_down_height_mm', 0.0).value)
        self.set_down_settle = float(p('set_down_settle_s', 1.0).value)
        self.pick_timeout = float(p('pick_timeout_s', 240.0).value)
        self.set_down_timeout = float(p('set_down_timeout_s', 30.0).value)
        self.set_down_ok_mm = float(p('set_down_ok_mm', 8.0).value)
        # first a height goal this low (taken at any time), then set_down_height_mm
        self.set_down_approach_mm = float(p('set_down_approach_mm', 3.0).value)
        self.switch_retry_s = float(p('set_down_switch_retry_s', 4.0).value)
        self.case_wait = float(p('case_wait_s', 8.0).value)
        with open(self.cfg_file) as f:
            self.pick_cfg = json.load(f)
        self.pick_cmd_topic = self.pick_cfg.get('cmd_vel_topic', '/cmd_vel_in')
        if self.pick_cmd_topic == self.base_topic:
            raise ValueError(f'{self.cfg_file}: cmd_vel_topic must differ from {self.base_topic} '
                             '(pick_back refuses a topic with other publishers)')
        self.sim_time = bool(self.get_parameter('use_sim_time').value)
        group = ReentrantCallbackGroup()
        self.base_pub = self.create_publisher(Twist, self.base_topic, 10)
        self.relaying = False
        self.create_subscription(Twist, self.pick_cmd_topic, self.on_pick_cmd, 10,
                                 callback_group=group)
        self.status = {'phase': '', 'result': None, 'lift': '', 'lift_ack': False}
        self.create_subscription(String, 'pick_back_real/status', self.on_status, 10,
                                 callback_group=group)
        self.create_subscription(String, 'pick_back_real/result', self.on_result, 10,
                                 callback_group=group)
        self.create_subscription(String, 'forklift/state', self.on_lift_state, 10,
                                 callback_group=group)
        # the lift's height: SetDownBox also ends when the forks are at the bottom even
        # if no ARRIVED comes (a 0 mm goal waits for the D3/D5 switch, which a box
        # resting on a trailer floor can keep the forks from pressing)
        self.height = (None, 0.0)
        self.create_subscription(Float64, 'forklift/current_height_mm', self.on_height, 10,
                                 callback_group=group)
        # Three-case pick config: {PISO|RACK|PLATAFORMA: fork goal mm} and the camera
        # classifier's last stable case (label, wall time).
        self.case_heights = self.pick_cfg.get('camera_case_heights_mm')
        self.case = ('', 0.0)
        if self.case_heights is not None:
            self.create_subscription(String, '/forklift/support_case', self.on_case, 10,
                                     callback_group=group)
        # forklift_support_case --on-demand classifies only while this is true (during
        # the wait for the case): it does not decode camera images the rest of the time
        self.case_enable_pub = self.create_publisher(Bool, '/forklift/support_case/enable', 10)
        self.lock = threading.Lock()
        ActionServer(self, PickBox, '/forklift/pick_box', self.execute_pick,
                     callback_group=group, goal_callback=self.accept,
                     cancel_callback=lambda _g: CancelResponse.ACCEPT)
        ActionServer(self, SetDownBox, '/forklift/set_down_box', self.execute_set_down,
                     callback_group=group, goal_callback=self.accept,
                     cancel_callback=lambda _g: CancelResponse.ACCEPT)
        self.get_logger().info(
            f'forklift bridge: PickBox -> forklift_pick_back ({os.path.basename(self.cfg_file)}), '
            f'drive {self.pick_cmd_topic} -> {self.base_topic}; SetDownBox -> lift to '
            f'{self.set_down_mm:.0f} mm')

    def now_s(self):
        """ROS time [s] (simulation time with use_sim_time)."""
        return self.get_clock().now().nanoseconds * 1e-9

    # ── topics ───────────────────────────────────────────────────────────
    def accept(self, _goal):
        return GoalResponse.REJECT if self.lock.locked() else GoalResponse.ACCEPT

    def on_pick_cmd(self, msg):
        if self.relaying:
            self.base_pub.publish(msg)

    def on_status(self, msg):
        try:
            data = json.loads(msg.data)
            self.status['phase'] = f"{data.get('estado', '')}: {data.get('detalle', '')}"[:120]
        except ValueError:
            self.status['phase'] = msg.data[:120]

    def on_result(self, msg):
        self.status['result'] = msg.data

    def on_case(self, msg):
        self.case = (msg.data.strip(), time.monotonic())

    def wait_support_case(self, goal_handle, fresh_s=2.5):
        """A stable support case (one of the config's) within case_wait_s:
        (label, ''), (None, reason) or (None, 'canceled')."""
        deadline = time.monotonic() + self.case_wait
        self.feedback(goal_handle, PickBox, 'waiting for the support case (camera)')
        last = ''
        start = time.monotonic()
        self.case = ('', 0.0)                 # only a case seen after this request counts
        n = 0
        while time.monotonic() < deadline:
            if n % 10 == 0:                   # every 0.5 s (a classifier that started late)
                self.case_enable_pub.publish(Bool(data=True))
            n += 1
            if goal_handle.is_cancel_requested:
                return None, 'canceled'
            label, at = self.case
            if label in self.case_heights and at >= start and \
                    time.monotonic() - at <= fresh_s:
                return label, ''
            last = label if time.monotonic() - at <= fresh_s else ''
            time.sleep(0.05)
        seen = f'last "{last}"' if last else 'no /forklift/support_case (forklift_support_case?)'
        return None, f'no stable support case in {self.case_wait:.0f} s ({seen})'

    def on_height(self, msg):
        self.height = (float(msg.data), time.monotonic())

    def low_height(self):
        """The fresh lift height when it is down (<= set_down_ok_mm), else None."""
        h, t = getattr(self, 'height', (None, 0.0))
        if h is None or time.monotonic() - t > 1.0:
            return None
        return h if h <= self.set_down_ok_mm else None

    STOP_RE = re.compile(r'meta=(-?\d+(?:\.\d+)?)(?: mm)?, (?:objetivo=(-?\d+), )?'
                         r'(?:posición|encoder)=(-?\d+)')
    SENT_RE = re.compile(r'GOAL_SENT (-?\d+(?:\.\d+)?) mm \((-?\d+) cuentas')

    def stopped_mm(self, state):
        """The lift height [mm] in a GOAL_NOT_REACHED message (encoder counts turned
        into mm with the counts per mm of the last nonzero GOAL_SENT), else None."""
        m = self.STOP_RE.search(state)
        cpm = getattr(self, 'counts_per_mm', None)
        if not m or not cpm:
            return None
        return max(0.0, int(m.group(3)) / cpm)

    def on_lift_state(self, msg):
        m = self.SENT_RE.match(msg.data)
        if m and float(m.group(1)) > 0.5 and int(m.group(2)) > 0:
            self.counts_per_mm = int(m.group(2)) / float(m.group(1))
        if msg.data.startswith('GOAL_SENT'):
            self.status['lift_ack'] = True      # published once: do not miss it between polls
            self.status['lift'] = ''            # states before it belong to an older goal
        else:
            self.status['lift'] = msg.data

    def feedback(self, goal_handle, cls, text):
        fb = cls.Feedback()
        fb.phase = text
        goal_handle.publish_feedback(fb)

    # ── PickBox ──────────────────────────────────────────────────────────
    def execute_pick(self, goal_handle):
        g = goal_handle.request
        result = PickBox.Result()
        level = LEVELS.get(g.level)
        if level is None:
            goal_handle.succeed()
            result.success = False
            result.reason = (f'level {g.level}: pick_back has no automatic pick for this '
                             'level yet (floor and the 20 mm shelf only)')
            self.get_logger().warn(f'PickBox {g.box_id}: ' + result.reason)
            return result
        lift = str(getattr(self, 'status', {}).get('lift') or '')
        if lift.startswith('FAULT'):
            # the lift lost its reference (forklift_operate stops publishing the height):
            # pick_back would only wait for it; say why at once
            goal_handle.succeed()
            result.success = False
            result.reason = f'lift {lift} (restart the forklift: X, then S)'
            self.get_logger().warn(f'PickBox {g.box_id}: ' + result.reason)
            return result
        expected_forward = None
        expected_support = None
        if (self.case_heights is not None and g.box_id != 'real_pick_trial'
                and level in ('floor', 'first')):
            # A mission goal on the three-case config: the camera case decides the forks.
            # The classifier (--on-demand) stays on for the whole pick: pick_back checks
            # the same /forklift/support_case before it moves ("esperando caso visual").
            try:
                label, why = self.wait_support_case(goal_handle)
                if label is None:
                    if why == 'canceled':
                        goal_handle.canceled()
                        result.success, result.reason = False, 'canceled'
                        return result
                    goal_handle.succeed()
                    result.success, result.reason = False, why
                    self.get_logger().warn(f'PickBox {g.box_id}: ' + why)
                    return result
                expected_support = float(self.case_heights[label])
                self.get_logger().info(f'PickBox {g.box_id}: asked {level}, camera case '
                                       f'{label}: forks to {expected_support:g} mm')
                return self.finish_pick(goal_handle, g, result, 'measured', None,
                                        expected_support)
            finally:
                self.safe_publish(self.case_enable_pub, Bool(data=False))
        if level == 'measured':
            expected_support = float(g.support_height_mm)
            if (self.pick_cfg.get('face_source') != 'classical' or
                    not math.isfinite(expected_support) or
                    not 0 <= expected_support <= self.pick_cfg['lift_max_height_mm']):
                goal_handle.succeed()
                result.success = False
                result.reason = 'altura de apoyo medida inválida o cámara clásica no configurada'
                return result
            case_heights = self.pick_cfg.get('camera_case_heights_mm')
            valid_goal = (expected_support in case_heights.values() if case_heights is not None
                          else valid_trial_goal_support(expected_support,
                                                        self.pick_cfg['first_level_mm']))
            if g.box_id == 'real_pick_trial' and not valid_goal:
                goal_handle.succeed()
                result.success = False
                result.reason = (('la prueba sólo admite metas de horquillas: ' +
                                  ', '.join(f'{case}={height:g}' for case, height in
                                            case_heights.items()) + ' mm')
                                 if case_heights is not None else
                                 'la prueba sólo admite apoyos fijos de 0, 20 o 50 mm')
                return result
        if (g.box_id == 'real_pick_trial' and level == 'floor') or level == 'measured':
            expected_forward = float(g.distance)
            if (not math.isfinite(expected_forward) or
                    not self.pick_cfg['min_pick_distance_m'] <= expected_forward <=
                    self.pick_cfg['max_pick_distance_m']):
                goal_handle.succeed()
                result.success = False
                result.reason = 'distancia guardada fuera de la ventana de toma'
                return result
        return self.finish_pick(goal_handle, g, result, level, expected_forward,
                                expected_support)

    def finish_pick(self, goal_handle, g, result, level, expected_forward, expected_support):
        with self.lock:
            ok, reason, canceled = self.run_pick(goal_handle, g.box_id, level,
                                                 expected_forward, expected_support)
        if canceled:
            goal_handle.canceled()
            result.success, result.reason = False, 'canceled'
            return result
        goal_handle.succeed()
        result.success, result.reason = ok, reason
        self.get_logger().info(f'PickBox {g.box_id}: ' + ('done' if ok else 'FAILED: ' + reason))
        return result

    def run_pick(self, goal_handle, box_id, level, expected_forward=None,
                 expected_support=None):
        self.status.update(phase='starting pick_back', result=None)
        # the executable itself, not `ros2 run` (no wrapper process on the 2 GB Jetson)
        cmd = run_argv('main_ros', 'forklift_pick_back',
                       ['--config', self.cfg_file, '--level', level, '--execute'])
        if expected_forward is not None:
            cmd += ['--expected-forward-m', f'{expected_forward:.6f}']
        if expected_support is not None:
            cmd += ['--support-height-mm', f'{expected_support:.3f}']
        cmd += ['--ros-args', '-p', f'use_sim_time:={"true" if self.sim_time else "false"}']
        self.get_logger().info(f'PickBox {box_id}: level {level}: ' + ' '.join(cmd))
        proc = subprocess.Popen(cmd, start_new_session=True)
        self.relaying = True
        deadline = time.monotonic() + self.pick_timeout
        last_phase = None
        try:
            while True:
                if goal_handle.is_cancel_requested:
                    self.interrupt(proc)
                    return False, 'canceled', True
                if self.status['phase'] != last_phase:
                    last_phase = self.status['phase']
                    self.feedback(goal_handle, PickBox, last_phase)
                res = self.status['result']
                if res is not None:
                    self.wait_exit(proc, 5.0)
                    if res.strip() == 'Done':
                        return True, '', False
                    return False, res.replace('Error:', '').strip() or res, False
                code = proc.poll()
                if code is not None:
                    return (code == 0, '' if code == 0 else
                            f'pick_back exited ({code}) at "{last_phase}"', False)
                if time.monotonic() > deadline:
                    self.interrupt(proc)
                    return False, f'pick timed out after {self.pick_timeout:.0f} s', False
                time.sleep(0.05)
        finally:
            self.relaying = False
            self.safe_publish(self.base_pub, Twist())   # the base stops whatever happened

    def safe_publish(self, pub, msg):
        """Publish unless the node is shutting down (Ctrl+C / X during a pick: rclpy
        has already destroyed the publisher, and the error would hide the real one)."""
        try:
            pub.publish(msg)
        except Exception:                           # noqa: BLE001 - InvalidHandle
            pass

    def interrupt(self, proc):
        try:
            os.killpg(proc.pid, signal.SIGINT)      # pick_back aborts: base stop, lift stop
        except ProcessLookupError:
            return
        self.wait_exit(proc, 5.0)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)

    @staticmethod
    def wait_exit(proc, seconds):
        try:
            proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            pass

    # ── SetDownBox ───────────────────────────────────────────────────────
    def execute_set_down(self, goal_handle):
        g = goal_handle.request
        result = SetDownBox.Result()
        with self.lock:
            ok, reason, canceled = self.lower(goal_handle)
        if canceled:
            goal_handle.canceled()
            result.success, result.reason = False, 'canceled'
            return result
        goal_handle.succeed()
        result.success, result.reason = ok, reason
        self.get_logger().info(f'SetDownBox {g.box_id} ({g.where}): '
                               + ('done' if ok else 'FAILED: ' + reason))
        return result

    def lower(self, goal_handle):
        """Forks down: first to set_down_approach_mm (a height goal, which
        forklift_operate takes at any time), then to set_down_mm (0: the bottom switch,
        which it only takes with fresh D3/D5 telemetry; refused it answers
        "WAIT_SWITCH_DATA", run of 2026-12-07, and the box stayed up). Done when the 0 mm
        goal arrives, or when the forks read set_down_ok_mm or lower for 1 s."""
        # Created only now: pick_back refuses to run while the lift topic has another
        # publisher, so the bridge does not keep one.
        pub = self.create_publisher(Float64, 'forklift/target_height_mm', 10)
        try:
            t0 = time.monotonic()
            while pub.get_subscription_count() == 0 and time.monotonic() - t0 < 3.0:
                time.sleep(0.05)
            if pub.get_subscription_count() == 0:
                return False, 'no lift node (forklift_operate / sim_forklift)', False
            approach = float(getattr(self, 'set_down_approach_mm', 0.0) or 0.0)
            goals = [approach, self.set_down_mm] \
                if self.set_down_mm <= 0.0 < approach else [self.set_down_mm]
            deadline = time.monotonic() + self.set_down_timeout
            for i, goal in enumerate(goals):
                ok, reason, canceled = self.lower_to(goal_handle, pub, goal,
                                                     last=i == len(goals) - 1,
                                                     deadline=deadline)
                if not ok:
                    return ok, reason, canceled
            self.feedback(goal_handle, SetDownBox, 'forks down; the box settles')
            t_end = self.now_s() + self.set_down_settle
            while self.now_s() < t_end:
                if goal_handle.is_cancel_requested:
                    return False, 'canceled', True
                time.sleep(0.05)
            self.feedback(goal_handle, SetDownBox, 'box on the floor')
            return True, '', False
        finally:
            self.destroy_publisher(pub)

    def lower_to(self, goal_handle, pub, goal_mm, last, deadline):
        """One lift goal of the set-down: (ok, reason, canceled)."""
        self.status['lift'], self.status['lift_ack'] = '', False
        pub.publish(Float64(data=goal_mm))
        t_start = last_pub = time.monotonic()
        low_since = None
        self.feedback(goal_handle, SetDownBox, f'lowering to {goal_mm:.0f} mm')
        while True:
            if goal_handle.is_cancel_requested:
                return False, 'canceled', True
            state, acked = self.status['lift'], self.status['lift_ack']
            now = time.monotonic()
            if not acked and now - last_pub > 1.0:
                # not taken (WAIT_SWITCH_DATA: no fresh D3/D5, or still settling): again
                pub.publish(Float64(data=goal_mm))
                last_pub = now
            low = self.low_height()
            low_since = (low_since or now) if low is not None else None
            if acked and state.startswith('FAULT'):
                return False, 'lift: ' + state, False
            if acked and state.startswith('GOAL_NOT_REACHED') and low is None:
                # "Motor detenido fuera de la tolerancia: meta=28, posición=0": a few counts
                # off the 2 mm goal is still down (run of 2026-12-07: the box was set down
                # at 0, this was read as a failure and the robot drove back in with it)
                pos_mm = self.stopped_mm(state)
                if pos_mm is not None and pos_mm <= self.set_down_ok_mm:
                    self.get_logger().info(
                        f'SetDownBox: the lift stopped at {pos_mm:.1f} mm ("{state}"): '
                        'down, the box is set down')
                    time.sleep(0.3)
                    return True, '', False
                if now - t_start < 1.5:
                    time.sleep(0.05)              # the height topic may lag the state
                    continue
                return False, 'lift: ' + state, False
            if acked and state == 'ARRIVED':
                time.sleep(0.3)                     # forklift_operate free for the next goal
                return True, '', False
            # the 0 mm goal refused again and again (stale D3/D5) with the forks at the
            # bottom already: after switch_retry_s of tries, down is down
            if low_since is not None and now - low_since >= 1.0 and \
                    (acked or (last and now - t_start >= self.switch_retry_s)):
                if last:
                    self.get_logger().info(
                        f'SetDownBox: forks down at {low:.1f} mm (lift state '
                        f'"{state or "-"}", no ARRIVED of the {goal_mm:.0f} mm goal): '
                        'the box is set down')
                return True, '', False
            if now > deadline:
                h = getattr(self, 'height', (None, 0.0))[0]
                return False, (f'lift did not arrive in {self.set_down_timeout:.0f} s '
                               f'({goal_mm:.0f} mm goal {"taken" if acked else "never taken"}, '
                               f'state "{state or "-"}", height '
                               f'{"-" if h is None else f"{h:.1f} mm"})'), False
            time.sleep(0.05)


def main(args=None):
    rclpy.init(args=args)
    node = ForkliftBridge()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
