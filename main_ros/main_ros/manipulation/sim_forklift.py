#!/usr/bin/env python3
"""ROS interface for the two-stage Isaac Sim forklift.

The optional startup height holds the forks clear of the ground before the
Program Manager starts mapping. /forklift/ready is emitted only after this
height has been reached. The normal PickBox / SetDownBox interface is unchanged.
"""
# Author: Raymundo Gomez
import math

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, Float64, String
    from std_srvs.srv import Trigger
except ImportError:
    rclpy = None
    Node = object


class LiftModel:
    """The lift's state machine, without ROS."""

    def __init__(self, max_height_mm=246.0, speed_mm_s=70.0, tolerance_mm=2.0,
                 settle_s=0.3, timeout_s=15.0, startup_height_mm=-1.0):
        self.max_h = max_height_mm
        self.speed = speed_mm_s
        self.tol = tolerance_mm
        self.settle_s = settle_s
        self.timeout_s = timeout_s
        if not all(math.isfinite(v) and v > 0 for v in
                   (max_height_mm, speed_mm_s, tolerance_mm, settle_s, timeout_s)):
            raise ValueError('lift limits, tolerance and timing must be finite and positive')
        if startup_height_mm != -1.0 and not 0 <= startup_height_mm <= max_height_mm:
            raise ValueError('startup_height_mm must be -1 (disabled) or a valid height')
        self.startup_height = startup_height_mm
        self.startup_sent = False
        self.startup_ready = False
        self.height = None
        self.command = None
        self.goal = None
        self.goal_since = None
        self.near_since = None
        self.state = 'READY_STOPPED'
        self.events = []

    def measure(self, height_mm):
        if not math.isfinite(height_mm):
            return
        self.height = height_mm
        if self.command is None:
            self.command = height_mm

    def set_goal(self, goal_mm, now):
        if not math.isfinite(goal_mm) or not 0.0 <= goal_mm <= self.max_h:
            self.state = f'FAULT: goal {goal_mm} mm outside 0..{self.max_h:.0f} mm'
            self.goal = None
            return False
        if self.height is None:
            self.state = 'FAULT: no lift position yet (/joint_states)'
            self.goal = None
            return False
        self.goal = float(goal_mm)
        self.goal_since = now
        self.near_since = None
        self.events.append(f'GOAL_SENT {self.goal:.2f} mm (sim)')
        self.state = 'MOVING'
        return True

    def stop(self):
        """Hold the lift where it is; keep the existing ROS stop contract."""
        if self.height is not None:
            self.command = self.height
        self.goal = None
        self.events.append('STOPPED')
        self.state = 'READY_STOPPED'
        # Do not automatically restart a canceled startup lift movement.
        self.startup_sent = True

    def step(self, now, dt):
        """Advance the ramp; returns the command to send (mm) or None."""
        if self.height is not None and not self.startup_sent:
            self.startup_sent = True
            if self.startup_height >= 0:
                self.set_goal(self.startup_height, now)
            else:
                self.startup_ready = True
        if self.goal is None or self.command is None:
            return self.command
        delta = self.goal - self.command
        stride = self.speed * max(dt, 0.0)
        if abs(delta) <= stride:
            self.command = self.goal
        else:
            self.command += math.copysign(stride, delta)
        if (self.height is not None and self.command == self.goal and
                abs(self.height - self.goal) <= self.tol):
            if self.near_since is None:
                self.near_since = now
            if now - self.near_since >= self.settle_s:
                self.state = 'ARRIVED'
                if self.startup_height >= 0 and self.goal == self.startup_height:
                    self.startup_ready = True
        else:
            self.near_since = None
            if self.state == 'ARRIVED':
                self.state = 'MOVING'
                # A later tracking disturbance gets its own recovery interval.
                self.goal_since = now
        if self.state != 'ARRIVED' and now - self.goal_since > self.timeout_s:
            self.state = (f'GOAL_NOT_REACHED: at {self.height:.3f} mm, goal {self.goal:.3f} mm '
                          f'after {self.timeout_s:.0f} s')
            self.goal = None
        return self.command


class SimForklift(Node):
    def __init__(self):
        super().__init__('sim_forklift')
        p = self.declare_parameter
        p('joint_command_topic', '/forklift/joint_command')
        p('joint_states_topic', '/joint_states')
        p('mast_joint', 'forklift_mast_slide_joint')
        p('fork_joint', 'forklift_fork_slide_joint')
        p('max_height_mm', 246.0)
        p('speed_mm_s', 70.0)
        p('tolerance_mm', 2.0)
        p('timeout_s', 15.0)
        p('rate_hz', 20.0)
        p('startup_height_mm', -1.0)
        p('joint_state_max_age_s', 0.8)
        g = lambda n: self.get_parameter(n).value
        self.mast, self.fork = g('mast_joint'), g('fork_joint')
        self.model = LiftModel(float(g('max_height_mm')), float(g('speed_mm_s')),
                               float(g('tolerance_mm')), timeout_s=float(g('timeout_s')),
                               startup_height_mm=float(g('startup_height_mm')))
        self.max_age = float(g('joint_state_max_age_s'))
        self.last_measure = None
        self.last_state = None
        self.last_log = -math.inf
        self.cmd_pub = self.create_publisher(JointState, g('joint_command_topic'), 10)
        self.height_pub = self.create_publisher(Float64, 'forklift/current_height_mm', 10)
        self.state_pub = self.create_publisher(String, 'forklift/state', 10)
        self.ready_pub = self.create_publisher(Bool, 'forklift/ready', 10)
        self.create_subscription(Float64, 'forklift/target_height_mm', self.on_goal, 10)
        self.create_subscription(JointState, g('joint_states_topic'), self.on_joints, 10)
        self.create_service(Trigger, 'forklift/stop', self.on_stop)
        self.last_tick = self.now_s()
        self.create_timer(1.0 / max(1.0, float(g('rate_hz'))), self.tick)
        self.get_logger().info(
            f'sim forklift: {self.mast} + {self.fork}; '
            f'tolerance={self.model.tol:.3f} mm, startup={self.model.startup_height:.1f} mm')

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def fresh(self, now):
        return self.last_measure is not None and 0 <= now-self.last_measure <= self.max_age

    def on_joints(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if self.mast in pos and self.fork in pos:
            height = 1000.0 * (pos[self.mast] + pos[self.fork])
            if math.isfinite(height):
                self.model.measure(height)
                self.last_measure = self.now_s()

    def on_goal(self, msg):
        now = self.now_s()
        if not self.fresh(now) or (self.model.startup_height >= 0 and not self.model.startup_ready):
            self.get_logger().warn('lift goal rejected: waiting for fresh joints/startup clearance')
            return
        # An explicitly disabled startup must not overwrite a normal command.
        if self.model.startup_height < 0:
            self.model.startup_sent = self.model.startup_ready = True
        if self.model.set_goal(float(msg.data), now):
            self.get_logger().info(f'lift goal {msg.data:.3f} mm')
        else:
            self.get_logger().warn(self.model.state)
        self.flush_events()

    def on_stop(self, _req, res):
        if not self.fresh(self.now_s()):
            res.success, res.message = False, 'no fresh lift joint feedback'
            return res
        self.model.stop()
        self.send(self.model.command)
        res.success, res.message = True, 'lift held where it is (sim)'
        return res

    def flush_events(self):
        for event in self.model.events:
            self.state_pub.publish(String(data=event))
        self.model.events.clear()

    def send(self, height_mm):
        if height_mm is None:
            return
        half = max(0.0, height_mm) / 2000.0
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = [self.mast, self.fork]
        js.position = [half, half]
        self.cmd_pub.publish(js)

    def tick(self):
        now = self.now_s()
        dt, self.last_tick = now - self.last_tick, now
        if not self.fresh(now):
            # Do not manufacture fresh measured height/ARRIVED messages from old samples.
            self.model.near_since = None
            if self.model.state == 'ARRIVED' and self.model.goal is not None:
                self.model.state = 'MOVING'
                self.model.goal_since = now
            self.send(self.model.command)
            return
        self.send(self.model.step(now, dt))
        self.flush_events()
        self.height_pub.publish(Float64(data=float(self.model.height)))
        self.state_pub.publish(String(data=self.model.state))
        if self.model.startup_ready:
            self.ready_pub.publish(Bool(data=True))
        state = self.model.state
        if state != self.last_state or (state == 'MOVING' and now-self.last_log >= 1.0):
            goal = self.model.goal
            error = '' if goal is None else f', error={self.model.height-goal:+.3f} mm'
            self.get_logger().info(f'{state}: measured={self.model.height:.3f} mm{error}')
            self.last_log = now
        self.last_state = state


def main(args=None):
    rclpy.init(args=args)
    node = SimForklift()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
