"""Start-up zero of the real lift for the full program (the trial dashboard's 'Cero').

forklift_operate does not search its zero on its own: it waits in READY_STOPPED until
someone sends a 0 mm goal on /forklift/target_height_mm, lowers the forks to the
bottom switch (D3/D5), confirms the contact and only then publishes
/forklift/current_height_mm. In the teammate's trial the dashboard sends that 0 mm;
in the full program this node does, with the dashboard's tested sequence
(trial_dashboard_core.ZeroCoordinator): one 0 mm goal, its acknowledgement
("GOAL_SENT 0.00 mm"), then the arrival at the switch with a height of about 0 mm.
A refused or failed zero is retried (up to --attempts). Once the zero is confirmed it
closes its publisher (the lift then only takes goals from the bridge / pick_back) and
stays idle, so the Program Manager sees it running.

Usage: ros2 run main_ros forklift_home [--attempts 3]
"""

import argparse
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String

from .trial_dashboard_core import ZeroCoordinator


class ForkliftHome(Node):
    def __init__(self, attempts):
        super().__init__('forklift_home')
        self.attempts_left = attempts
        self.zero = ZeroCoordinator(True)
        self.state = self.state_at = self.ack_at = None
        self.height = self.height_at = None
        self.retry_at = None
        self.done = False
        self.pub = self.create_publisher(Float64, 'forklift/target_height_mm', 10)
        self.create_subscription(String, 'forklift/state', self.on_state, 10)
        self.create_subscription(Float64, 'forklift/current_height_mm', self.on_height, 10)
        self.create_timer(0.1, self.tick)
        self.get_logger().info('start-up zero: waiting for forklift_operate (READY_STOPPED)')

    def on_state(self, msg):
        now = time.monotonic()
        if msg.data != self.state:
            self.get_logger().info('lift state: ' + msg.data)
        self.state, self.state_at = msg.data, now
        if msg.data.startswith('GOAL_SENT 0.00 mm'):
            self.ack_at = now

    def on_height(self, msg):
        self.height, self.height_at = msg.data, time.monotonic()

    def tick(self):
        if self.done:
            return
        now = time.monotonic()
        if self.retry_at is not None:
            if now < self.retry_at:
                return
            self.retry_at = None
            self.zero = ZeroCoordinator(True)
        subs = self.pub.get_subscription_count()
        event = self.zero.update(now, self.state, self.state_at, self.ack_at,
                                 self.height, self.height_at, subs, 1)
        if event == 'send':
            self.pub.publish(Float64(data=0.0))
            self.get_logger().info('0 mm sent: lowering the forks to the bottom switch (D3/D5)')
        elif event == 'done':
            self.done = True
            self.destroy_publisher(self.pub)
            self.get_logger().info(f'zero confirmed at the bottom switch: height '
                                   f'{self.height:.1f} mm; the lift is ready')
        elif event == 'failed':
            self.attempts_left -= 1
            if self.attempts_left <= 0:
                self.get_logger().error('start-up zero failed: ' + self.zero.error)
                return
            self.get_logger().warn(f'start-up zero failed ({self.zero.error}); '
                                   f'trying again in 3 s ({self.attempts_left} left)')
            self.retry_at = now + 3.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempts', type=int, default=3)
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = ForkliftHome(max(1, args.attempts))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
