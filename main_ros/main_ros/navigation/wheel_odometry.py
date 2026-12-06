"""
wheel_odometry.py — odom -> base_link from the wheels

Two inputs (parameter "input"):
  joint_states  Isaac Sim: wheel joint positions on /joint_states (default)
  encoders      PuzzleBot: wheel angular velocities [rad/s] from the Hackerboard on
                /VelocityEncL and /VelocityEncR (std_msgs/Float32), integrated here
Publishes /wheel/odom and TF odom -> base_link.

Wheel radii and wheelbase (parameter "motion_model"):
  ""            the wheel_radius / wheel_separation parameters (the simulation)
  "calibrated"  navigation/calibration/motion/motion_model.yaml (motion_config: the
                calibration of the real robot: one radius per wheel, the wheelbase,
                and the noise that fills the odometry covariance); a path = that file
"""
import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import JointState
from std_msgs.msg import Float32
from std_srvs.srv import Trigger
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

import numpy as np


def normalize_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class WheelOdometry(Node):

    def __init__(self):
        super().__init__("wheel_odometry")

        # ==========================================
        # ROBOT PARAMETERS
        # ==========================================

        self.declare_parameter("wheel_radius", 0.05)
        self.declare_parameter("wheel_separation", 0.19)

        self.declare_parameter("left_joint", "wheel_left_joint")
        self.declare_parameter("right_joint", "wheel_right_joint")

        self.declare_parameter("left_sign", 1.0)
        self.declare_parameter("right_sign", 1.0)

        self.declare_parameter("publish_tf", True)

        self.declare_parameter("input", "joint_states")      # or "encoders"
        self.declare_parameter("left_topic", "/VelocityEncL")
        self.declare_parameter("right_topic", "/VelocityEncR")
        self.declare_parameter("max_encoder_gap", 0.2)       # s, longer gap: no integration
        # Publish /wheel/odom and TF at most this often (0 = every encoder message).
        # Every TF listener processes each TF message: on the Jetson keep it low.
        self.declare_parameter("publish_rate_hz", 0.0)
        # "" = the two parameters above; "calibrated" = motion_model.yaml; or a path
        self.declare_parameter("motion_model", "")

        self.radius = float(
            self.get_parameter("wheel_radius").value
        )

        self.separation = float(
            self.get_parameter("wheel_separation").value
        )

        # one radius per wheel (the same unless a motion model gives two)
        self.r_left = self.r_right = self.radius
        self.mm, self.mm_source = None, ""
        mm_param = str(self.get_parameter("motion_model").value or "").strip()
        if mm_param:
            from main_ros.navigation.motion_config import motion_model_path
            from main_ros.navigation.motion_model import MotionModel
            path = motion_model_path(None if mm_param == "calibrated" else mm_param)
            if not path.is_file():
                raise FileNotFoundError(
                    f"motion_model {mm_param}: no {path} (run the motion calibration, "
                    "or leave motion_model empty to use wheel_radius / wheel_separation)")
            self.mm, self.mm_source = MotionModel.load(path), str(path)
            self.r_right, self.r_left = self.mm.r_right, self.mm.r_left
            self.radius, self.separation = self.mm.r, self.mm.L
        # pose covariance, grown with the motion model's noise (when there is one)
        self.P = np.zeros((3, 3))

        self.left_joint = self.get_parameter("left_joint").value
        self.right_joint = self.get_parameter("right_joint").value

        self.left_sign = float(
            self.get_parameter("left_sign").value
        )

        self.right_sign = float(
            self.get_parameter("right_sign").value
        )

        self.publish_tf = bool(
            self.get_parameter("publish_tf").value
        )

        if self.radius <= 0 or self.separation <= 0:
            raise ValueError(
                "Wheel radius and separation must be positive"
            )

        if (
            self.left_sign not in (-1.0, 1.0)
            or self.right_sign not in (-1.0, 1.0)
        ):
            raise ValueError("Wheel signs must be +1 or -1")

        # ==========================================
        # ESTIMATED ROBOT POSE
        # ==========================================

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        self.previous = None
        self.last_log_time = time.monotonic()

        # ==========================================
        # ROS 2 COMMUNICATION
        # ==========================================

        self.odom_pub = self.create_publisher(
            Odometry,
            "/wheel/odom",
            10
        )

        self.input = str(self.get_parameter("input").value)
        self.max_gap = float(self.get_parameter("max_encoder_gap").value)
        rate = float(self.get_parameter("publish_rate_hz").value)
        self.min_pub_ns = int(1e9 / rate) if rate > 0 else 0
        self.last_pub_ns = None
        self.w_left = None
        self.w_right = None
        self.left_at = None
        self.right_at = None
        self.last_enc_ns = None
        self.create_service(Trigger, '/wheel_odometry/reset', self.reset_pose)

        if self.input == "encoders":
            # The Hackerboard publishes both wheels at the same rate; the pose is
            # integrated when the right wheel arrives, with the latest left value.
            self.create_subscription(
                Float32, self.get_parameter("left_topic").value,
                self.on_left, qos_profile_sensor_data)
            self.create_subscription(
                Float32, self.get_parameter("right_topic").value,
                self.on_right, qos_profile_sensor_data)
        elif self.input == "joint_states":
            self.joint_sub = self.create_subscription(
                JointState,
                "/joint_states",
                self.on_joints,
                qos_profile_sensor_data
            )
        else:
            raise ValueError('input must be "joint_states" or "encoders"')

        self.tf_pub = (
            TransformBroadcaster(self)
            if self.publish_tf
            else None
        )

        if self.mm is not None:
            self.get_logger().info(
                f"Wheel odometry started: calibrated {self.mm_source}: "
                f"r_right={self.r_right:.5f} m, r_left={self.r_left:.5f} m, "
                f"wheelbase={self.separation:.5f} m, noise {self.mm.noise_model}, "
                f"input={self.input}")
        else:
            self.get_logger().info(
                f"Wheel odometry started: "
                f"r={self.radius} m, "
                f"track={self.separation} m, "
                f"input={self.input}"
            )

    # ==============================================
    # ENCODER VELOCITIES (real robot)
    # ==============================================

    def on_left(self, msg):
        self.w_left = float(msg.data)
        self.left_at = time.monotonic()

    def on_right(self, msg):
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        w_right = float(msg.data)
        self.w_right = w_right
        self.right_at = time.monotonic()
        previous = self.last_enc_ns
        self.last_enc_ns = now_ns
        if self.w_left is None or previous is None:
            self.publish(now.to_msg(), 0.0, 0.0)
            return
        dt = (now_ns - previous) * 1e-9
        if dt <= 0.0 or dt > self.max_gap or not (
                math.isfinite(self.w_left) and math.isfinite(w_right)):
            return
        if abs(self.w_left) > 30 or abs(w_right) > 30:
            self.get_logger().warn("Implausible wheel speed ignored")
            return
        self.integrate(self.w_left * dt, w_right * dt, dt, now.to_msg())

    def reset_pose(self, _request, response):
        """Zero the local pose only with fresh, stationary wheel telemetry."""
        now = time.monotonic()
        if self.input != 'encoders':
            response.success = False
            response.message = 'reset disponible sólo con encoders del robot real'
        elif (self.left_at is None or self.right_at is None or
              now - self.left_at > .6 or now - self.right_at > .6 or
              self.w_left is None or self.w_right is None or
              not math.isfinite(self.w_left) or not math.isfinite(self.w_right)):
            response.success = False
            response.message = 'faltan velocidades recientes de ambas ruedas'
        elif abs(self.w_left * self.r_left) > .01 or abs(self.w_right * self.r_right) > .01:
            response.success = False
            response.message = 'las ruedas siguen en movimiento'
        else:
            self.x = self.y = self.theta = 0.0
            self.P = np.zeros((3, 3))
            self.previous = None
            self.last_enc_ns = None
            self.last_pub_ns = None
            self.publish(self.get_clock().now().to_msg(), 0.0, 0.0)
            response.success = True
            response.message = 'odometría reiniciada en la posición actual'
            self.get_logger().info(response.message)
        return response

    # ==============================================
    # ENCODER CALLBACK
    # ==============================================

    def on_joints(self, msg):

        # Find wheels by name, never by array position.
        names = {
            name: i
            for i, name in enumerate(msg.name)
        }

        if (
            self.left_joint not in names
            or self.right_joint not in names
        ):
            return

        li = names[self.left_joint]
        ri = names[self.right_joint]

        if len(msg.position) <= max(li, ri):
            return

        left = float(msg.position[li])
        right = float(msg.position[ri])

        if not (
            math.isfinite(left)
            and math.isfinite(right)
        ):
            return

        # ==========================================
        # TIME
        # ==========================================

        stamp_ns = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        if self.previous is None:
            self.previous = (
                stamp_ns,
                left,
                right
            )

            self.publish(
                msg.header.stamp,
                0.0,
                0.0
            )
            return

        old_ns, old_left, old_right = self.previous

        self.previous = (
            stamp_ns,
            left,
            right
        )

        dt = (stamp_ns - old_ns) * 1e-9

        if dt <= 0:

            if dt < 0:
                self.x = 0.0
                self.y = 0.0
                self.theta = 0.0

                self.get_logger().warn(
                    "Simulation clock reset: odometry reset"
                )

            return

        # ==========================================
        # WHEEL ANGULAR DISPLACEMENT
        # ==========================================

        dleft = normalize_angle(
            left - old_left
        )

        dright = normalize_angle(
            right - old_right
        )

        # Reject implausible encoder jumps.
        if (
            abs(dleft / dt) > 30
            or abs(dright / dt) > 30
        ):
            self.get_logger().warn(
                "Implausible wheel jump ignored"
            )
            return

        self.integrate(dleft, dright, dt, msg.header.stamp)

    def integrate(self, dleft, dright, dt, stamp):
        """Advance the pose by wheel rotations dleft, dright [rad] over dt [s]."""
        # ==========================================
        # DIFFERENTIAL DRIVE KINEMATICS
        # ==========================================

        dl = (
            self.r_left
            * self.left_sign
            * dleft
        )

        dr = (
            self.r_right
            * self.right_sign
            * dright
        )

        # Forward displacement.
        ds = (dr + dl) / 2.0

        # Change in orientation.
        dtheta = (
            (dr - dl)
            / self.separation
        )

        # ==========================================
        # INTEGRATE ROBOT POSE
        # ==========================================

        mid_heading = (
            self.theta + dtheta / 2.0
        )

        self.x += (
            ds * math.cos(mid_heading)
        )

        self.y += (
            ds * math.sin(mid_heading)
        )

        if self.mm is not None:
            self.grow_covariance(mid_heading, ds, dright * self.right_sign,
                                 dleft * self.left_sign, dt)

        self.theta = normalize_angle(
            self.theta + dtheta
        )

        # ==========================================
        # ESTIMATE VELOCITIES
        # ==========================================

        linear_velocity = ds / dt
        angular_velocity = dtheta / dt

        self.publish(
            stamp,
            linear_velocity,
            angular_velocity
        )

        # ==========================================
        # DEBUG OUTPUT
        # ==========================================

        if time.monotonic() - self.last_log_time >= 2.0:

            self.get_logger().info(
                f"Wheel odom: "
                f"x={self.x:.3f} "
                f"y={self.y:.3f} "
                f"heading={math.degrees(self.theta):.1f}deg "
                f"v={linear_velocity:.3f}m/s "
                f"w={angular_velocity:.3f}rad/s"
            )

            self.last_log_time = time.monotonic()

    def grow_covariance(self, heading, ds, dright, dleft, dt):
        """P = F P F' + Q of the step, Q from the motion model (motion_model.py)."""
        F = np.array([[1.0, 0.0, -ds * math.sin(heading)],
                      [0.0, 1.0, ds * math.cos(heading)],
                      [0.0, 0.0, 1.0]])
        Q = self.mm.Q((self.x, self.y, heading), dright / dt, dleft / dt, dt)
        self.P = F @ self.P @ F.T + Q

    # ==============================================
    # PUBLISH ODOMETRY AND TF
    # ==============================================

    def publish(self, stamp, v, w):
        if self.min_pub_ns:
            ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            if self.last_pub_ns is not None and 0 <= ns - self.last_pub_ns < self.min_pub_ns:
                return                      # integrated, not published this time
            self.last_pub_ns = ns

        qz = math.sin(self.theta / 2.0)
        qw = math.cos(self.theta / 2.0)

        odom = Odometry()

        odom.header.stamp = stamp
        odom.header.frame_id = "odom"

        odom.child_frame_id = "base_link"

        # Position
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y

        # Orientation quaternion
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        # Robot-frame velocities
        odom.twist.twist.linear.x = v
        odom.twist.twist.angular.z = w

        if self.mm is not None:
            # x, y, yaw of the pose from the calibrated noise (grows with the distance)
            for a, i in enumerate((0, 1, 5)):
                for b, j in enumerate((0, 1, 5)):
                    odom.pose.covariance[6 * i + j] = float(self.P[a, b])
        else:
            # Placeholder covariances (no motion model).
            for i in (0, 7):
                odom.pose.covariance[i] = 0.01
            odom.pose.covariance[35] = 0.02
        for i in (0, 7):
            odom.twist.covariance[i] = 0.04
        odom.twist.covariance[35] = 0.04

        for i in (14, 21, 28):
            odom.pose.covariance[i] = 1000.0
            odom.twist.covariance[i] = 1000.0

        self.odom_pub.publish(odom)

        # Publish odom -> base_link transform.
        if self.tf_pub is not None:

            transform = TransformStamped()

            transform.header = odom.header
            transform.child_frame_id = "base_link"

            transform.transform.translation.x = self.x
            transform.transform.translation.y = self.y

            transform.transform.rotation.z = qz
            transform.transform.rotation.w = qw

            self.tf_pub.sendTransform(transform)


def main(args=None):

    rclpy.init(args=args)

    node = WheelOdometry()

    try:
        rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
