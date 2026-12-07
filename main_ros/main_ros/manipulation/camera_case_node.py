"""ROS 2 camera-only classifier for the three support cases."""

import argparse
from collections import Counter, deque
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

from .control_forklift.support_case import SIN_CLASIFICAR, classify_image


def image_to_bgr(message):
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}
    count = channels.get(message.encoding)
    if count is None or message.step < message.width * count:
        raise ValueError("Formato de imagen no admitido: " + message.encoding)
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if raw.size < message.height * message.step:
        raise ValueError("Imagen incompleta")
    pixels = raw[:message.height * message.step].reshape(message.height, message.step)
    pixels = pixels[:, :message.width * count].reshape(message.height, message.width, count)
    conversions = {"rgb8": cv2.COLOR_RGB2BGR,
                   "bgra8": cv2.COLOR_BGRA2BGR,
                   "rgba8": cv2.COLOR_RGBA2BGR}
    return pixels if message.encoding == "bgr8" else cv2.cvtColor(
        pixels, conversions[message.encoding])


class CameraCaseNode(Node):
    def __init__(self, image_topic, rate_hz, on_demand=False):
        super().__init__("forklift_camera_case")
        self.image_topic = image_topic
        self.image_sub = None
        self.rate_interval = 1.0 / rate_hz
        self.last_processed = 0.0
        self.last_image = 0.0
        self.last_published = 0.0
        self.current = SIN_CLASIFICAR
        self.history = deque(maxlen=7)
        self.publisher = self.create_publisher(String, "/forklift/support_case", 10)
        # on_demand: the camera images (decoded in Python, ~15 a second) only while
        # the forklift bridge asks for the case, during a pick (the 2 GB Jetson)
        self.on_demand = on_demand
        if on_demand:
            self.create_subscription(Bool, "/forklift/support_case/enable",
                                     self.on_enable, 10)
        else:
            self.subscribe(True)
        self.create_timer(0.2, self.check_camera)
        self.get_logger().info("Clasificando solo por imagen: " + image_topic
                               + (" (solo cuando se pide)" if on_demand else ""))

    def subscribe(self, on):
        if on and self.image_sub is None:
            self.image_sub = self.create_subscription(Image, self.image_topic, self.on_image,
                                                      qos_profile_sensor_data)
        elif not on and self.image_sub is not None:
            self.destroy_subscription(self.image_sub)
            self.image_sub = None

    def on_enable(self, msg):
        if bool(msg.data) != (self.image_sub is not None):
            self.get_logger().info("Clasificación activada" if msg.data
                                   else "Clasificación en pausa")
            self.history.clear()
            self.subscribe(bool(msg.data))

    def publish(self, label, now):
        changed = label != self.current
        if changed:
            self.current = label
            self.get_logger().info("Caso: " + label)
        if changed or now - self.last_published >= 1.0:
            self.publisher.publish(String(data=label))
            self.last_published = now

    def on_image(self, message):
        now = time.monotonic()
        self.last_image = now
        if now - self.last_processed < self.rate_interval:
            return
        self.last_processed = now
        try:
            observed = classify_image(image_to_bgr(message))
        except (ValueError, cv2.error) as exc:
            self.get_logger().warning(str(exc))
            observed = SIN_CLASIFICAR
        # Invalidate the previous case as soon as the scene disagrees.  A
        # different physical support must earn a fresh stable vote before R.
        if self.current != SIN_CLASIFICAR and observed != self.current:
            self.publish(SIN_CLASIFICAR, now)
            self.history.clear()
        self.history.append(observed)
        counts = Counter(self.history)
        stable = counts.most_common(1)[0][0] if counts else SIN_CLASIFICAR
        if counts.get(stable, 0) < 5:
            stable = SIN_CLASIFICAR
        self.publish(stable, now)

    def check_camera(self):
        now = time.monotonic()
        if now - self.last_image > 1.0:
            self.history.clear()
            self.publish(SIN_CLASIFICAR, now)


def main():
    parser = argparse.ArgumentParser(description="Clasifica piso, rack o plataforma usando solo cámara")
    parser.add_argument("--image-topic", default="/camera/image_rect")
    parser.add_argument("--rate-hz", type=float, default=5.0)
    parser.add_argument("--on-demand", action="store_true",
                        help="imágenes solo mientras /forklift/support_case/enable es true")
    cli = sys.argv
    args = parser.parse_args(remove_ros_args(cli)[1:])
    if not 0 < args.rate_hz <= 30:
        parser.error("--rate-hz debe estar entre 0 y 30")
    rclpy.init(args=cli)
    node = CameraCaseNode(args.image_topic, args.rate_hz, args.on_demand)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
