#!/usr/bin/env python3
"""
qr_reader_node.py — read the QR codes on the boxes (OpenCV, no network)

Each box carries a QR code on one of its faces, about half the size of the face. The
code is one of the printed texts in config/qr_companies.yaml (e.g. "EMEZON-03");
this node reports its company (soriene, emezon or walnut). This node decodes every QR code
in the image and reports its text and its four corners, so the restocking state
machine can keep only the code that lies inside the target box's outline (and
never mix up the data of a box standing next to it).

Subscribes  image_topic (default /camera/image_raw)
            camera_info_topic (default '': none): when set, image_topic is the
              distorted raw image and every corner is moved into image_rect's pixels
              (the real robot: raw is twice as sharp, so small codes read, while the
              box outlines the corners are paired with come from image_rect)
            ~/enable (std_msgs/Bool): switch decoding on/off
Publishes   ~/codes (std_msgs/String, JSON):
              {"stamp": 12.3, "frame": [640, 480],
               "codes": [{"text": "walnut", "raw": "WALNUT-02", "corners": [[u, v] x 4]}],
               "located": [[[u, v] x 4], ...]}
            located: every QR pattern found, decoded or not (at a slant a code is often
            found but not read): it shows which face of a box is the front.
            An empty "codes" list when nothing was decoded (the state machine then
            knows the image was looked at).

Parameters  enabled (default false: only on while a box is inspected), max_rate_hz,
            upscale (decode on an enlarged image when codes are small, default 1.0),
            known_texts (only these companies are reported; [] = every company),
            companies_file ('' = config/qr_companies.yaml of the installed package;
            'none' = report the raw QR text, no table),
            subscribe_when_enabled (default false: always subscribed; true: the image
            is subscribed only while enabled, so the camera does not convert and send
            a second image stream the rest of the time: the Jetson).
"""
# Author: Raymundo Gomez

import json
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

from main_ros.vision.boxes.box_target_node import image_to_bgr
from main_ros.vision.qr.decode import (decode_qr, load_companies, locate_qr, make_detectors,
                                       raw_to_rect, zbar_available, zxing_available)

try:
    from sensor_msgs.msg import CameraInfo
except ImportError:                     # pragma: no cover - the test stubs
    CameraInfo = None


class QrReaderNode(Node):
    def __init__(self):
        super().__init__('qr_reader')
        p = self.declare_parameter
        self.enabled = bool(p('enabled', False).value)
        rate = float(p('max_rate_hz', 5.0).value)
        self.min_period = 1.0 / rate if rate > 0 else 0.0
        self.upscale = float(p('upscale', 1.0).value)
        self.known = tuple(p('known_texts', ['soriene', 'emezon', 'walnut']).value)
        topic = p('image_topic', '/camera/image_raw').value
        info_topic = p('camera_info_topic', '').value
        self.on_demand = bool(p('subscribe_when_enabled', False).value)
        # false (Jetson): when zxing / zbar read nothing, do not try OpenCV's detectors
        # as well (they took the reader to ~95 % of a core on the Nano)
        self.opencv_fallback = bool(p('opencv_fallback', True).value)
        table = p('companies_file', '').value
        self.companies = None
        if table != 'none':
            if not table:
                from ament_index_python.packages import get_package_share_directory
                table = f"{get_package_share_directory('main_ros')}/config/qr_companies.yaml"
            self.companies = load_companies(table)
        self.detector = make_detectors()            # ArUco-based first, then classic
        self.last_t = 0.0
        self.topic = topic
        self.qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                              history=HistoryPolicy.KEEP_LAST)
        self.image_sub = None
        self.rectify = None                         # (K, D, R, P) once camera_info came
        self.needs_info = bool(info_topic)
        if self.needs_info:
            self.create_subscription(CameraInfo, info_topic, self.on_info, self.qos)
        if self.enabled or not self.on_demand:
            self._subscribe(True)
        self.create_subscription(Bool, '~/enable', self.on_enable, 10)
        self.pub = self.create_publisher(String, '~/codes', 10)
        self.get_logger().info(
            f'QR reader on {topic}'
            f'{f" (corners moved to the rectified image with {info_topic})" if info_topic else ""} '
            f'({len(self.companies) if self.companies is not None else "no"} codes known; '
            f'{"enabled" if self.enabled else "disabled until enabled"}; reader: '
            f'{"zxing-cpp, then OpenCV" if zxing_available() else "pyzbar, then OpenCV" if zbar_available() else "OpenCV only"})')
        if not zxing_available() and not zbar_available():
            self.get_logger().warn(
                'neither zxing-cpp nor pyzbar is installed: small codes are hard to read '
                'with OpenCV alone, and an OpenCV without QUIRC (Jetson) reads none '
                '(python3 -m pip install --break-system-packages zxing-cpp, or '
                'pip3 install pyzbar where zxing-cpp does not build)')

    def _subscribe(self, on):
        if on and self.image_sub is None:
            # raw: a frame is deserialized only when it is due (max_rate_hz), not every
            # camera frame
            self.image_sub = self.create_subscription(Image, self.topic, self.on_raw,
                                                      self.qos, raw=True)
        elif not on and self.image_sub is not None:
            self.destroy_subscription(self.image_sub)
            self.image_sub = None

    def on_info(self, msg):
        if self.rectify is None:
            self.get_logger().info(f'camera_info: {msg.width}x{msg.height}, corners '
                                   'moved from the raw to the rectified image')
        self.rectify = (msg.k, msg.d, msg.r, msg.p)

    def on_enable(self, msg):
        if bool(msg.data) != self.enabled:
            self.enabled = bool(msg.data)
            if self.on_demand:
                self._subscribe(self.enabled)
            self.get_logger().info('enabled' if self.enabled else 'disabled')

    def _frame_due(self):
        if not self.enabled:
            return False
        now = time.monotonic()
        if self.min_period and now - self.last_t < self.min_period:
            return False
        self.last_t = now
        return True

    def on_raw(self, raw):
        if self._frame_due():
            self._process(deserialize_message(raw, Image))

    def on_image(self, msg):
        if self._frame_due():
            self._process(msg)

    def _process(self, msg):
        try:
            frame = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        if self.needs_info and self.rectify is None:
            self.get_logger().warn('waiting for camera_info before reporting QR corners',
                                   throttle_duration_sec=5.0)
            return
        codes = decode_qr(frame, self.detector, self.upscale, self.known, self.companies,
                          opencv_fallback=self.opencv_fallback)
        located = [c['corners'] for c in codes] or locate_qr(frame, self.detector)
        if self.rectify is not None:
            for c in codes:
                c['corners'] = raw_to_rect(c['corners'], *self.rectify)
            located = [raw_to_rect(q, *self.rectify) for q in located]
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self.pub.publish(String(data=json.dumps({
            'stamp': stamp, 'frame': [int(frame.shape[1]), int(frame.shape[0])], 'codes': codes,
            'located': located})))


def main(args=None):
    rclpy.init(args=args)
    node = QrReaderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
