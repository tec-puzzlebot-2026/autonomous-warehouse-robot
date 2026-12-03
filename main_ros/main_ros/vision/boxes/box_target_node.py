#!/usr/bin/env python3
"""
box_target_node.py - ROS 2 (Humble) node: camera image -> near_box.py -> the ONE box to manipulate.

Runtime copy of training_m2/scripts/box_target_node.py (installed as `box_target`), with
two additions for the Program Manager: an on/off switch (~/enable, std_msgs/Bool, and the
`enabled` parameter), so only one network runs at a time on the Jetson, and the box's
outline (`polygon`, image pixels) in the JSON, used to accept only the QR code that lies
inside the target box.

    ros2 run main_ros box_target --ros-args -p model:=/home/puzzlebot/models/best.engine
    ros2 topic echo /box_target/target

The same executable also runs as the FAR detector (node name box_far, the full-frame
model boxes_seg_v1 and settings with the whole frame as ROI and a small min size):
it then publishes the nearest box seen anywhere in the image on /box_far/target.

Or without installing:  python3 box_target_node.py --ros-args -p model:=...

Parameters
    model         .engine / .onnx / .pt  (near_box.yaml is read from the same folder)
    settings      optional path to another near_box.yaml
    enabled       start processing images (default true); ~/enable switches it at runtime
    max_rate_hz   process at most this many frames per second (0 = every frame)
    backend       auto | tensorrt | onnxruntime | ultralytics
    image_topic   default /camera/image_raw - use the topic your TRAINING bags were recorded
                  from (raw vs colour-corrected look different to the network)
Publishes
    /box_target/target  std_msgs/String, JSON:
        {"found": true, "name": "box_drinks", "cls": 1, "conf": 0.91,
         "box": [x1, y1, x2, y2], "center": [u, v], "size_px": 212.0,
         "offset_x": -0.12,               # (u - W/2) / (W/2): <0 box left of centre, steer left
         "rect": {"center": [..], "size": [w, h], "angle_deg": a},   # outline fit (seg models)
         "touches": {"bottom": true, ...},  # box cut by the frame/ROI edge
         "stamp": 12.34, "ms": 31.2, "n_det": 3,
         "all": [[x1, y1, x2, y2, conf], ...]}  # every box above min_size_px, largest first
                                                 # (the far detector: the state machine skips
                                                 # boxes it already handled and takes the next)
        {"found": false, ...} when nothing near is seen.
    /box_target/debug   sensor_msgs/Image (bgr8), ONLY computed while someone subscribes
    /box_target/status  std_msgs/String, JSON, 1 Hz, ONLY once the model has loaded and run
                        one warm-up frame: {"ready": true, "backend": ..., "enabled": ...}.
                        The Program Manager waits for it (a node that exists but whose
                        model failed to load is not ready).
The camera is subscribed only while enabled (a disabled detector costs nothing), and
frames are deserialized only when processed (max_rate_hz skips them as raw bytes).
Images are processed newest-first with a depth-1 best-effort queue: if inference is slower
than the camera, old frames are dropped instead of piling up latency.
"""
import json
import os
import sys
import time

import cv2

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

try:
    from .near_box import NearBoxDetector, draw
except ImportError:                                    # run as a plain script
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from near_box import NearBoxDetector, draw


def image_to_bgr(msg):
    """sensor_msgs/Image -> HxWx3 BGR uint8 (no cv_bridge needed)."""
    ch = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}.get(msg.encoding)
    if ch is None:
        raise ValueError("unsupported encoding " + msg.encoding)
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch)
    if msg.encoding == "rgb8":
        return a[:, :, ::-1]
    if msg.encoding == "bgra8":
        return a[:, :, :3]
    if msg.encoding == "rgba8":
        return a[:, :, 2::-1]
    if msg.encoding == "mono8":
        return np.repeat(a, 3, axis=2)
    return a


def warm_up(det, frame_wh):
    """One grey frame through the whole pipeline: the first inference is the slow one
    (TensorRT/CUDA set-up), and a broken model fails here, at start-up, not mid-mission.
    Returns the time it took (ms)."""
    w, h = [int(v) for v in frame_wh]
    t0 = time.perf_counter()
    det.detect(np.full((h, w, 3), 114, np.uint8))
    if hasattr(det, "prev"):
        det.prev = None
    return 1e3 * (time.perf_counter() - t0)


def bgr_to_image(img, header):
    m = Image()
    m.header = header
    m.height, m.width = img.shape[:2]
    m.encoding, m.is_bigendian, m.step = "bgr8", 0, img.shape[1] * 3
    m.data = np.ascontiguousarray(img).tobytes()
    return m


class BoxTargetNode(Node):
    def __init__(self, node_name="box_target", **kwargs):
        # node_name / kwargs (parameter_overrides): several detectors in one process
        # (vision_host.py, one CUDA context for all of them on the Jetson)
        super().__init__(node_name, **kwargs)
        self.enabled = bool(self.declare_parameter("enabled", True).value)
        rate = float(self.declare_parameter("max_rate_hz", 0.0).value)
        self.min_period = 1.0 / rate if rate > 0 else 0.0
        self.last_t = 0.0
        model = self.declare_parameter("model", "").value
        settings = self.declare_parameter("settings", "").value or None
        backend = self.declare_parameter("backend", "auto").value
        topic = self.declare_parameter("image_topic", "/camera/image_raw").value
        if not model:
            raise SystemExit("set the model parameter:  --ros-args -p model:=/path/best.engine")
        try:
            self.det = NearBoxDetector(os.path.expanduser(model), settings, backend)
            warm_ms = warm_up(self.det, self.det.s["frame"])
            if self.det.net_note:
                self.get_logger().info(self.det.net_note)
        except BaseException as e:                  # SystemExit too (net size mismatch)
            self.get_logger().fatal("model %s did NOT load: %s: %s"
                                    % (model, type(e).__name__, e))
            self.destroy_node()
            raise
        # Overrides of the yaml (0 / empty = keep the yaml's): a higher confidence and
        # the carton colour gate (near_box.py), so walls and markers are not boxes.
        min_conf = float(self.declare_parameter("min_conf", 0.0).value)
        if min_conf > 0:
            self.det.s["conf"] = min_conf
        # from low_conf up to conf: listed apart as weak detections (the docking, which
        # knows where its box is, can use them)
        low_conf = float(self.declare_parameter("low_conf", 0.0).value)
        if low_conf > 0:
            self.det.s["low_conf"] = low_conf
        min_color = float(self.declare_parameter("min_color_fraction", -1.0).value)
        if min_color >= 0:
            self.det.s["min_color_fraction"] = min_color
        # largest | closest (near_box.select_target): "" = the yaml's (largest by default)
        select = str(self.declare_parameter("select", "").value or "").strip().lower()
        if select in ("largest", "closest"):
            self.det.s["select"] = select
        lo = list(self.declare_parameter("hsv_lower", [0]).value)
        hi = list(self.declare_parameter("hsv_upper", [0]).value)
        if len(lo) == 3 and len(hi) == 3:
            self.det.s["hsv_lower"], self.det.s["hsv_upper"] = lo, hi
        s = self.det.s
        self.get_logger().info(
            "backend %s | roi %s -> net %s | min size %s px | conf >= %.2f | carton colour "
            ">= %.0f %% | target: %s | topic %s | warm-up %.0f ms" % (
                self.det.be.name, s["roi"], s["net"], s["min_size_px"], float(s["conf"]),
                100 * float(s.get("min_color_fraction", 0)), s.get("select", "largest"),
                topic, warm_ms))

        self.topic = topic
        self.qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                              history=HistoryPolicy.KEEP_LAST)
        self.sub = None
        self.pub = self.create_publisher(String, "~/target", 10)
        self.pub_dbg = self.create_publisher(Image, "~/debug", 1)
        self.create_subscription(Bool, "~/enable", self.on_enable, 10)
        self.n, self.t_sum, self.t_log = 0, 0.0, time.time()
        self.last_ms = None
        self._subscribe(self.enabled)
        self.pub_status = self.create_publisher(String, "~/status", 1)
        self.create_timer(1.0, self.publish_status)
        self.publish_status()

    def publish_status(self):
        self.pub_status.publish(String(data=json.dumps({
            "ready": True, "backend": self.det.be.name, "enabled": self.enabled,
            "ms": self.last_ms})))

    def _subscribe(self, on):
        """Camera subscription only while enabled; raw bytes, deserialized when used."""
        if on and self.sub is None:
            self.sub = self.create_subscription(Image, self.topic, self.on_raw, self.qos, raw=True)
        elif not on and self.sub is not None:
            self.destroy_subscription(self.sub)
            self.sub = None

    def on_raw(self, raw):
        if not self.enabled:
            return
        now = time.monotonic()
        if self.min_period and now - self.last_t < self.min_period:
            return
        self.last_t = now
        self.process(deserialize_message(raw, Image))

    def on_enable(self, msg):
        if bool(msg.data) != self.enabled:
            self.enabled = bool(msg.data)
            self.det.prev = None                    # forget the last target when switched
            self.get_logger().info("enabled" if self.enabled else "disabled (no inference)")
            self._subscribe(self.enabled)
            if not self.enabled:
                self.pub.publish(String(data=json.dumps({"found": False, "disabled": True})))

    def process(self, msg):
        try:
            frame = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        t0 = time.perf_counter()
        self.det.dropped = {}
        target = self.det.detect(frame)
        ms = 1e3 * (time.perf_counter() - t0)
        self.last_ms = round(ms, 1)

        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        out = {"found": target is not None, "stamp": stamp, "ms": round(ms, 1), "n_det": self.det.n_det,
               "all": self.det.all_boxes, "dropped": self.det.dropped,
               "weak": getattr(self.det, "weak_boxes", [])}
        wt = getattr(self.det, "weak_target", None)
        if target is None and wt is not None:
            # confident box the colour gate dropped, with its outline: not "found", but a
            # node already tracking a box may use it (restocking's visual servo)
            weak = {k: v for k, v in wt.items() if k not in ("polygon", "rect")}
            poly = wt.get("polygon")
            if poly is not None and len(poly) >= 3:
                poly = cv2.approxPolyDP(np.asarray(poly, np.float32).reshape(-1, 1, 2), 2.0, True)
                weak["polygon"] = [[round(float(u), 1), round(float(v), 1)]
                                   for u, v in poly.reshape(-1, 2)[:60]]
            out["weak_target"] = weak
            out["frame"] = [int(frame.shape[1]), int(frame.shape[0])]
        if target is not None:
            W = frame.shape[1]
            out.update({k: v for k, v in target.items() if k != "polygon"})
            poly = target.get("polygon")
            if poly is not None and len(poly) >= 3:
                poly = cv2.approxPolyDP(np.asarray(poly, np.float32).reshape(-1, 1, 2), 2.0, True)
                out["polygon"] = [[round(float(u), 1), round(float(v), 1)]
                                  for u, v in poly.reshape(-1, 2)[:60]]
            out["frame"] = [int(frame.shape[1]), int(frame.shape[0])]
            out["offset_x"] = (target["center"][0] - W / 2.0) / (W / 2.0)
        self.pub.publish(String(data=json.dumps(out, default=float)))

        if self.pub_dbg.get_subscription_count() > 0:      # drawing costs CPU: only when watched
            self.pub_dbg.publish(bgr_to_image(draw(frame, target, self.det.s), msg.header))

        self.n += 1
        self.t_sum += ms
        if time.time() - self.t_log > 10.0:
            self.get_logger().info("%.1f frames/s processed, detector %.1f ms/frame" % (
                self.n / (time.time() - self.t_log), self.t_sum / max(self.n, 1)))
            self.n, self.t_sum, self.t_log = 0, 0.0, time.time()


def main(args=None):
    rclpy.init(args=args)
    node = BoxTargetNode()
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