#!/usr/bin/env python3
"""
near_box.py - find THE near box (10-30 cm in front of the robot) fast enough for a Jetson Nano.

Pipeline per frame (no SAM 2 at runtime - SAM 2 is only the offline labeler):
  1. crop the ROI with numpy slicing (zero cost) and scale it to the network size
  2. YOLO11n-seg (or YOLO11n detect) on the small strip: TensorRT FP16 engine, ONNX Runtime
     or Ultralytics
  3. class-agnostic NMS -> drop boxes smaller than min_size_px (far boxes) -> keep the
     largest (stays on the previous target unless another box is clearly bigger)
  4. mask ONLY for that one box: 32 coefficients x prototype grid (a 32 x 3840 product for
     a 320x192 input), instead of masks for every box in the image

Same file is used by the ROS 2 node (box_target_node.py) and as a stand-alone benchmark:

    python3 near_box.py --model best.engine --source 0                  # CSI/USB camera index
    python3 near_box.py --model best.onnx --source clip.mp4 --show
    python3 near_box.py --model best.engine --source frames_dir/ --bench 300

Settings (ROI, network size, thresholds, class names) come from near_box.yaml, which
train_yolo_seg.py writes next to the exported model. Python 3.6+ compatible.
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

DEFAULTS = {
    "classes": ["box_plain", "box_drinks"],
    "frame": [640, 480],
    "roi": [0, 96, 640, 480],
    "net": [320, 192],
    "min_size_px": 100,
    "conf": 0.35,
    # Detections from low_conf up to conf are not boxes, but are listed apart as weak
    # ones (with the colour-gated ones): a node that already tracks a box where one of
    # them is can still use it (the restock docking does), and the log shows how close
    # the model came (best_conf).
    "low_conf": 0.30,
    "nms_iou": 0.5,
    "max_det": 10,
    "sticky": 0.8,
    # Colour gate (0 = off): a detection is kept only if at least this fraction of the
    # pixels in the middle of its box have the carton colour (HSV, OpenCV ranges). It
    # throws out what the network mistakes for a box: a white wall, an ArUco marker.
    "min_color_fraction": 0.0,
    "hsv_lower": [8, 27, 55],
    "hsv_upper": [40, 235, 255],
}


def color_fraction(frame, box, hsv_lower, hsv_upper, inset=0.2):
    """Fraction of the pixels in the middle of `box` (inset on every side) whose colour
    lies in the HSV band."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    dx, dy = inset * (x2 - x1), inset * (y2 - y1)
    c0, c1 = max(0, int(x1 + dx)), min(W, int(x2 - dx))
    r0, r1 = max(0, int(y1 + dy)), min(H, int(y2 - dy))
    if c1 <= c0 or r1 <= r0:
        return 0.0
    hsv = cv2.cvtColor(frame[r0:r1, c0:c1], cv2.COLOR_BGR2HSV)
    inside = cv2.inRange(hsv, np.array(hsv_lower, np.uint8), np.array(hsv_upper, np.uint8))
    return float(np.count_nonzero(inside)) / inside.size


def load_settings(path=None, model_path=None):
    """near_box.yaml given explicitly, or next to the model, or the defaults."""
    s = dict(DEFAULTS)
    if path is None and model_path:
        cand = os.path.join(os.path.dirname(os.path.abspath(model_path)), "near_box.yaml")
        path = cand if os.path.exists(cand) else None
    if path:
        import yaml
        with open(os.path.expanduser(path)) as f:
            s.update(yaml.safe_load(f) or {})
    return s


def roi_for_frame(s, w, h):
    """ROI scaled to the actual frame size (settings are for s['frame'])."""
    fw, fh = s["frame"]
    x0, y0, x1, y1 = s["roi"]
    if (w, h) != (fw, fh):
        x0, x1 = int(round(x0 * w / fw)), int(round(x1 * w / fw))
        y0, y1 = int(round(y0 * h / fh)), int(round(y1 * h / fh))
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


# ----------------------------------------------------------------------------
# Pre-processing (same as Ultralytics LetterBox: scale, centre, pad with 114)
# ----------------------------------------------------------------------------
def preprocess(frame, s, fp16=False):
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = roi_for_frame(s, W, H)
    crop = frame[y0:y1, x0:x1]                       # a view: no copy
    nw, nh = s["net"]
    ch, cw = crop.shape[:2]
    r = min(nw / cw, nh / ch)
    rw, rh = int(round(cw * r)), int(round(ch * r))
    # Shrinking (a 1920 x 1440 camera into a 640 net): INTER_AREA averages the pixels;
    # INTER_LINEAR samples only 2 x 2 of every 3 x 3, which aliases the stripes and the
    # QR code into an image the network was never trained on.
    interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
    img = cv2.resize(crop, (rw, rh), interpolation=interp) if (rw, rh) != (cw, ch) else crop
    px, py = (nw - rw) / 2.0, (nh - rh) / 2.0
    if rw != nw or rh != nh:
        top, left = int(round(py - 0.1)), int(round(px - 0.1))
        img = cv2.copyMakeBorder(img, top, nh - rh - top, left, nw - rw - left,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        px, py = float(left), float(top)
    blob = img[:, :, ::-1].transpose(2, 0, 1)[None]  # BGR->RGB, HWC->NCHW
    blob = np.ascontiguousarray(blob, dtype=np.float16 if fp16 else np.float32) / 255.0
    # meta maps network pixels back to frame pixels: frame = (net - pad) / r + roi offset
    meta = {"r": r, "pad": (px, py), "off": (x0, y0), "roi": (x0, y0, x1, y1), "frame": (W, H)}
    return blob, meta


def net_to_frame(xyxy, meta):
    px, py = meta["pad"]
    ox, oy = meta["off"]
    b = np.asarray(xyxy, np.float32).copy()
    b[..., [0, 2]] = (b[..., [0, 2]] - px) / meta["r"] + ox
    b[..., [1, 3]] = (b[..., [1, 3]] - py) / meta["r"] + oy
    x0, y0, x1, y1 = meta["roi"]
    b[..., [0, 2]] = b[..., [0, 2]].clip(x0, x1)
    b[..., [1, 3]] = b[..., [1, 3]].clip(y0, y1)
    return b


# ----------------------------------------------------------------------------
# Post-processing of the raw YOLO11 outputs
#   out0: (1, 4 + nc + nm, N)  rows = cx, cy, w, h, class scores, mask coefficients
#   out1: (1, nm, H/4, W/4)    mask prototypes (segmentation models only)
# ----------------------------------------------------------------------------
def decode(out0, nc, s, meta):
    """-> list of detections in FRAME pixels, after conf + class-agnostic NMS."""
    p = np.asarray(out0, np.float32)[0].T                     # (N, 4+nc+nm)
    scores = p[:, 4:4 + nc]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(p)), cls]
    floor = conf_floor(s)
    keep = conf >= floor
    p, cls, conf = p[keep], cls[keep], conf[keep]
    if not len(p):
        return []
    xywh = p[:, :4]
    xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    tlwh = np.concatenate([xyxy[:, :2], xywh[:, 2:]], 1)
    idx = cv2.dnn.NMSBoxes(tlwh.tolist(), conf.tolist(), float(floor), float(s["nms_iou"]))
    idx = np.array(idx, dtype=int).reshape(-1)[: int(s["max_det"])]
    if not len(idx):
        return []
    frame_xyxy = net_to_frame(xyxy[idx], meta)
    dets = []
    for k, i in enumerate(idx):
        dets.append({"cls": int(cls[i]), "conf": float(conf[i]), "box": frame_xyxy[k].tolist(),
                     "net_box": xyxy[i].tolist(), "coef": p[i, 4 + nc:]})
    return dets


def conf_floor(s):
    """Lowest confidence decoded: low_conf (weak ones), never above conf."""
    return min(float(s["conf"]), float(s.get("low_conf", s["conf"])))


def box_size(b):
    return float(np.sqrt(max(b[2] - b[0], 0) * max(b[3] - b[1], 0)))


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def select_target(dets, min_size, prev_box=None, sticky=1.0, mode="largest", frame_w=640):
    """The target among the big-enough (near) boxes.

    mode "largest" (default): the largest; with prev_box, stay on the box that overlaps
    it unless the largest is more than 1/sticky times bigger.
    mode "closest": the box nearest the robot = the lowest bottom edge in the image (the
    floor is nearer lower down), boxes cut by the image's side edges and boxes off to
    the side counting as farther; with prev_box, stay on the same box unless another is
    clearly closer. Neighbouring boxes next to the one being docked are ignored.
    """
    near = [d for d in dets if box_size(d["box"]) >= min_size]
    if not near:
        return None
    if str(mode).lower() == "closest":
        def score(d):
            x1, _y1, x2, y2 = d["box"][:4]
            cut = x1 <= 2 or x2 >= frame_w - 2               # partly out of the image
            return float(y2) - 0.25 * abs(0.5 * (x1 + x2) - 0.5 * frame_w) - (40.0 if cut else 0.0)
        best = max(near, key=score)
        if prev_box is not None:
            same = max(near, key=lambda d: box_iou(d["box"], prev_box))
            if box_iou(same["box"], prev_box) > 0.3 and score(same) >= score(best) - 30.0:
                return same
        return best
    area = lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
    best = max(near, key=area)
    if prev_box is not None and sticky < 1.0:
        same = max(near, key=lambda d: box_iou(d["box"], prev_box))
        if box_iou(same["box"], prev_box) > 0.3 and area(same) >= sticky * area(best):
            return same
    return best


def target_mask(det, protos, meta, net_wh):
    """Mask of ONE detection (as Ultralytics process_mask, retina=False) -> polygon in frame px."""
    pr = np.asarray(protos, np.float32)[0]                     # (nm, mh, mw)
    nm, mh, mw = pr.shape
    logit = (det["coef"].astype(np.float32) @ pr.reshape(nm, -1)).reshape(mh, mw)
    nw, nh = net_wh
    x1, y1, x2, y2 = det["net_box"]
    sx, sy = mw / float(nw), mh / float(nh)
    c = np.arange(mw)[None, :]
    r = np.arange(mh)[:, None]
    inside = (c >= x1 * sx) & (c < x2 * sx) & (r >= y1 * sy) & (r < y2 * sy)
    logit = np.where(inside, logit, 0.0).astype(np.float32)
    up = cv2.resize(logit, (nw, nh), interpolation=cv2.INTER_LINEAR) > 0
    # network pixels -> frame pixels: only the box region matters
    px, py = meta["pad"]
    ix1, iy1 = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
    ix2, iy2 = min(int(np.ceil(x2)), nw), min(int(np.ceil(y2)), nh)
    sub = up[iy1:iy2, ix1:ix2].astype(np.uint8)
    if sub.size == 0 or not sub.any():
        return None
    # A box is convex: printed stripes, tape or glare can split its mask into pieces, so keep
    # every real piece (>= 5 % of the largest) and return the convex hull of all of them.
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cv2.contourArea(c) for c in cnts)
    pts = np.vstack([c.reshape(-1, 2) for c in cnts if cv2.contourArea(c) >= 0.05 * big])
    cnt = cv2.convexHull(pts).reshape(-1, 2).astype(np.float32)
    cnt[:, 0] = (cnt[:, 0] + ix1 - px) / meta["r"] + meta["off"][0]
    cnt[:, 1] = (cnt[:, 1] + iy1 - py) / meta["r"] + meta["off"][1]
    return cnt


def describe(det, poly, meta, names):
    """Everything the robot needs about the target, in frame pixels."""
    x1, y1, x2, y2 = det["box"]
    out = {"cls": det["cls"], "name": names[det["cls"]] if det["cls"] < len(names) else str(det["cls"]),
           "conf": det["conf"], "box": [x1, y1, x2, y2], "size_px": box_size(det["box"]),
           "center": [(x1 + x2) / 2, (y1 + y2) / 2],
           "touches": {"bottom": y2 >= meta["frame"][1] - 2, "left": x1 <= meta["roi"][0] + 1,
                       "right": x2 >= meta["roi"][2] - 1, "top": y1 <= meta["roi"][1] + 1},
           "polygon": None, "rect": None}
    if poly is not None and len(poly) >= 3:
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(poly)
        m = cv2.moments(poly)
        if m["m00"] > 0:
            out["center"] = [m["m10"] / m["m00"], m["m01"] / m["m00"]]
        out["polygon"] = poly
        out["rect"] = {"center": [cx, cy], "size": [rw, rh], "angle_deg": ang}
    return out


# ----------------------------------------------------------------------------
# Backends: each returns the raw outputs [out0, (out1)] for a preprocessed blob
# ----------------------------------------------------------------------------
class OrtBackend:
    def __init__(self, path):
        import onnxruntime as ort
        prov = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider")
                if p in ort.get_available_providers()] + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(path, providers=prov)
        self.inp = self.sess.get_inputs()[0].name
        self.fp16 = "float16" in self.sess.get_inputs()[0].type
        self.outs = sorted(o.name for o in self.sess.get_outputs())
        shp = self.sess.get_inputs()[0].shape
        self.net = [shp[3], shp[2]] if all(isinstance(v, int) for v in shp[2:]) else None
        self.name = "onnxruntime " + self.sess.get_providers()[0]

    def __call__(self, blob):
        return self.sess.run(self.outs, {self.inp: blob})


class _CudaRuntime:
    """The few CUDA runtime calls a TensorRT engine needs, through ctypes.

    No torch and no pycuda: importing torch with CUDA costs several hundred MB on a
    2 GB Jetson Nano, and neither exists for Python 3.8 on JetPack 4.6 anyway. The
    driver's primary context is shared with TensorRT, so the pointers are valid there.
    Host buffers are plain numpy arrays (cached for the CPU, which pinned memory on the
    Nano is not), copied with cudaMemcpyAsync on our own stream.
    """
    H2D, D2H = 1, 2

    def __init__(self):
        import ctypes
        import ctypes.util
        self.ct = ctypes
        names = []
        found = ctypes.util.find_library("cudart")
        if found:
            names.append(found)
        for var in ("CUDA_HOME", "CUDA_PATH"):
            if os.environ.get(var):
                names.append(os.path.join(os.environ[var], "lib64", "libcudart.so"))
        names += ["libcudart.so", "libcudart.so.10.2", "libcudart.so.11.0", "libcudart.so.12"]
        self.lib, err = None, None
        for name in names:
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError as e:
                err = e
        if self.lib is None:
            raise ImportError("CUDA runtime (libcudart) not found: %s" % err)
        vp, sz, L = ctypes.c_void_p, ctypes.c_size_t, self.lib
        L.cudaMalloc.argtypes = [ctypes.POINTER(vp), sz]
        L.cudaFree.argtypes = [vp]
        L.cudaMemcpyAsync.argtypes = [vp, vp, sz, ctypes.c_int, vp]
        L.cudaStreamCreate.argtypes = [ctypes.POINTER(vp)]
        L.cudaStreamSynchronize.argtypes = [vp]
        L.cudaGetErrorString.argtypes = [ctypes.c_int]
        L.cudaGetErrorString.restype = ctypes.c_char_p

    def _check(self, code, what):
        if code != 0:
            raise RuntimeError("%s: CUDA error %d (%s)" % (
                what, code, self.lib.cudaGetErrorString(code).decode(errors="replace")))

    def malloc(self, nbytes):
        p = self.ct.c_void_p()
        self._check(self.lib.cudaMalloc(self.ct.byref(p), max(int(nbytes), 1)), "cudaMalloc")
        return int(p.value)

    def stream(self):
        s = self.ct.c_void_p()
        self._check(self.lib.cudaStreamCreate(self.ct.byref(s)), "cudaStreamCreate")
        return int(s.value or 0)

    def copy(self, dst, src, nbytes, kind, stream):
        self._check(self.lib.cudaMemcpyAsync(dst, src, int(nbytes), kind, stream),
                    "cudaMemcpyAsync")

    def sync(self, stream):
        self._check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")


class TrtBackend:
    """TensorRT engine (JetPack 4.6 = TensorRT 8.2; also TensorRT 10), GPU buffers through
    the CUDA runtime (ctypes, no torch). Accepts engines from trtexec and from
    'yolo export format=engine' (metadata header). The engine must have been built on
    this very device and TensorRT version (scripts/jetson/build_engines.sh)."""

    def __init__(self, path):
        import tensorrt as trt
        self.cuda = _CudaRuntime()
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        with open(path, "rb") as f:
            data = f.read()
        try:                                         # Ultralytics header: 4-byte length + JSON
            n = int.from_bytes(data[:4], byteorder="little")
            json.loads(data[4:4 + n].decode("utf-8"))
            data = data[4 + n:]
        except Exception:
            pass
        self.runtime = trt.Runtime(logger)           # must outlive the engine
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError("TensorRT could not load %s: an engine only runs on the device "
                               "and TensorRT version it was built with - rebuild it here "
                               "(scripts/jetson/build_engines.sh)" % path)
        self.ctx = self.engine.create_execution_context()
        self.v10 = hasattr(self.engine, "num_io_tensors")
        tensors = []                                 # (name, is_input, shape, numpy dtype)
        if self.v10:
            for i in range(self.engine.num_io_tensors):
                nm = self.engine.get_tensor_name(i)
                tensors.append((nm, self.engine.get_tensor_mode(nm) == trt.TensorIOMode.INPUT,
                                tuple(self.engine.get_tensor_shape(nm)),
                                trt.nptype(self.engine.get_tensor_dtype(nm))))
        else:
            for i in range(self.engine.num_bindings):
                tensors.append((self.engine.get_binding_name(i), self.engine.binding_is_input(i),
                                tuple(self.engine.get_binding_shape(i)),
                                trt.nptype(self.engine.get_binding_dtype(i))))
        self.stream = self.cuda.stream()
        self.bindings, ins, outs = [], [], []
        for nm, is_in, shape, dt in tensors:
            shape = tuple(int(d) for d in shape)
            if any(d < 0 for d in shape):
                raise RuntimeError("%s: tensor %s has a dynamic shape %s - export the ONNX with "
                                   "a fixed imgsz" % (path, nm, shape))
            host = np.zeros(shape, dtype=dt)
            dev = self.cuda.malloc(host.nbytes)
            self.bindings.append(dev)
            if self.v10:
                self.ctx.set_tensor_address(nm, dev)
            (ins if is_in else outs).append((nm, dev, host))
        if len(ins) != 1:
            raise RuntimeError("%s: expected one input, got %d" % (path, len(ins)))
        self.inp = ins[0]
        self.outs = sorted(outs, key=lambda o: o[0])  # output0, output1
        shp = self.inp[2].shape
        self.fp16 = self.inp[2].dtype == np.float16
        self.net = [int(shp[3]), int(shp[2])]
        self.name = "tensorrt " + trt.__version__ + (" fp16-io" if self.fp16 else "")

    def __call__(self, blob):
        c, s = self.cuda, self.stream
        _, dev, host = self.inp
        np.copyto(host, blob, casting="same_kind")
        c.copy(dev, host.ctypes.data, host.nbytes, c.H2D, s)
        if self.v10:
            ok = self.ctx.execute_async_v3(s)
        else:
            ok = self.ctx.execute_async_v2(self.bindings, s)
        if not ok:
            raise RuntimeError("TensorRT inference failed")
        for _, dev_o, host_o in self.outs:
            c.copy(host_o.ctypes.data, dev_o, host_o.nbytes, c.D2H, s)
        c.sync(s)
        return [h.astype(np.float32) for _, _, h in self.outs]   # copies: buffers are reused


def make_backend(path, kind="auto"):
    ext = os.path.splitext(path)[1].lower()
    if kind == "auto":
        kind = {".engine": "tensorrt", ".trt": "tensorrt", ".onnx": "onnxruntime"}.get(ext, "ultralytics")
    if kind == "tensorrt":
        return TrtBackend(path)
    if kind == "onnxruntime":
        return OrtBackend(path)
    if kind == "ultralytics":
        return UltralyticsBackend(path)
    raise ValueError("unknown backend " + kind)


class UltralyticsBackend:
    """Easiest path if ultralytics runs on the Jetson: loads .pt/.onnx/.engine itself.
    Masks are computed for every kept box (max_det small, so still cheap)."""
    raw = False

    def __init__(self, path):
        from ultralytics import YOLO
        self.model = YOLO(path)
        self.name = "ultralytics"
        self.net = None
        self.fp16 = False


# ----------------------------------------------------------------------------
class NearBoxDetector:
    """detect(frame BGR) -> target dict or None.  self.timing has the last stage times (ms)."""

    def __init__(self, model, settings=None, backend="auto"):
        self.s = load_settings(settings, model)
        self.be = make_backend(model, backend)
        # The model's own input size wins: the yaml's net only matters for models that do
        # not say (Ultralytics .pt). A mismatch is noted, not fatal (the ROI and thresholds
        # are independent of it), so a re-export at another size needs no yaml edits.
        self.net_note = None
        if getattr(self.be, "net", None) and list(self.be.net) != list(self.s["net"]):
            self.net_note = "model input %s, settings said net %s: using the model's" % (
                list(self.be.net), list(self.s["net"]))
            self.s["net"] = [int(v) for v in self.be.net]
        self.prev = None
        self.timing = {}
        self.n_det = 0
        self.dropped = {}            # why detections of the last frame were dropped
        self.weak_boxes = []         # confident ones the colour gate dropped
        self.all_boxes = []          # every box above min_size_px: [x1, y1, x2, y2, conf]

    def detect(self, frame):
        t0 = time.perf_counter()
        if isinstance(self.be, UltralyticsBackend):
            target = self._detect_ultralytics(frame, t0)
        else:
            blob, meta = preprocess(frame, self.s, self.be.fp16)
            t1 = time.perf_counter()
            outs = self.be(blob)
            t2 = time.perf_counter()
            nc = len(self.s["classes"])
            dets = self._gate(frame, decode(outs[0], nc, self.s, meta))
            self.n_det = len(dets)
            self._keep_all(dets)
            mode, fw = self.s.get("select", "largest"), int(self.s["frame"][0])
            det = select_target(dets, self.s["min_size_px"], self.prev, self.s["sticky"],
                                mode, fw)
            target = None
            if det is not None:
                poly = target_mask(det, outs[1], meta, self.s["net"]) if len(outs) > 1 else None
                target = describe(det, poly, meta, self.s["classes"])
            else:
                # no carton-coloured box: the biggest confident one the colour gate dropped,
                # with its outline (a node tracking a box decides if it is the one)
                weak = select_target(getattr(self, "_weak_dets", []), self.s["min_size_px"],
                                     None, 1.0, mode, fw)
                if weak is not None:
                    poly = (target_mask(weak, outs[1], meta, self.s["net"])
                            if len(outs) > 1 else None)
                    self.weak_target = describe(weak, poly, meta, self.s["classes"])
            t3 = time.perf_counter()
            self.timing = {"pre": 1e3 * (t1 - t0), "infer": 1e3 * (t2 - t1), "post": 1e3 * (t3 - t2)}
        self.prev = target["box"] if target else None
        return target

    def _gate(self, frame, dets):
        """Only confident detections that look like a carton (conf, colour gate)."""
        n0 = len(dets)
        self.weak_boxes = []
        self._weak_dets = []
        self.weak_target = None
        best = max((float(d["conf"]) for d in dets), default=0.0)
        low = [d for d in dets if float(d["conf"]) < float(self.s["conf"])]
        dets = [d for d in dets if float(d["conf"]) >= float(self.s["conf"])]
        n1 = len(dets)
        need = float(self.s.get("min_color_fraction", 0.0))
        fr = []
        if need > 0:
            fr = [(d, color_fraction(frame, d["box"], self.s["hsv_lower"], self.s["hsv_upper"]))
                  for d in dets]
            dets = [d for d, f in fr if f >= need]
        # confident but not carton-coloured enough (shade, a slant, a big QR code on the
        # face), or not confident enough: not reported as boxes, but listed apart, so a
        # node already tracking a box can still use one in the right place
        weak = [(d, f) for d, f in fr if f < need]
        weak += [(d, color_fraction(frame, d["box"], self.s["hsv_lower"], self.s["hsv_upper"]))
                 for d in low]
        weak.sort(key=lambda df: -float(df[0]["conf"]))
        self.weak_boxes = [[round(float(v), 1) for v in d["box"]]
                           + [round(float(d["conf"]), 3), round(float(f), 3)]
                           for d, f in weak][:5]
        self._weak_dets = [d for d, _ in weak]
        dropped = {"raw": n0, "low_conf": n0 - n1, "colour": n1 - len(dets),
                   "best_conf": round(best, 3)}
        if need > 0 and fr and not dets:
            dropped["best_colour"] = round(max(f for _, f in fr), 3)
        self.dropped = dropped
        return dets

    def _keep_all(self, dets):
        """Every detection big enough (the far detector reports them all, nearest first)."""
        big = [d for d in dets if box_size(d["box"]) >= self.s["min_size_px"]]
        self.dropped = dict(getattr(self, "dropped", {}), too_small=len(dets) - len(big))
        big.sort(key=lambda d: -box_size(d["box"]))
        self.all_boxes = [[round(float(v), 1) for v in d["box"]] + [round(float(d["conf"]), 3)]
                          for d in big[:10]]

    def _detect_ultralytics(self, frame, t0):
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = roi_for_frame(self.s, W, H)
        crop = frame[y0:y1, x0:x1]
        nw, nh = self.s["net"]
        r = self.be.model.predict(crop, imgsz=(nh, nw), conf=conf_floor(self.s), iou=self.s["nms_iou"],
                                  agnostic_nms=True, max_det=int(self.s["max_det"]), verbose=False)[0]
        t2 = time.perf_counter()
        boxes = r.boxes.xyxy.cpu().numpy() + [x0, y0, x0, y0]
        polys = r.masks.xy if r.masks is not None else [None] * len(boxes)
        dets = [{"cls": int(c), "conf": float(cf), "box": b.tolist(), "poly": p}
                for c, cf, b, p in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), boxes, polys)]
        dets = self._gate(frame, dets)
        self.n_det = len(dets)
        self._keep_all(dets)
        det = select_target(dets, self.s["min_size_px"], self.prev, self.s["sticky"])
        meta = {"frame": (W, H), "roi": (x0, y0, x1, y1)}
        target = None
        weak = None
        if det is None:
            weak = select_target(getattr(self, "_weak_dets", []), self.s["min_size_px"])
        for d in (det, weak):
            if d is None:
                continue
            poly = None
            if d["poly"] is not None and len(d["poly"]) >= 3:   # same convex outline as the raw path
                poly = cv2.convexHull(d["poly"].astype(np.float32)).reshape(-1, 2) + [x0, y0]
            out = describe(d, None if poly is None else poly.astype(np.float32), meta,
                           self.s["classes"])
            if d is det:
                target = out
            else:
                self.weak_target = out
        self.timing = {"pre+infer": 1e3 * (t2 - t0), "post": 1e3 * (time.perf_counter() - t2)}
        return target


def draw(frame, target, s, colors=((0, 200, 255), (60, 220, 60))):
    out = frame.copy()
    H, W = out.shape[:2]
    x0, y0, x1, y1 = roi_for_frame(s, W, H)
    dim = np.ones_like(out, dtype=bool)
    dim[y0:y1, x0:x1] = False
    out[dim] = (out[dim] * 0.4).astype(np.uint8)              # outside ROI = darkened
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1)
    if target:
        col = colors[target["cls"] % len(colors)]
        b = [int(v) for v in target["box"]]
        cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), col, 2)
        if target["polygon"] is not None:
            cv2.polylines(out, [target["polygon"].astype(np.int32)], True, col, 2)
        cx, cy = [int(v) for v in target["center"]]
        cv2.circle(out, (cx, cy), 4, col, -1)
        cv2.putText(out, "%s %.2f  %dpx" % (target["name"], target["conf"], target["size_px"]),
                    (b[0], max(14, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    return out


# ----------------------------------------------------------------------------
def frames_from(source):
    if os.path.isdir(source):
        files = sorted(glob.glob(os.path.join(source, "*.jpg")) + glob.glob(os.path.join(source, "*.png")))
        for f in files:
            yield cv2.imread(f)
        return
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    elif source == "csi":                          # Pi Cam v2 on the Nano (same pipeline idea as camera_node)
        cap = cv2.VideoCapture(
            "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1640,height=1232,framerate=30/1 ! "
            "nvvidconv flip-method=2 ! video/x-raw,width=640,height=480,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=true max-buffers=1", cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(source)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".engine (TensorRT), .onnx or .pt")
    ap.add_argument("--settings", help="near_box.yaml (default: next to the model)")
    ap.add_argument("--backend", default="auto", choices=["auto", "tensorrt", "onnxruntime", "ultralytics"])
    ap.add_argument("--source", default="csi", help="csi, camera index, video file or image folder")
    ap.add_argument("--bench", type=int, default=0, help="frames to time (first 20 are warm-up)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", help="write an annotated video here")
    args = ap.parse_args()

    det = NearBoxDetector(args.model, args.settings, args.backend)
    print("backend %s | roi %s -> net %s | min size %d px" %
          (det.be.name, det.s["roi"], det.s["net"], det.s["min_size_px"]))
    times, n, writer, found = [], 0, None, 0
    for frame in frames_from(args.source):
        if frame is None:
            continue
        t = time.perf_counter()
        target = det.detect(frame)
        dt = 1e3 * (time.perf_counter() - t)
        n += 1
        found += target is not None
        if n > 20:
            times.append([dt] + list(det.timing.values()))
        if args.show or args.save:
            vis = draw(frame, target, det.s)
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if args.show:
                cv2.imshow("near box", vis)
                if cv2.waitKey(1) == 27:
                    break
        elif not args.bench and n % 30 == 0:
            print("frame %d: %s" % (n, "none" if target is None else
                                    "%s %.2f %dpx" % (target["name"], target["conf"], target["size_px"])))
        if args.bench and n >= args.bench + 20:
            break
    if writer:
        writer.release()
    if times:
        t = np.array(times)
        keys = ["total"] + list(det.timing.keys())
        print("\n%d frames timed (target found in %d of %d)" % (len(t), found, n))
        for k, col in zip(keys, t.T):
            print("  %-10s mean %6.2f ms   p95 %6.2f ms" % (k, col.mean(), np.percentile(col, 95)))
        print("  -> %.1f FPS (detector only, camera and ROS not included)" % (1e3 / t[:, 0].mean()))


if __name__ == "__main__":
    main()