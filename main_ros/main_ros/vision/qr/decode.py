"""QR decoding with OpenCV (no ROS): text, company and corners of every QR in a frame.

The boxes carry QR codes such as "EMEZON-03" (config/qr_companies.yaml, from the QR
teammate's reader): `companies` maps each text to its company. Like his reader, a
second attempt with a contrast boost (CLAHE) catches codes in poor light or glare.
"""
# Author: Raymundo Gomez (contrast fallback and company table: the QR teammate's qr_core)

import cv2
import numpy as np

_CLAHE = None


def load_companies(path):
    """{QR text (upper case): company (lower case)} from a flat YAML file."""
    import yaml
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return {str(k).strip().upper(): str(v).strip().lower() for k, v in data.items()}


def _decode(gray, detector):
    """[(text, 4x2 corners)] of every QR in a gray image."""
    found = []
    try:
        ok, texts, points, _ = detector.detectAndDecodeMulti(gray)
    except cv2.error:
        ok, texts, points = False, (), None
    if ok and points is not None:
        for text, pts in zip(texts, points):
            text = (text or '').strip()
            if text:
                found.append((text, np.asarray(pts, np.float32).reshape(-1, 2)))
    if not found:
        try:
            text, pts, _ = detector.detectAndDecode(gray)
        except cv2.error:
            text, pts = '', None
        text = (text or '').strip()
        if text and pts is not None:
            found.append((text, np.asarray(pts, np.float32).reshape(-1, 2)))
    return found


def make_detectors():
    """QR detectors to try, best first: OpenCV's ArUco-based one (more robust to small,
    blurred or slanted codes, OpenCV >= 4.8) and the classic one."""
    out = []
    if hasattr(cv2, 'QRCodeDetectorAruco'):
        try:
            out.append(cv2.QRCodeDetectorAruco())
        except cv2.error:
            pass
    out.append(cv2.QRCodeDetector())
    return out


def decode_qr(frame, detector, upscale=1.0, known=(), companies=None, contrast_retry=True,
              retry_upscale=2.0):
    """All QR codes in a BGR frame -> [{'text', 'raw', 'corners'}] in frame pixels.

    raw: what the QR says. text: its company when `companies` is given (codes not in
    the table are dropped), else the raw text. known: if not empty, only these texts
    (after the company lookup) are reported.
    """
    global _CLAHE
    detectors = detector if isinstance(detector, (list, tuple)) else [detector]
    gray0 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    # A code printed without its white border straight on the carton: in gray the
    # carton is mid-gray and the code has no quiet zone; in the brightest of the three
    # colour channels the cream / kraft / gold carton is almost white and the black
    # modules stay black, so the carton itself is the quiet zone.
    images = [gray0] + ([np.ascontiguousarray(frame.max(axis=2))] if frame.ndim == 3 else [])
    found = []
    # Each detector, at the given scale, then contrast-equalized, then enlarged (a
    # small code's modules are only 2-3 px wide: twice the size decodes much better).
    # (not for a big image: a 1920 px frame is already sharp enough, and twice that is
    # 11 megapixels per try)
    big = frame.shape[1] * upscale >= 1200
    scales = [upscale] + ([upscale * retry_upscale] if retry_upscale > 1.0 and not big else [])
    for img0 in images:
        for scale in scales:
            gray = img0 if scale == 1.0 else cv2.resize(
                img0, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            for det in detectors:
                found = _decode(gray, det)
                if not found and contrast_retry:
                    if _CLAHE is None:
                        _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    found = _decode(_CLAHE.apply(gray), det)
                if found:
                    break
            if found:
                upscale = scale
                break
        if found:
            break
    out = []
    for raw, pts in found:
        text = raw
        if companies is not None:
            text = companies.get(raw.upper())
            if text is None:
                continue
        if known and text not in known:
            continue
        corners = (pts / upscale).tolist()
        out.append({'text': text, 'raw': raw,
                    'corners': [[round(u, 1), round(v, 1)] for u, v in corners]})
    return out


def locate_qr(frame, detector):
    """Corners [[u, v] x 4] of every QR pattern in a BGR frame, decoded or not (a code
    seen at a slant may not decode but is still found): where the front face is."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if isinstance(detector, (list, tuple)):
        for det in detector:
            out = locate_qr(gray, det)
            if out:
                return out
        return []
    try:
        ok, points = detector.detectMulti(gray)
    except cv2.error:
        ok, points = False, None
    if not ok or points is None:
        try:
            ok, pts = detector.detect(gray)
        except cv2.error:
            ok, pts = False, None
        points = [pts] if ok and pts is not None else []
    out = []
    for pts in points:
        pts = np.asarray(pts, np.float32).reshape(-1, 2)
        if pts.shape[0] == 4:
            out.append([[round(float(u), 1), round(float(v), 1)] for u, v in pts])
    return out
