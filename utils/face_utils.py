"""
utils/face_utils.py
-------------------
Face detection helpers using OpenCV DNN (res10_300x300_ssd_iter_140000)
with Haar cascade fallback.
"""
import os
import logging
import urllib.request
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ─── Model URLs (OpenCV DNN — Caffe) ─────────────────────────────────────────
DNN_PROTO_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "samples/dnn/face_detector/deploy.prototxt"
)
DNN_WEIGHTS_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)

_MODEL_DIR = Path(__file__).parent.parent / "models" / "weights"
_PROTO_PATH = _MODEL_DIR / "deploy.prototxt"
_WEIGHTS_PATH = _MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

_dnn_net: Optional[cv2.dnn.Net] = None
_haar_cascade: Optional[cv2.CascadeClassifier] = None


# ─── Download helpers ─────────────────────────────────────────────────────────
def _ensure_dnn_model() -> bool:
    """Download DNN face detector files if not present. Returns True on success."""
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if not _PROTO_PATH.exists():
            logger.info("Downloading DNN proto…")
            urllib.request.urlretrieve(DNN_PROTO_URL, _PROTO_PATH)
        if not _WEIGHTS_PATH.exists():
            logger.info("Downloading DNN weights…")
            urllib.request.urlretrieve(DNN_WEIGHTS_URL, _WEIGHTS_PATH)
        return True
    except Exception as exc:
        logger.warning("Could not download DNN model: %s", exc)
        return False


# ─── Public API ───────────────────────────────────────────────────────────────
def load_face_detector() -> None:
    """Initialise face detector (DNN preferred, Haar cascade fallback)."""
    global _dnn_net, _haar_cascade

    if _ensure_dnn_model():
        try:
            _dnn_net = cv2.dnn.readNetFromCaffe(
                str(_PROTO_PATH), str(_WEIGHTS_PATH)
            )
            logger.info("DNN face detector loaded.")
            return
        except Exception as exc:
            logger.warning("DNN load failed: %s. Falling back to Haar.", exc)

    # Haar cascade fallback
    haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    _haar_cascade = cv2.CascadeClassifier(haar_path)
    if _haar_cascade.empty():
        raise RuntimeError("Neither DNN nor Haar cascade could be loaded.")
    logger.info("Haar cascade face detector loaded.")


def detect_faces(
    frame: np.ndarray,
    min_confidence: float = 0.5,
    target_size: Tuple[int, int] = (224, 224),
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Detect faces in *frame* (BGR) and return list of
    (cropped_face_rgb, (x, y, w, h)) tuples.
    """
    global _dnn_net, _haar_cascade

    if _dnn_net is None and _haar_cascade is None:
        load_face_detector()

    faces: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []
    h, w = frame.shape[:2]

    if _dnn_net is not None:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )
        _dnn_net.setInput(blob)
        detections = _dnn_net.forward()
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < min_confidence:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(
                cv2.resize(crop, target_size), cv2.COLOR_BGR2RGB
            )
            faces.append((crop_rgb, (x1, y1, x2 - x1, y2 - y1)))
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = _haar_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        for x, y, fw, fh in rects:
            crop = frame[y : y + fh, x : x + fw]
            crop_rgb = cv2.cvtColor(
                cv2.resize(crop, target_size), cv2.COLOR_BGR2RGB
            )
            faces.append((crop_rgb, (x, y, fw, fh)))

    return faces


def extract_frames(
    video_path: str,
    max_frames: int = 30,
    target_fps: float = 1.0,
) -> List[Tuple[np.ndarray, float]]:
    """
    Extract up to *max_frames* frames from *video_path*.
    Returns list of (bgr_frame, timestamp_seconds).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps

    # Build evenly-spaced timestamps
    if duration <= 0:
        timestamps = [0.0]
    else:
        step = max(duration / max_frames, 1.0 / target_fps)
        timestamps = [i * step for i in range(max_frames) if i * step < duration]

    frames: List[Tuple[np.ndarray, float]] = []
    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ret, frame = cap.read()
        if ret:
            frames.append((frame, ts))

    cap.release()
    return frames
