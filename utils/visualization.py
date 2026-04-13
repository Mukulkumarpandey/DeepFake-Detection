"""
utils/visualization.py
-----------------------
Frame annotation and confidence-bar helpers.
All heavy rendering is done with OpenCV (no matplotlib needed at runtime).
"""
import base64
import io
import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ─── Colours (BGR for OpenCV) ─────────────────────────────────────────────────
FAKE_COLOR = (0, 0, 220)      # red
REAL_COLOR = (0, 200, 60)     # green
UNSURE_COLOR = (0, 165, 255)  # orange
TEXT_BG = (20, 20, 20)


def draw_face_annotation(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    label: str,
    confidence: float,
) -> np.ndarray:
    """
    Draw a coloured bounding box + label on *frame* (BGR, in-place copy).
    """
    frame = frame.copy()
    x, y, w, h = box
    color = FAKE_COLOR if label.upper() == "FAKE" else REAL_COLOR
    thickness = 2

    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    # Label background
    text = f"{label.upper()}  {confidence * 100:.1f}%"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 6, y), color, -1)
    cv2.putText(
        frame, text,
        (x + 3, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    return frame


def annotate_frame(
    frame: np.ndarray,
    faces: List[Tuple[Tuple[int, int, int, int], str, float]],
    frame_index: int,
    timestamp: float,
) -> np.ndarray:
    """
    Draw all face annotations + a small frame-info overlay.
    *faces* is a list of (box, label, confidence).
    """
    out = frame.copy()
    for box, label, conf in faces:
        out = draw_face_annotation(out, box, label, conf)

    # Frame info overlay (top-left)
    info = f"Frame {frame_index}  |  {timestamp:.2f}s"
    cv2.putText(
        out, info, (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        (200, 200, 200), 1, cv2.LINE_AA,
    )
    return out


def frame_to_base64(frame: np.ndarray, quality: int = 80) -> str:
    """Encode a BGR frame to a JPEG base64 string safe for JSON embedding."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def pil_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    """Encode a PIL image to base64."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_confidence_svg(confidence: float, label: str, width: int = 300) -> str:
    """
    Return an inline SVG string rendering a filled confidence bar.
    *confidence* in [0, 1].
    """
    pct = round(confidence * 100, 1)
    filled = int(width * confidence)
    color = "#ef4444" if label.upper() == "FAKE" else "#22c55e"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="24">'
        f'<rect width="{width}" height="24" rx="12" fill="#1e1e2e"/>'
        f'<rect width="{filled}" height="24" rx="12" fill="{color}"/>'
        f'<text x="{width // 2}" y="17" text-anchor="middle" '
        f'fill="#fff" font-family="sans-serif" font-size="13">'
        f'{pct}%</text>'
        f"</svg>"
    )


def resize_frame_for_thumbnail(
    frame: np.ndarray,
    max_width: int = 640,
) -> np.ndarray:
    """Scale frame down while keeping aspect ratio."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)))
