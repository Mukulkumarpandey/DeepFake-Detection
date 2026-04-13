"""
backend/video_detector.py
-------------------------
End-to-end video deepfake detection pipeline:
  1. Extract frames from the uploaded video
  2. Detect faces in each frame
  3. Run VideoDeepfakeDetector on each face crop
  4. Aggregate results + annotate suspicious frames
"""
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from models.video_model import get_video_detector
from utils.face_utils import detect_faces, extract_frames, load_face_detector
from utils.visualization import (
    annotate_frame,
    frame_to_base64,
    resize_frame_for_thumbnail,
)

logger = logging.getLogger(__name__)


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    face_count: int
    prediction: str          # "REAL" | "FAKE" | "NO_FACE"
    confidence: float        # 0–1
    thumbnail_b64: str       # JPEG base64 of annotated frame
    face_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp": round(self.timestamp, 3),
            "face_count": self.face_count,
            "prediction": self.prediction,
            "confidence": round(self.confidence * 100, 2),
            "thumbnail_b64": self.thumbnail_b64,
            "face_boxes": self.face_boxes,
        }


@dataclass
class VideoDetectionResult:
    prediction: str          # aggregated
    confidence: float
    processing_time: float
    total_frames_sampled: int
    faces_detected: int
    fake_frame_count: int
    real_frame_count: int
    no_face_frame_count: int
    frame_results: List[FrameResult]
    suspicious_frames: List[FrameResult]    # frames predicted FAKE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction": self.prediction,
            "confidence": round(self.confidence * 100, 2),
            "processing_time": round(self.processing_time, 3),
            "stats": {
                "total_frames_sampled": self.total_frames_sampled,
                "total_faces_detected": self.faces_detected,
                "fake_frames": self.fake_frame_count,
                "real_frames": self.real_frame_count,
                "no_face_frames": self.no_face_frame_count,
            },
            "frame_results": [f.to_dict() for f in self.frame_results],
            "suspicious_frames": [f.to_dict() for f in self.suspicious_frames],
        }


class VideoDetector:
    """Stateless wrapper — load models once, process many videos."""

    def __init__(self, max_frames: int = 30):
        self.max_frames = max_frames
        self._initialised = False

    def _ensure_loaded(self) -> None:
        if not self._initialised:
            load_face_detector()
            get_video_detector()   # warm-up / cache
            self._initialised = True

    # ── Main entry point ──────────────────────────────────────────────────────
    def detect(self, video_path: str) -> VideoDetectionResult:
        self._ensure_loaded()
        t_start = time.perf_counter()

        detector = get_video_detector()

        # 1. Extract frames
        try:
            frames = extract_frames(video_path, max_frames=self.max_frames)
        except IOError as exc:
            logger.error("Frame extraction failed: %s", exc)
            raise

        frame_results: List[FrameResult] = []
        all_fake_confs: List[float] = []
        total_faces = 0
        fake_count = 0
        real_count = 0
        no_face_count = 0

        for idx, (bgr_frame, ts) in enumerate(frames):
            faces = detect_faces(bgr_frame)

            if not faces:
                # No face detected — shrink thumbnail and mark
                thumb = resize_frame_for_thumbnail(bgr_frame)
                fr = FrameResult(
                    frame_index=idx,
                    timestamp=ts,
                    face_count=0,
                    prediction="NO_FACE",
                    confidence=0.0,
                    thumbnail_b64=frame_to_base64(thumb),
                    face_boxes=[],
                )
                frame_results.append(fr)
                no_face_count += 1
                continue

            total_faces += len(faces)

            # Per-frame aggregation: if ANY face is FAKE → frame is FAKE
            frame_labels: List[str] = []
            frame_confs: List[float] = []
            face_annotations: List[Tuple] = []

            for face_rgb, box in faces:
                label, conf = detector.predict(face_rgb)
                frame_labels.append(label)
                frame_confs.append(conf)
                face_annotations.append((box, label, conf))
                if label == "FAKE":
                    all_fake_confs.append(conf)

            # Frame-level decision
            if "FAKE" in frame_labels:
                frame_pred = "FAKE"
                frame_conf = max(
                    c for l, c in zip(frame_labels, frame_confs) if l == "FAKE"
                )
                fake_count += 1
            else:
                frame_pred = "REAL"
                frame_conf = float(np.mean(frame_confs))
                real_count += 1

            # Annotate frame
            annotated = annotate_frame(bgr_frame, face_annotations, idx, ts)
            thumb = resize_frame_for_thumbnail(annotated)

            fr = FrameResult(
                frame_index=idx,
                timestamp=ts,
                face_count=len(faces),
                prediction=frame_pred,
                confidence=frame_conf,
                thumbnail_b64=frame_to_base64(thumb),
                face_boxes=[box for _, box in faces],
            )
            frame_results.append(fr)

        # ── Global aggregation ─────────────────────────────────────────────────
        analysed_frames = fake_count + real_count
        if analysed_frames == 0:
            global_pred = "REAL"
            global_conf = 0.5
        else:
            fake_ratio = fake_count / analysed_frames
            if all_fake_confs:
                avg_fake_conf = float(np.mean(all_fake_confs))
            else:
                avg_fake_conf = 0.0

            # Weighted score: ratio of fake frames × average fake confidence
            score = fake_ratio * 0.6 + avg_fake_conf * 0.4
            global_pred = "FAKE" if score >= 0.5 else "REAL"
            global_conf = score if global_pred == "FAKE" else 1.0 - score

        suspicious = [f for f in frame_results if f.prediction == "FAKE"]

        return VideoDetectionResult(
            prediction=global_pred,
            confidence=global_conf,
            processing_time=time.perf_counter() - t_start,
            total_frames_sampled=len(frame_results),
            faces_detected=total_faces,
            fake_frame_count=fake_count,
            real_frame_count=real_count,
            no_face_frame_count=no_face_count,
            frame_results=frame_results,
            suspicious_frames=suspicious,
        )


# ─── Singleton ────────────────────────────────────────────────────────────────
_video_detector: Optional[VideoDetector] = None


def get_pipeline(max_frames: int = 30) -> VideoDetector:
    global _video_detector
    if _video_detector is None:
        _video_detector = VideoDetector(max_frames=max_frames)
    return _video_detector
