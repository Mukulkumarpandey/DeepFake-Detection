"""
backend/audio_detector.py
--------------------------
End-to-end audio deepfake detection pipeline:
  1. Load + resample audio to 16 kHz
  2. Segment long files
  3. Run AudioDeepfakeDetector on each segment
  4. Aggregate segment results
"""
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from models.audio_model import get_audio_detector
from utils.audio_utils import (
    SR,
    extract_spectral_features,
    load_audio,
    segment_audio,
)

logger = logging.getLogger(__name__)


@dataclass
class SegmentResult:
    segment_index: int
    start_time: float
    end_time: float
    prediction: str
    confidence: float
    spectral_features: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_index": self.segment_index,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "prediction": self.prediction,
            "confidence": round(self.confidence * 100, 2),
            "spectral_features": {
                k: round(v, 4) for k, v in self.spectral_features.items()
            },
        }


@dataclass
class AudioDetectionResult:
    prediction: str
    confidence: float
    processing_time: float
    duration: float          # seconds
    sample_rate: int
    total_segments: int
    fake_segment_count: int
    real_segment_count: int
    segment_results: List[SegmentResult]
    spectral_summary: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction": self.prediction,
            "confidence": round(self.confidence * 100, 2),
            "processing_time": round(self.processing_time, 3),
            "audio_info": {
                "duration_seconds": round(self.duration, 2),
                "sample_rate": self.sample_rate,
                "total_segments": self.total_segments,
            },
            "stats": {
                "fake_segments": self.fake_segment_count,
                "real_segments": self.real_segment_count,
            },
            "segment_results": [s.to_dict() for s in self.segment_results],
            "spectral_summary": {
                k: round(v, 4) for k, v in self.spectral_summary.items()
            },
        }


class AudioDetector:
    """Stateless audio detection pipeline."""

    def __init__(self, segment_duration: float = 5.0, max_duration: float = 300.0):
        self.segment_duration = segment_duration
        self.max_duration = max_duration
        self._initialised = False

    def _ensure_loaded(self) -> None:
        if not self._initialised:
            get_audio_detector()   # warm-up
            self._initialised = True

    def detect(self, audio_path: str) -> AudioDetectionResult:
        self._ensure_loaded()
        t_start = time.perf_counter()

        # 1. Load audio
        try:
            audio, sr = load_audio(audio_path, sr=SR)
        except Exception as exc:
            logger.error("Audio load failed: %s", exc)
            raise

        # Trim to max duration
        max_samples = int(self.max_duration * sr)
        if len(audio) > max_samples:
            logger.info("Audio trimmed from %.1fs to %.1fs",
                        len(audio) / sr, self.max_duration)
            audio = audio[:max_samples]

        duration = len(audio) / sr

        # 2. Spectral summary for the whole clip
        try:
            spectral_summary = extract_spectral_features(audio, sr)
        except Exception:
            spectral_summary = {}

        # 3. Segment + infer
        segments = segment_audio(audio, sr=sr, segment_duration=self.segment_duration)
        detector = get_audio_detector()
        segment_results: List[SegmentResult] = []
        fake_confs: List[float] = []
        fake_count = 0
        real_count = 0

        for i, seg in enumerate(segments):
            t0 = i * self.segment_duration
            t1 = min(t0 + self.segment_duration, duration)

            try:
                pred, conf = detector.predict(seg, sr=sr)
            except Exception as exc:
                logger.warning("Segment %d inference failed: %s", i, exc)
                pred, conf = "REAL", 0.5

            try:
                seg_spectral = extract_spectral_features(seg, sr)
            except Exception:
                seg_spectral = {}

            sr_ = SegmentResult(
                segment_index=i,
                start_time=t0,
                end_time=t1,
                prediction=pred,
                confidence=conf,
                spectral_features=seg_spectral,
            )
            segment_results.append(sr_)

            if pred == "FAKE":
                fake_count += 1
                fake_confs.append(conf)
            else:
                real_count += 1

        # 4. Global aggregation
        total_seg = fake_count + real_count
        if total_seg == 0:
            global_pred = "REAL"
            global_conf = 0.5
        else:
            fake_ratio = fake_count / total_seg
            avg_fake_conf = float(np.mean(fake_confs)) if fake_confs else 0.0
            score = fake_ratio * 0.55 + avg_fake_conf * 0.45
            global_pred = "FAKE" if score >= 0.5 else "REAL"
            global_conf = score if global_pred == "FAKE" else 1.0 - score

        return AudioDetectionResult(
            prediction=global_pred,
            confidence=float(np.clip(global_conf, 0.0, 1.0)),
            processing_time=time.perf_counter() - t_start,
            duration=duration,
            sample_rate=sr,
            total_segments=len(segment_results),
            fake_segment_count=fake_count,
            real_segment_count=real_count,
            segment_results=segment_results,
            spectral_summary=spectral_summary,
        )


# ─── Singleton ────────────────────────────────────────────────────────────────
_audio_pipeline: Optional[AudioDetector] = None


def get_pipeline(segment_duration: float = 5.0) -> AudioDetector:
    global _audio_pipeline
    if _audio_pipeline is None:
        _audio_pipeline = AudioDetector(segment_duration=segment_duration)
    return _audio_pipeline
