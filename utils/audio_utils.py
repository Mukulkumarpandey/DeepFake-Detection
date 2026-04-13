"""
utils/audio_utils.py
--------------------
Audio preprocessing helpers: MFCC extraction, normalisation,
segmentation, and spectral feature computation.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Optional imports — graceful fallback if librosa not installed
try:
    import librosa
    import librosa.feature
    _LIBROSA_OK = True
except ImportError:
    _LIBROSA_OK = False
    logger.warning("librosa not installed. Audio analysis will be limited.")


# ─── Constants ────────────────────────────────────────────────────────────────
SR = 16_000          # target sample rate (Hz)
N_MFCC = 40         # number of MFCC coefficients
HOP_LENGTH = 512
N_FFT = 2048
SEGMENT_DURATION = 5.0   # seconds per segment


def load_audio(path: str, sr: int = SR) -> Tuple[np.ndarray, int]:
    """Load an audio file and resample to *sr*."""
    if not _LIBROSA_OK:
        raise ImportError("librosa is required for audio processing.")
    y, orig_sr = librosa.load(path, sr=sr, mono=True)
    return y, sr


def extract_mfcc(
    y: np.ndarray,
    sr: int = SR,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """
    Compute MFCC matrix of shape (n_mfcc, T).
    Returns mean + std across time → shape (n_mfcc * 2,).
    """
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc,
        n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.concatenate([mfcc_mean, mfcc_std])   # (80,)


def extract_spectral_features(y: np.ndarray, sr: int = SR) -> Dict[str, float]:
    """Extract a rich set of spectral features used for anomaly scoring."""
    features: Dict[str, float] = {}

    # Spectral centroid
    sc = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_centroid_mean"] = float(np.mean(sc))
    features["spectral_centroid_std"] = float(np.std(sc))

    # Spectral bandwidth
    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_bandwidth_mean"] = float(np.mean(sb))
    features["spectral_bandwidth_std"] = float(np.std(sb))

    # Spectral rolloff
    sr_ = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_rolloff_mean"] = float(np.mean(sr_))

    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    # RMS energy
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    # Chroma features
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["chroma_mean"] = float(np.mean(chroma))
    features["chroma_std"] = float(np.std(chroma))

    # Spectral contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features["spectral_contrast_mean"] = float(np.mean(contrast))

    return features


def segment_audio(
    y: np.ndarray,
    sr: int = SR,
    segment_duration: float = SEGMENT_DURATION,
) -> List[np.ndarray]:
    """Split audio into fixed-length segments."""
    seg_len = int(segment_duration * sr)
    if len(y) <= seg_len:
        return [y]
    segments = [y[i : i + seg_len] for i in range(0, len(y) - seg_len + 1, seg_len)]
    return segments


def compute_audio_fingerprint(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Compute a combined 80-dim feature vector (MFCC mean+std)
    used as input to the classification model.
    """
    return extract_mfcc(y, sr=sr)
