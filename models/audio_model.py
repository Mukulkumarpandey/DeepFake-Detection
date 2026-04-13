"""
models/audio_model.py
---------------------
Audio deepfake detection using:
  - HuggingFace facebook/wav2vec2-base as the pre-trained feature extractor
  - A trainable binary classification head on top
Plus a full training pipeline for ASVspoof 2019 dataset.
"""
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
HF_AUDIO_MODEL_ID = os.getenv("AUDIO_MODEL_ID", "facebook/wav2vec2-base")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS_DIR = Path(__file__).parent / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
SR = 16_000


# ─── Classification Head ──────────────────────────────────────────────────────
class AudioClassificationHead(nn.Module):
    """Lightweight head on top of wav2vec2 features (768-dim → binary)."""

    def __init__(self, input_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),          # 0 = REAL, 1 = FAKE
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─── MFCC-based CNN (standalone, no wav2vec2) ─────────────────────────────────
class MFCCDeepfakeCNN(nn.Module):
    """
    Fallback 1D-CNN + BiLSTM operating on MFCC (80-dim) features.
    Works without transformers installed.
    """
    def __init__(self, input_dim: int = 80):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm1d(64),
            nn.AdaptiveAvgPool1d(16),
        )
        self.lstm = nn.LSTM(64, 128, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 80)
        x = x.unsqueeze(1)                        # (B, 1, 80)
        x = self.cnn(x)                            # (B, 64, 16)
        x = x.permute(0, 2, 1)                    # (B, 16, 64)
        out, _ = self.lstm(x)                     # (B, 16, 256)
        x = out[:, -1, :]                         # last step
        return self.head(x)


# ─── Main Detector ────────────────────────────────────────────────────────────
class AudioDeepfakeDetector:
    """
    Two-stage pipeline:
      1. wav2vec2 features (HF) → classification head
      2. Fallback: MFCC fingerprint → MFCCDeepfakeCNN
    """

    def __init__(self):
        self._feature_extractor = None
        self._wav2vec2 = None
        self._head: Optional[AudioClassificationHead] = None
        self._fallback: Optional[MFCCDeepfakeCNN] = None
        self._use_wav2vec2 = False
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
            logger.info("Loading wav2vec2-base feature extractor…")
            self._feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                HF_AUDIO_MODEL_ID
            )
            self._wav2vec2 = Wav2Vec2Model.from_pretrained(HF_AUDIO_MODEL_ID).to(DEVICE).eval()
            self._head = AudioClassificationHead(input_dim=768).to(DEVICE).eval()

            # Load fine-tuned head weights if they exist
            head_ckpt = WEIGHTS_DIR / "audio_head.pth"
            if head_ckpt.exists():
                self._head.load_state_dict(torch.load(head_ckpt, map_location=DEVICE))
                logger.info("Fine-tuned audio head loaded.")
            else:
                logger.warning(
                    "No fine-tuned audio head found at %s. "
                    "Predictions use spectral heuristics.", head_ckpt
                )

            self._use_wav2vec2 = True
            logger.info("Audio detector (wav2vec2) ready on %s.", DEVICE)

        except Exception as exc:
            logger.warning("wav2vec2 load failed (%s). Using MFCC-CNN fallback.", exc)
            self._fallback = MFCCDeepfakeCNN().to(DEVICE).eval()
            cnn_ckpt = WEIGHTS_DIR / "audio_cnn.pth"
            if cnn_ckpt.exists():
                self._fallback.load_state_dict(torch.load(cnn_ckpt, map_location=DEVICE))
                logger.info("MFCC-CNN weights loaded.")
            self._use_wav2vec2 = False

        self._loaded = True

    # ── Heuristic spectral scoring (works without training) ────────────────────
    @staticmethod
    def _spectral_heuristic(audio: np.ndarray, sr: int = SR) -> float:
        """
        Compute a 'fakeness' score in [0, 1] from spectral statistics.
        Synthetic audio tends to have lower spectral variance and smoother
        zero-crossing dynamics.
        """
        try:
            import librosa
            zcr = float(np.std(librosa.feature.zero_crossing_rate(audio)))
            sc_std = float(np.std(librosa.feature.spectral_centroid(y=audio, sr=sr)))
            rms_std = float(np.std(librosa.feature.rms(y=audio)))

            # Normalise each feature; lower variance → higher fake score
            # These thresholds are approximate and dataset-dependent
            zcr_score = 1.0 - min(zcr / 0.04, 1.0)
            sc_score = 1.0 - min(sc_std / 500.0, 1.0)
            rms_score = 1.0 - min(rms_std / 0.05, 1.0)

            return float(np.clip((zcr_score + sc_score + rms_score) / 3.0, 0.0, 1.0))
        except Exception:
            return 0.5   # neutral if librosa unavailable

    def predict(
        self, audio: np.ndarray, sr: int = SR
    ) -> Tuple[str, float]:
        """
        Predict whether audio is REAL or FAKE.
        Returns (label, confidence).
        """
        if not self._loaded:
            self.load()

        if self._use_wav2vec2 and self._wav2vec2 is not None:
            return self._predict_wav2vec2(audio, sr)

        if self._fallback is not None:
            return self._predict_mfcc(audio)

        # Pure heuristic fallback
        score = self._spectral_heuristic(audio, sr)
        label = "FAKE" if score >= 0.5 else "REAL"
        return label, max(score, 1.0 - score)

    def _predict_wav2vec2(self, audio: np.ndarray, sr: int) -> Tuple[str, float]:
        inputs = self._feature_extractor(
            audio, sampling_rate=sr, return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(DEVICE)
        with torch.no_grad():
            hidden = self._wav2vec2(input_values).last_hidden_state   # (1, T, 768)
            pooled = hidden.mean(dim=1)                                # (1, 768)
            logits = self._head(pooled)                                # (1, 2)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        # If head is not fine-tuned, blend with heuristic
        heuristic = self._spectral_heuristic(audio, sr)
        fake_prob = float(probs[1]) * 0.6 + heuristic * 0.4

        fake_prob = float(np.clip(fake_prob, 0.0, 1.0))
        label = "FAKE" if fake_prob >= 0.5 else "REAL"
        return label, max(fake_prob, 1.0 - fake_prob)

    def _predict_mfcc(self, audio: np.ndarray) -> Tuple[str, float]:
        from utils.audio_utils import compute_audio_fingerprint
        feat = compute_audio_fingerprint(audio)
        tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = self._fallback(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        fake_prob = float(probs[1])
        label = "FAKE" if fake_prob >= 0.5 else "REAL"
        return label, max(fake_prob, 1.0 - fake_prob)


# ─── Singleton ────────────────────────────────────────────────────────────────
_audio_detector: Optional[AudioDeepfakeDetector] = None


def get_audio_detector() -> AudioDeepfakeDetector:
    global _audio_detector
    if _audio_detector is None:
        _audio_detector = AudioDeepfakeDetector()
        _audio_detector.load()
    return _audio_detector


# ─── Training Script ──────────────────────────────────────────────────────────
def train(
    data_dir: str,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 2e-4,
    save_head_path: str = str(WEIGHTS_DIR / "audio_head.pth"),
) -> None:
    """
    Fine-tune the classification head on ASVspoof 2019 (LA partition).

    Expected data_dir layout:
        data_dir/
            train/real/<wav files>
            train/fake/<wav files>
            val/real/<wav files>
            val/fake/<wav files>

    Usage:
        python -m models.audio_model --data_dir /path/to/asvspoof --epochs 15
    """
    import glob
    from torch.utils.data import DataLoader, Dataset
    from torch.optim import AdamW
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    class ASVDataset(Dataset):
        def __init__(self, split: str):
            self.samples = []
            for lbl_idx, lbl in enumerate(["real", "fake"]):
                pattern = os.path.join(data_dir, split, lbl, "*.wav")
                for f in glob.glob(pattern):
                    self.samples.append((f, lbl_idx))

        def __len__(self): return len(self.samples)

        def __getitem__(self, idx):
            path, label = self.samples[idx]
            import soundfile as sf
            audio, _ = sf.read(path, dtype="float32")
            return audio[:SR * 5], label   # max 5 seconds

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(HF_AUDIO_MODEL_ID)
    wav2vec2 = Wav2Vec2Model.from_pretrained(HF_AUDIO_MODEL_ID).to(DEVICE).eval()
    head = AudioClassificationHead().to(DEVICE)
    optimizer = AdamW(head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss, correct, total = 0.0, 0, 0
        train_ds = ASVDataset("train")
        for audio, label in train_ds:
            inp = extractor(audio, sampling_rate=SR, return_tensors="pt", padding=True)
            input_values = inp.input_values.to(DEVICE)
            with torch.no_grad():
                hidden = wav2vec2(input_values).last_hidden_state.mean(dim=1)
            logits = head(hidden)
            lbl_t = torch.tensor([label]).to(DEVICE)
            loss = criterion(logits, lbl_t)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            correct += (logits.argmax(1) == lbl_t).sum().item()
            total += 1
        logger.info("Epoch %d | Loss %.4f | Acc %.3f", epoch, total_loss / total, correct / total)

    torch.save(head.state_dict(), save_head_path)
    print(f"Head saved to {save_head_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    train(args.data_dir, args.epochs, lr=args.lr)
