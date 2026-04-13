"""
models/video_model.py
---------------------
Video deepfake detection using a ViT model from HuggingFace
(dima806/deepfake_vs_real_image_detection) for inference,
plus a full EfficientNet-B4 training pipeline for FaceForensics++.
"""
import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
HF_MODEL_ID = os.getenv("VIDEO_MODEL_ID", "dima806/deepfake_vs_real_image_detection")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS_DIR = Path(__file__).parent / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


class VideoDeepfakeDetector:
    """
    Inference wrapper around HuggingFace image-classification pipeline.
    Falls back to EfficientNet-B0 (ImageNet weights) if HF model unavailable.
    """

    def __init__(self, model_id: str = HF_MODEL_ID):
        self.model_id = model_id
        self._pipeline = None
        self._fallback_model = None
        self._fallback_transform = None
        self._loaded = False

    # ── Loading ───────────────────────────────────────────────────────────────
    def load(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import pipeline as hf_pipeline
            logger.info("Loading HuggingFace model: %s …", self.model_id)
            self._pipeline = hf_pipeline(
                "image-classification",
                model=self.model_id,
                device=0 if DEVICE == "cuda" else -1,
            )
            logger.info("HuggingFace video model loaded on %s.", DEVICE)
        except Exception as exc:
            logger.warning("HF model load failed (%s). Using EfficientNet fallback.", exc)
            self._load_fallback()
        self._loaded = True

    def _load_fallback(self) -> None:
        """EfficientNet-B0 with ImageNet weights — used as feature extractor."""
        import timm
        from torchvision import transforms

        self._fallback_model = timm.create_model(
            "efficientnet_b0", pretrained=True, num_classes=2
        ).eval().to(DEVICE)

        self._fallback_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        logger.info("EfficientNet-B0 fallback loaded on %s.", DEVICE)

    # ── Inference ─────────────────────────────────────────────────────────────
    def predict(self, face_rgb: np.ndarray) -> Tuple[str, float]:
        """
        Run inference on a single face crop (RGB, uint8).
        Returns (label, confidence) where label ∈ {'REAL', 'FAKE'}.
        """
        if not self._loaded:
            self.load()

        pil_img = Image.fromarray(face_rgb).convert("RGB")

        if self._pipeline is not None:
            results = self._pipeline(pil_img)
            # Normalise label names from the HF model
            best = max(results, key=lambda r: r["score"])
            raw_label = best["label"].upper()
            label = "FAKE" if "FAKE" in raw_label or "FORGED" in raw_label else "REAL"
            return label, float(best["score"])

        # Fallback: EfficientNet logit-based score
        tensor = self._fallback_transform(pil_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = self._fallback_model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        # class 0 = REAL, class 1 = FAKE (ImageNet order — heuristic)
        fake_prob = float(probs[1])
        label = "FAKE" if fake_prob >= 0.5 else "REAL"
        return label, max(fake_prob, 1.0 - fake_prob)


# ─── Singleton ────────────────────────────────────────────────────────────────
_detector: Optional[VideoDeepfakeDetector] = None


def get_video_detector() -> VideoDeepfakeDetector:
    global _detector
    if _detector is None:
        _detector = VideoDeepfakeDetector()
        _detector.load()
    return _detector


# ─── Training Script ──────────────────────────────────────────────────────────
def train(
    data_dir: str,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
    save_path: str = str(WEIGHTS_DIR / "video_model.pth"),
) -> None:
    """
    Full training pipeline for FaceForensics++ dataset.

    Expected data_dir layout:
        data_dir/
            train/real/<images>
            train/fake/<images>
            val/real/<images>
            val/fake/<images>

    Usage:
        python -m models.video_model --data_dir /path/to/ff++ --epochs 20
    """
    import timm
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    model = timm.create_model("efficientnet_b4", pretrained=True, num_classes=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total += imgs.size(0)
        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                val_correct += (out.argmax(1) == labels).sum().item()
                val_total += imgs.size(0)
        val_acc = val_correct / val_total

        logger.info(
            "Epoch %d/%d | Loss %.4f | Train Acc %.3f | Val Acc %.3f",
            epoch, epochs, total_loss / total, correct / total, val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            logger.info("  ✔ Best model saved → %s", save_path)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train video deepfake detector")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save_path", default=str(WEIGHTS_DIR / "video_model.pth"))
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.save_path)
