"""
dataset/preprocess.py
---------------------
Preprocessing scripts for:
  - FaceForensics++ → extract face crops from videos
  - ASVspoof 2019   → split audio files into train/val sets
"""
import argparse
import logging
import os
import random
import shutil
from pathlib import Path
from typing import List, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ─── Video Preprocessing ──────────────────────────────────────────────────────
def preprocess_video(input_dir: str, output_dir: str, val_ratio: float = 0.15) -> None:
    """
    Extract face crops from FaceForensics++ videos.
    input_dir should contain:
        original_sequences/actors/c23/videos/
        manipulated_sequences/*/c23/videos/
    """
    try:
        import cv2
        from utils.face_utils import detect_faces, extract_frames, load_face_detector
    except ImportError as e:
        logger.error("Missing dependency: %s", e)
        return

    load_face_detector()
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    splits = {"train": [], "val": []}
    label_dirs = {
        "real": input_path / "original_sequences" / "actors" / "c23" / "videos",
        "fake": input_path / "manipulated_sequences",
    }

    for label, base_dir in label_dirs.items():
        if not base_dir.exists():
            logger.warning("Directory not found: %s", base_dir)
            continue

        if label == "fake":
            video_files: List[Path] = list(base_dir.rglob("*.mp4"))
        else:
            video_files = list(base_dir.glob("*.mp4"))

        random.shuffle(video_files)
        n_val = max(1, int(len(video_files) * val_ratio))
        assignment = (
            [(f, "val") for f in video_files[:n_val]] +
            [(f, "train") for f in video_files[n_val:]]
        )

        for vid_path, split in assignment:
            out_dir = output_path / split / label
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                frames = extract_frames(str(vid_path), max_frames=20)
                for bgr, ts in frames:
                    faces = detect_faces(bgr)
                    for i, (face_rgb, _) in enumerate(faces):
                        import cv2 as cv
                        from PIL import Image
                        import numpy as np
                        img = Image.fromarray(face_rgb)
                        out_name = f"{vid_path.stem}_{ts:.2f}_{i}.jpg"
                        img.save(out_dir / out_name)
                logger.info("[%s/%s] %s — %d frames", split, label, vid_path.name, len(frames))
            except Exception as exc:
                logger.error("Error processing %s: %s", vid_path.name, exc)

    logger.info("Video preprocessing complete → %s", output_dir)


# ─── Audio Preprocessing ──────────────────────────────────────────────────────
def preprocess_audio(input_dir: str, output_dir: str, val_ratio: float = 0.15) -> None:
    """
    Organise ASVspoof 2019 LA partition into train/val/real/fake layout.
    input_dir should point to the LA/ directory (containing ASVspoof_LA_cm_protocols/).
    """
    import soundfile as sf

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    protocol_dir = input_path / "ASVspoof2019_LA_cm_protocols"
    if not protocol_dir.exists():
        logger.warning("Protocol dir not found; trying flat structure…")
        _preprocess_audio_flat(input_path, output_path, val_ratio)
        return

    for split_name, protocol_file, audio_subdir in [
        ("train", "ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
        ("val",   "ASVspoof2019.LA.cm.dev.trl.txt",   "ASVspoof2019_LA_dev"),
    ]:
        proto = protocol_dir / protocol_file
        if not proto.exists():
            logger.warning("Missing protocol: %s", proto)
            continue

        audio_dir = input_path / audio_subdir / "flac"
        with open(proto) as f:
            lines = f.read().strip().splitlines()

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            file_id = parts[1]
            label_raw = parts[4].upper()        # "bonafide" or "spoof"
            label = "real" if label_raw == "BONAFIDE" else "fake"

            src = audio_dir / f"{file_id}.flac"
            if not src.exists():
                continue

            dst_dir = output_path / split_name / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst_dir / f"{file_id}.flac")

        logger.info("[%s] organised.", split_name)

    logger.info("Audio preprocessing complete → %s", output_dir)


def _preprocess_audio_flat(input_path: Path, output_path: Path, val_ratio: float) -> None:
    """Flat layout fallback: expects input_path/{real,fake}/*.wav"""
    for label in ["real", "fake"]:
        files = list((input_path / label).glob("*.wav")) + \
                list((input_path / label).glob("*.flac"))
        random.shuffle(files)
        n_val = max(1, int(len(files) * val_ratio))
        for i, f in enumerate(files):
            split = "val" if i < n_val else "train"
            dst = output_path / split / label
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst / f.name)
    logger.info("Flat audio preprocessing complete.")


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess deepfake datasets")
    parser.add_argument("--mode", choices=["video", "audio"], required=True)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    args = parser.parse_args()

    if args.mode == "video":
        preprocess_video(args.input_dir, args.output_dir, args.val_ratio)
    else:
        preprocess_audio(args.input_dir, args.output_dir, args.val_ratio)
