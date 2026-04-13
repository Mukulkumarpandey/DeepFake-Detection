# Dataset Guide — Deepfake Detection

## 1. Video Dataset — FaceForensics++

**Paper:** _FaceForensics++: Learning to Detect Manipulated Facial Images_ (ICCV 2019)
**License:** Academic use only (requires registration)

### Download Steps

1. Fill out the request form:
   <https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform>

2. Clone the official download script:
   ```bash
   git clone https://github.com/ondyari/FaceForensics.git
   cd FaceForensics/dataset
   ```

3. Download compressed (c23) subset — recommended for training:
   ```bash
   python download_FaceForensics.py \
       /path/to/save \
       -d all \
       -c c23 \
       -t videos
   ```

### Expected Layout After Preprocessing:

```
dataset/ff++/
    train/
        real/   ← PNG face crops from original videos
        fake/   ← PNG face crops from deepfake videos
    val/
        real/
        fake/
```

### Preprocessing (extract faces from videos):

```bash
python dataset/preprocess.py \
    --mode video \
    --input_dir /path/to/FaceForensics \
    --output_dir dataset/ff++
```

---

## 2. Audio Dataset — ASVspoof 2019

**Task:** Logical Access (LA) — synthetic voice vs. real speech
**License:** Open for research (no registration needed)

### Download Steps

```bash
# Register at: https://datashare.ed.ac.uk/handle/10283/3336
# Direct wget:
wget https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip
unzip LA.zip -d dataset/asvspoof/
```

### Expected Layout After Preprocessing:

```
dataset/asvspoof/
    train/
        real/   ← bonafide .wav files
        fake/   ← spoofed .wav files
    val/
        real/
        fake/
```

### Preprocessing (split into train/val):

```bash
python dataset/preprocess.py \
    --mode audio \
    --input_dir /path/to/LA \
    --output_dir dataset/asvspoof
```

---

## 3. Disk Space Requirements

| Dataset             | Size (compressed) | Size (extracted) |
|---------------------|-------------------|------------------|
| FaceForensics++ c23 | ~10 GB            | ~30 GB           |
| ASVspoof 2019 LA    | ~5 GB             | ~12 GB           |

---

## 4. Training Models

After datasets are prepared:

```bash
# Train video model (EfficientNet-B4 on FF++)
python -m models.video_model \
    --data_dir dataset/ff++ \
    --epochs 20 \
    --batch_size 32

# Fine-tune audio classification head (wav2vec2 on ASVspoof)
python -m models.audio_model \
    --data_dir dataset/asvspoof \
    --epochs 15
```

Weights are saved to `models/weights/`.

---

> **Ethical Notice:** These datasets and this tool are intended *solely* for research into
> detecting AI-generated synthetic media. Do not use for harmful purposes.
