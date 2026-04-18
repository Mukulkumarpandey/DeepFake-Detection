# 🛡️ DeepSentinel — AI Deepfake Detection System

> **Ethical Notice:** This tool is designed to detect AI-generated synthetic media and prevent misuse. Use responsibly and only on content you own or have permission to analyse.

A full-stack deepfake detection platform that analyses both **video** and **audio** for AI-generated synthetic manipulation using state-of-the-art deep learning models from HuggingFace.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎥 **Video Detection** | Frame extraction → DNN face detection → ViT/EfficientNet classification |
| 🎙️ **Audio Detection** | MFCC + wav2vec2 features → CNN/LSTM classification |
| 📷 **Live Webcam** | Real-time deepfake detection with configurable scan interval |
| 📊 **Confidence Scores** | Per-frame and per-segment confidence with visual bars |
| 🖼️ **Suspicious Frames** | Annotated thumbnails of detected fake frames |
| 📜 **Detection History** | SQLite-backed history with filtering and statistics |
| 🐳 **Docker Support** | One-command deployment |

---

## 🏗️ Folder Structure

```
deepfake/
├── frontend/               # Web UI (HTML + CSS + JS)
│   ├── index.html
│   ├── style.css
│   └── app.js
├── backend/
│   ├── main.py             # FastAPI app
│   ├── video_detector.py   # Video pipeline
│   ├── audio_detector.py   # Audio pipeline
│   └── history.py          # SQLite history
├── models/
│   ├── video_model.py      # HF ViT inference + EfficientNet training
│   ├── audio_model.py      # wav2vec2 + LSTM/CNN
│   └── weights/            # Downloaded model weights (auto-created)
├── utils/
│   ├── face_utils.py       # DNN / Haar face detection
│   ├── audio_utils.py      # MFCC + spectral features
│   └── visualization.py   # Frame annotation + base64 encoding
├── dataset/
│   ├── README.md           # Dataset download instructions
│   └── preprocess.py       # FF++ and ASVspoof preprocessing
├── uploads/                # Temporary upload storage (auto-created)
├── history.db              # SQLite database (auto-created)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Mukulkumarpandey/DeepFake-Detection
cd deepfake

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
# Edit .env as needed
```

### 3. Run the Server

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser.

API docs at **http://localhost:8000/api/docs**

---

## 🐳 Docker

```bash
# Build and run
docker-compose up --build

# Run in background
docker-compose up -d
```

---

## 🤖 Models

### Video Detection
- **Primary**: [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection) (ViT fine-tuned for deepfake detection)
- **Fallback**: EfficientNet-B0 (ImageNet weights from `timm`)
- Models are downloaded automatically on first run via HuggingFace Hub

### Audio Detection
- **Feature Extractor**: [`facebook/wav2vec2-base`](https://huggingface.co/facebook/wav2vec2-base) (pre-trained)
- **Classifier**: Lightweight BiLSTM classification head
- **Fallback**: MFCC-based spectral heuristic analysis

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/detect-video` | Upload video → REAL/FAKE + frame results |
| `POST` | `/detect-audio` | Upload audio → REAL/FAKE + segment results |
| `GET`  | `/history` | Detection history (paginated) |
| `GET`  | `/history/{id}` | Single detection record |
| `DELETE` | `/history/{id}` | Delete record |
| `DELETE` | `/history` | Clear all history |
| `GET`  | `/stats` | Aggregate statistics |
| `GET`  | `/health` | Liveness probe |

### Example Response (`/detect-video`)

```json
{
  "prediction": "FAKE",
  "confidence": 87.3,
  "processing_time": 2.14,
  "stats": {
    "total_frames_sampled": 30,
    "total_faces_detected": 28,
    "fake_frames": 22,
    "real_frames": 6
  },
  "frame_results": [...],
  "suspicious_frames": [...]
}
```

---

## 🎓 Training on Real Datasets

See [`dataset/README.md`](dataset/README.md) for full instructions.

```bash
# Train video model on FaceForensics++
python -m models.video_model --data_dir dataset/ff++ --epochs 20

# Fine-tune audio head on ASVspoof
python -m models.audio_model --data_dir dataset/asvspoof --epochs 15
```

---

## 🔒 Ethics & Legal

- This tool is for **research and protective purposes only**
- Do not use to create, enable, or assist in creating deepfakes
- Always obtain consent before analysing third-party media
- Detection accuracy is not 100% — do not use as sole evidence

---

## 📋 Requirements

- Python 3.10+
- 4 GB RAM minimum (8 GB recommended for GPU)
- CUDA-capable GPU recommended for production
- ffmpeg installed (for audio conversion)

---

## 📄 License

MIT — See `LICENSE` for details.
