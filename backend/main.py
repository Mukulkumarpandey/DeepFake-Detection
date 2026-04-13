"""
backend/main.py
---------------
FastAPI application — Deepfake Detection API

Endpoints:
  POST /detect-video   — upload a video file, returns detection JSON
  POST /detect-audio   — upload an audio file, returns detection JSON
  GET  /history        — get detection history
  GET  /history/{id}   — get single record
  DELETE /history/{id} — delete record
  DELETE /history      — clear all history
  GET  /stats          — overall statistics
  GET  /health         — liveness probe
  GET  /               — serve frontend index.html
"""
from contextlib import asynccontextmanager
import logging
import os
import sys
import time
from pathlib import Path

import aiofiles
import logging
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ─── Env ──────────────────────────────────────────────────────────────────────
load_dotenv()

# Ensure project root on path (for relative imports when running from any dir)
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("  DeepSentinel — Deepfake Detection API  v1.0.0")
    logger.info("  Docs  → http://localhost:8000/api/docs")
    logger.info("  UI    → http://localhost:8000/")
    logger.info("=" * 60)
    logger.info(
        "  ⚠ Ethical Notice: This tool detects AI-generated synthetic "
        "media and is intended solely for research and prevention of misuse."
    )
    logger.info("=" * 60)
    yield

# ─── Upload dir ───────────────────────────────────────────────────────────────
UPLOAD_DIR = ROOT / os.getenv("UPLOAD_DIR", "uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FRAMES = int(os.getenv("MAX_FRAMES_PER_VIDEO", "30"))
SEGMENT_DURATION = float(os.getenv("AUDIO_SEGMENT_DURATION", "5.0"))

ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

MAX_FILE_MB = 500   # hard limit per upload

# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Deepfake Detection API",
    description=(
        "Detect AI-generated synthetic media in video and audio files.\n\n"
        "⚠️ **Ethical Notice**: This tool is designed to detect AI-generated synthetic media "
        "and prevent misuse."
    ),
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Static frontend ──────────────────────────────────────────────────────────
FRONTEND_DIR = ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ─── Lazy-loaded pipelines ────────────────────────────────────────────────────
def get_video_pipeline():
    from backend.video_detector import get_pipeline as _vp
    return _vp(max_frames=MAX_FRAMES)


def get_audio_pipeline():
    from backend.audio_detector import get_pipeline as _ap
    return _ap(segment_duration=SEGMENT_DURATION)


def get_history_db():
    from backend.history import get_db
    return get_db()


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _check_size(file: UploadFile) -> None:
    pass   # size checked after save


async def _save_upload(file: UploadFile, suffix: str) -> Path:
    ts = int(time.time() * 1000)
    safe_name = f"{ts}_{file.filename}"
    dest = UPLOAD_DIR / safe_name
    async with aiofiles.open(dest, "wb") as f:
        content = await file.read()
        if len(content) > MAX_FILE_MB * 1024 * 1024:
            raise HTTPException(413, f"File exceeds {MAX_FILE_MB} MB limit.")
        await f.write(content)
    return dest


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"message": "Deepfake Detection API", "docs": "/api/docs"})


@app.get("/health", tags=["System"])
async def health():
    return {"status": "ok", "timestamp": time.time()}


@app.get("/stats", tags=["System"])
async def stats(db=Depends(get_history_db)):
    return db.stats()


# ── Video ─────────────────────────────────────────────────────────────────────

@app.post("/detect-video", tags=["Detection"])
async def detect_video(
    file: UploadFile = File(...),
    pipeline=Depends(get_video_pipeline),
    db=Depends(get_history_db),
):
    """
    Upload a video file and receive deepfake detection results.

    - **file**: Video file (mp4, avi, mov, mkv, webm) — max 500 MB
    - Returns: prediction (REAL/FAKE), confidence %, per-frame results,
      suspicious frames with annotated thumbnails.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO:
        raise HTTPException(
            400,
            f"Unsupported video format '{ext}'. Allowed: {', '.join(ALLOWED_VIDEO)}",
        )

    saved_path = await _save_upload(file, ext)
    logger.info("Video saved → %s", saved_path.name)

    try:
        result = pipeline.detect(str(saved_path))
    except Exception as exc:
        logger.exception("Video detection failed")
        raise HTTPException(500, f"Detection error: {exc}")
    finally:
        try:
            saved_path.unlink(missing_ok=True)
        except Exception:
            pass

    # Persist to history
    from backend.history import DetectionRecord
    record = DetectionRecord(
        id=None,
        media_type="video",
        filename=file.filename,
        prediction=result.prediction,
        confidence=result.confidence,
        processing_time=result.processing_time,
        timestamp=time.time(),
        extra={
            "fake_frames": result.fake_frame_count,
            "total_frames": result.total_frames_sampled,
            "faces_detected": result.faces_detected,
        },
    )
    record_id = db.add(record)

    response = result.to_dict()
    response["record_id"] = record_id
    return JSONResponse(response)


# ── Audio ─────────────────────────────────────────────────────────────────────

@app.post("/detect-audio", tags=["Detection"])
async def detect_audio(
    file: UploadFile = File(...),
    pipeline=Depends(get_audio_pipeline),
    db=Depends(get_history_db),
):
    """
    Upload an audio file and receive deepfake detection results.

    - **file**: Audio file (wav, mp3, flac, ogg, m4a) — max 500 MB
    - Returns: prediction (REAL/FAKE), confidence %, per-segment analysis,
      spectral features summary.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_AUDIO:
        raise HTTPException(
            400,
            f"Unsupported audio format '{ext}'. Allowed: {', '.join(ALLOWED_AUDIO)}",
        )

    saved_path = await _save_upload(file, ext)
    logger.info("Audio saved → %s", saved_path.name)

    try:
        result = pipeline.detect(str(saved_path))
    except Exception as exc:
        logger.exception("Audio detection failed")
        raise HTTPException(500, f"Detection error: {exc}")
    finally:
        try:
            saved_path.unlink(missing_ok=True)
        except Exception:
            pass

    from backend.history import DetectionRecord
    record = DetectionRecord(
        id=None,
        media_type="audio",
        filename=file.filename,
        prediction=result.prediction,
        confidence=result.confidence,
        processing_time=result.processing_time,
        timestamp=time.time(),
        extra={
            "duration": result.duration,
            "fake_segments": result.fake_segment_count,
            "total_segments": result.total_segments,
        },
    )
    record_id = db.add(record)

    response = result.to_dict()
    response["record_id"] = record_id
    return JSONResponse(response)


# ── History ───────────────────────────────────────────────────────────────────

@app.get("/history", tags=["History"])
async def get_history(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    media_type: str = Query(None, regex="^(video|audio)$"),
    db=Depends(get_history_db),
):
    records = db.get_all(limit=limit, offset=offset, media_type=media_type)
    return {"records": records, "count": len(records), "total": db.count()}


@app.get("/history/{record_id}", tags=["History"])
async def get_history_item(record_id: int, db=Depends(get_history_db)):
    record = db.get_by_id(record_id)
    if not record:
        raise HTTPException(404, "Record not found.")
    return record


@app.delete("/history/{record_id}", tags=["History"])
async def delete_history_item(record_id: int, db=Depends(get_history_db)):
    deleted = db.delete(record_id)
    if not deleted:
        raise HTTPException(404, "Record not found.")
    return {"deleted": record_id}


@app.delete("/history", tags=["History"])
async def clear_history(db=Depends(get_history_db)):
    count = db.clear_all()
    return {"cleared": count}





# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=int(os.getenv("APP_PORT", "8000")),
        reload=os.getenv("APP_ENV", "development") == "development",
    )
