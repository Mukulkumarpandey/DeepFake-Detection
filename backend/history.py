"""
backend/history.py
------------------
SQLite-backed detection history manager (sync, thread-safe).
"""
import json
import logging
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "history.db"


@dataclass
class DetectionRecord:
    id: Optional[int]
    media_type: str          # "video" | "audio"
    filename: str
    prediction: str          # "REAL" | "FAKE"
    confidence: float        # 0–1
    processing_time: float   # seconds
    timestamp: float         # unix epoch
    extra: Dict[str, Any]    # arbitrary JSON (frame results, etc.)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["timestamp_iso"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.timestamp)
        )
        return d


class HistoryDB:
    """Thread-safe SQLite wrapper for detection records."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    media_type      TEXT    NOT NULL,
                    filename        TEXT    NOT NULL,
                    prediction      TEXT    NOT NULL,
                    confidence      REAL    NOT NULL,
                    processing_time REAL    NOT NULL,
                    timestamp       REAL    NOT NULL,
                    extra           TEXT    DEFAULT '{}'
                )
            """)
            conn.commit()
        logger.info("History DB initialised at %s.", self.db_path)

    # ── Write ─────────────────────────────────────────────────────────────────
    def add(self, record: DetectionRecord) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO detections
                    (media_type, filename, prediction, confidence,
                     processing_time, timestamp, extra)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.media_type,
                    record.filename,
                    record.prediction,
                    record.confidence,
                    record.processing_time,
                    record.timestamp,
                    json.dumps(record.extra),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    # ── Read ──────────────────────────────────────────────────────────────────
    def get_all(
        self,
        limit: int = 100,
        offset: int = 0,
        media_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM detections "
        params: List[Any] = []
        if media_type:
            query += "WHERE media_type = ? "
            params.append(media_type)
        query += "ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params += [limit, offset]
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM detections WHERE id = ?", (record_id,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]

    # ── Delete ────────────────────────────────────────────────────────────────
    def delete(self, record_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM detections WHERE id = ?", (record_id,)
            )
            conn.commit()
        return cur.rowcount > 0

    def clear_all(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM detections")
            conn.commit()
        return cur.rowcount

    # ── Stats ────────────────────────────────────────────────────────────────
    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN prediction='FAKE' THEN 1 ELSE 0 END) AS fake_count,
                    SUM(CASE WHEN prediction='REAL' THEN 1 ELSE 0 END) AS real_count,
                    AVG(confidence) AS avg_confidence,
                    AVG(processing_time) AS avg_processing_time
                FROM detections
                """
            ).fetchone()
        return dict(rows) if rows else {}

    # ── Helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        try:
            d["extra"] = json.loads(d.get("extra", "{}"))
        except (json.JSONDecodeError, TypeError):
            d["extra"] = {}
        d["timestamp_iso"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(d["timestamp"])
        )
        return d


# ─── Singleton ────────────────────────────────────────────────────────────────
_db: Optional[HistoryDB] = None


def get_db() -> HistoryDB:
    global _db
    if _db is None:
        _db = HistoryDB()
    return _db
