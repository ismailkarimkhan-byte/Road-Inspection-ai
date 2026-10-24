"""SQLite storage for inspection records.

All queries are parameterised. The schema is versioned (``schema_version``)
so the Portfolio Edition can add tables (road sections, engineer reviews)
through migrations without losing University Edition data.

AI detections and human notes are stored separately: ``detections`` holds
only model output; ``inspections.notes`` holds what the user typed.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS inspections (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at            TEXT    NOT NULL,              -- ISO-8601 local time
    location              TEXT,                          -- optional free text, user-entered
    notes                 TEXT,                          -- optional, user-entered (not AI output)
    original_filename     TEXT,
    image_path            TEXT    NOT NULL,              -- stored copy of the original
    annotated_path        TEXT,
    image_sha256          TEXT    NOT NULL,
    image_width           INTEGER NOT NULL,
    image_height          INTEGER NOT NULL,
    model_version         TEXT    NOT NULL,
    model_path            TEXT    NOT NULL,
    device                TEXT    NOT NULL,
    confidence_threshold  REAL    NOT NULL CHECK (confidence_threshold BETWEEN 0 AND 1),
    iou_threshold         REAL    NOT NULL CHECK (iou_threshold BETWEEN 0 AND 1),
    inference_ms          REAL,
    detection_count       INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS detections (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id  INTEGER NOT NULL REFERENCES inspections(id) ON DELETE CASCADE,
    class_code     TEXT    NOT NULL,
    class_name     TEXT    NOT NULL,
    confidence     REAL    NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_detections_inspection ON detections(inspection_id);
CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at);
"""


@dataclass
class DetectionRow:
    class_code: str
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    id: int | None = None


@dataclass
class InspectionRecord:
    created_at: str
    image_path: str
    image_sha256: str
    image_width: int
    image_height: int
    model_version: str
    model_path: str
    device: str
    confidence_threshold: float
    iou_threshold: float
    location: str | None = None
    notes: str | None = None
    original_filename: str | None = None
    annotated_path: str | None = None
    inference_ms: float | None = None
    detections: list[DetectionRow] = field(default_factory=list)
    id: int | None = None

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.detections:
            out[d.class_code] = out.get(d.class_code, 0) + 1
        return out


_INSPECTION_COLS = (
    "created_at", "location", "notes", "original_filename", "image_path", "annotated_path",
    "image_sha256", "image_width", "image_height", "model_version", "model_path", "device",
    "confidence_threshold", "iou_threshold", "inference_ms",
)


class InspectionRepository:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as c:
            c.executescript(SCHEMA)
            row = c.execute("SELECT version FROM schema_version").fetchone()
            if row is None:
                c.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
            elif row["version"] > SCHEMA_VERSION:
                raise RuntimeError(f"Database schema v{row['version']} is newer than this code (v{SCHEMA_VERSION})")

    def schema_version(self) -> int:
        with self._connect() as c:
            return c.execute("SELECT version FROM schema_version").fetchone()["version"]

    # ------------------------------------------------------------------ create
    def create(self, rec: InspectionRecord) -> int:
        with self._connect() as c:
            values = [getattr(rec, k) for k in _INSPECTION_COLS] + [rec.detection_count]
            cur = c.execute(
                f"INSERT INTO inspections ({', '.join(_INSPECTION_COLS)}, detection_count) "
                f"VALUES ({', '.join('?' * (len(_INSPECTION_COLS) + 1))})", values)
            iid = cur.lastrowid
            c.executemany(
                "INSERT INTO detections (inspection_id, class_code, class_name, confidence, x1, y1, x2, y2) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(iid, d.class_code, d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2) for d in rec.detections])
        rec.id = iid
        return iid

    # ------------------------------------------------------------------ read
    def get(self, inspection_id: int) -> InspectionRecord | None:
        with self._connect() as c:
            row = c.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
            if row is None:
                return None
            dets = c.execute("SELECT * FROM detections WHERE inspection_id = ? ORDER BY confidence DESC",
                             (inspection_id,)).fetchall()
        return self._to_record(row, dets)

    def list(self, search: str | None = None, class_code: str | None = None,
             date_from: str | None = None, date_to: str | None = None, limit: int = 200) -> list[InspectionRecord]:
        """Newest first. ``search`` matches location, notes or file name; dates are 'YYYY-MM-DD'."""
        where, params = [], []
        if search:
            where.append("(location LIKE ? OR notes LIKE ? OR original_filename LIKE ?)")
            params += [f"%{search}%"] * 3
        if class_code:
            where.append("id IN (SELECT inspection_id FROM detections WHERE class_code = ?)")
            params.append(class_code)
        if date_from:
            where.append("substr(created_at, 1, 10) >= ?")
            params.append(date_from)
        if date_to:
            where.append("substr(created_at, 1, 10) <= ?")
            params.append(date_to)
        sql = "SELECT id FROM inspections"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as c:
            ids = [r["id"] for r in c.execute(sql, params).fetchall()]
        return [self.get(i) for i in ids]  # type: ignore[misc]

    def count(self) -> int:
        with self._connect() as c:
            return c.execute("SELECT COUNT(*) AS n FROM inspections").fetchone()["n"]

    # ------------------------------------------------------------------ update / delete
    def update_details(self, inspection_id: int, location: str | None, notes: str | None) -> bool:
        """Update only user-entered fields. AI detections are never edited."""
        with self._connect() as c:
            cur = c.execute("UPDATE inspections SET location = ?, notes = ? WHERE id = ?",
                            (location, notes, inspection_id))
            return cur.rowcount == 1

    def delete(self, inspection_id: int) -> InspectionRecord | None:
        """Delete the record (detections cascade). Returns the deleted record so callers can remove files."""
        rec = self.get(inspection_id)
        if rec is None:
            return None
        with self._connect() as c:
            c.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
        return rec

    @staticmethod
    def _to_record(row: sqlite3.Row, dets: list[sqlite3.Row]) -> InspectionRecord:
        return InspectionRecord(
            **{k: row[k] for k in _INSPECTION_COLS},
            id=row["id"],
            detections=[DetectionRow(d["class_code"], d["class_name"], d["confidence"],
                                     d["x1"], d["y1"], d["x2"], d["y2"], d["id"]) for d in dets],
        )
