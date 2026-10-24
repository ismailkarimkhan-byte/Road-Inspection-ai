"""Inspection workflow: uploaded image → validation → detection → stored files → database record."""

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.database.repository import DetectionRow, InspectionRecord, InspectionRepository
from src.detection.inference import Detector, InferenceResult, draw_detections
from src.processing.image_io import decode_image


def analyse(image_bytes: bytes, detector: Detector, conf: float, iou: float,
            max_bytes: int, max_side_px: int) -> tuple[np.ndarray, InferenceResult, np.ndarray]:
    """Validate and decode the upload, run detection, draw boxes. Nothing is stored."""
    image = decode_image(image_bytes, max_bytes=max_bytes, max_side_px=max_side_px)
    result = detector.predict(image, conf=conf, iou=iou)
    return image, result, draw_detections(image, result.detections)


def _safe_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in (".jpg", ".jpeg", ".png", ".bmp") else ".jpg"


def save_inspection(
    repo: InspectionRepository,
    storage_dir: Path,
    image_bytes: bytes,
    image: np.ndarray,
    annotated: np.ndarray,
    result: InferenceResult,
    original_filename: str | None = None,
    location: str | None = None,
    notes: str | None = None,
    now: datetime | None = None,
) -> int:
    """Store the original bytes (unchanged), the annotated image and the database record.

    Files are written to ``storage_dir/<timestamp>_<hash8>/`` with generated
    names; the uploaded file name is recorded but never used as a path.
    """
    now = now or datetime.now()
    digest = hashlib.sha256(image_bytes).hexdigest()
    folder = Path(storage_dir) / f"{now:%Y%m%d_%H%M%S}_{digest[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    original_path = folder / f"original{_safe_suffix(original_filename)}"
    annotated_path = folder / "annotated.jpg"
    original_path.write_bytes(image_bytes)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise IOError("Could not encode annotated image")
    annotated_path.write_bytes(buf.tobytes())

    h, w = image.shape[:2]
    rec = InspectionRecord(
        created_at=now.isoformat(timespec="seconds"),
        image_path=str(original_path), annotated_path=str(annotated_path),
        image_sha256=digest, image_width=w, image_height=h,
        model_version=result.model.version, model_path=result.model.path, device=result.model.device,
        confidence_threshold=result.confidence_threshold, iou_threshold=result.iou_threshold,
        inference_ms=result.inference_ms,
        location=(location or "").strip() or None, notes=(notes or "").strip() or None,
        original_filename=Path(original_filename).name if original_filename else None,
        detections=[DetectionRow(d.class_code, d.class_name, round(d.confidence, 4),
                                 round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1))
                    for d in result.detections],
    )
    try:
        return repo.create(rec)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)  # do not leave orphan files
        raise


def delete_inspection(repo: InspectionRepository, inspection_id: int, storage_dir: Path) -> bool:
    """Delete a record and its stored image folder (only if that folder is inside ``storage_dir``)."""
    rec = repo.delete(inspection_id)
    if rec is None:
        return False
    folder = Path(rec.image_path).parent.resolve()
    root = Path(storage_dir).resolve()
    if root in folder.parents:
        shutil.rmtree(folder, ignore_errors=True)
    return True
