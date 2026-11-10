"""Labels for the student's local photos: YOLO text files in upright (EXIF-corrected) image coordinates.

A label file that exists means the photo has been reviewed; an empty file means "no damage".
"""

from __future__ import annotations

from pathlib import Path

from src.evaluation.matching import Box, yolo_to_boxes

MIN_BOX_PX = 8  # boxes smaller than this (in original pixels) are treated as accidental clicks


def box_to_yolo_line(box: Box, width: int, height: int) -> str | None:
    """Pixel box → 'cls cx cy w h' (normalised, clipped to the image); None if too small after clipping."""
    x1, x2 = sorted((min(max(box.x1, 0), width), min(max(box.x2, 0), width)))
    y1, y2 = sorted((min(max(box.y1, 0), height), min(max(box.y2, 0), height)))
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return None
    return (f"{box.cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")


def save_labels(path: Path, boxes: list[Box], width: int, height: int) -> int:
    """Write boxes as a YOLO label file (empty file = reviewed, no damage). Returns the number written."""
    lines = [line for b in boxes if (line := box_to_yolo_line(b, width, height))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def load_labels(path: Path, width: int, height: int) -> list[Box] | None:
    """Boxes from a label file, or None if the photo has not been reviewed yet."""
    return yolo_to_boxes(path.read_text(encoding="utf-8"), width, height) if path.is_file() else None
