"""Pascal VOC XML parsing and conversion to YOLO label format.

Every annotation that is dropped or modified is recorded in a
``ConversionStats`` object so the decision is visible, never silent.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Box:
    label: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin


@dataclass
class VocAnnotation:
    xml_path: Path
    filename: str
    width: int | None
    height: int | None
    boxes: list[Box] = field(default_factory=list)


class VocParseError(ValueError):
    pass


def _num(node: ET.Element | None, tag: str) -> float | None:
    if node is None:
        return None
    child = node.find(tag)
    if child is None or child.text is None or not child.text.strip():
        return None
    return float(child.text.strip())


def parse_voc(xml_path: str | Path) -> VocAnnotation:
    """Parse one VOC XML file. Image size may be ``None`` if absent or zero."""
    xml_path = Path(xml_path)
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise VocParseError(f"Malformed XML {xml_path}: {exc}") from exc

    filename = (root.findtext("filename") or "").strip() or xml_path.with_suffix(".jpg").name
    size = root.find("size")
    w, h = _num(size, "width"), _num(size, "height")
    width = int(w) if w else None
    height = int(h) if h else None

    boxes = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        coords = [_num(bb, t) for t in ("xmin", "ymin", "xmax", "ymax")]
        if not name or None in coords:
            raise VocParseError(f"Object without name or complete bndbox in {xml_path}")
        boxes.append(Box(name, *coords))  # type: ignore[arg-type]
    return VocAnnotation(xml_path, filename, width, height, boxes)


@dataclass
class ConversionStats:
    images: int = 0
    images_without_boxes: int = 0
    kept: Counter = field(default_factory=Counter)
    excluded_class: Counter = field(default_factory=Counter)
    clipped: int = 0
    degenerate: int = 0

    def merge(self, other: "ConversionStats") -> None:
        self.images += other.images
        self.images_without_boxes += other.images_without_boxes
        self.kept.update(other.kept)
        self.excluded_class.update(other.excluded_class)
        self.clipped += other.clipped
        self.degenerate += other.degenerate


def to_yolo_lines(
    ann: VocAnnotation,
    class_to_index: dict[str, int],
    image_size: tuple[int, int] | None = None,
    min_size_px: float = 1.0,
) -> tuple[list[str], ConversionStats]:
    """Convert an annotation to YOLO lines ``"cls cx cy w h"`` (normalised 0–1).

    * Classes not in ``class_to_index`` are excluded and counted.
    * Boxes extending outside the image are clipped to it and counted.
    * Boxes narrower/shorter than ``min_size_px`` after clipping are dropped and counted.
    ``image_size`` = (width, height) overrides the XML size (use the real image size).
    """
    width, height = image_size if image_size else (ann.width, ann.height)
    if not width or not height:
        raise VocParseError(f"Unknown image size for {ann.xml_path}")

    stats = ConversionStats(images=1)
    lines: list[str] = []
    for b in ann.boxes:
        if b.label not in class_to_index:
            stats.excluded_class[b.label] += 1
            continue
        x1, y1 = max(0.0, b.xmin), max(0.0, b.ymin)
        x2, y2 = min(float(width), b.xmax), min(float(height), b.ymax)
        if (x1, y1, x2, y2) != (b.xmin, b.ymin, b.xmax, b.ymax):
            stats.clipped += 1
        if x2 - x1 < min_size_px or y2 - y1 < min_size_px:
            stats.degenerate += 1
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{class_to_index[b.label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stats.kept[b.label] += 1
    if not lines:
        stats.images_without_boxes = 1
    return lines, stats
