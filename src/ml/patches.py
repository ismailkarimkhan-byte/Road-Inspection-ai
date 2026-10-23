"""Turn object-detection annotations into image-level patches for classification.

A detection label says "this rectangle contains damage of class X". A
classifier needs one label per image patch, so we derive patches with explicit
rules (see docs/methodology_classical_ml.md):

* Positive: a square crop centred on each kept box. The side is the box's
  longest side times ``context`` (default 1.1), so crack orientation is not
  distorted. Areas outside the image are filled by edge reflection.
* Background: random squares in the road region (lower part of the image)
  that do not overlap *any* annotated box, including labels we excluded from
  training. These are "no annotated damage", not "certainly no damage",
  because annotators may have missed some damage.
* Ambiguous: a candidate background square that touches any box is discarded,
  never relabelled.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

from src.data.voc import Box

BACKGROUND = "background"


@dataclass(frozen=True)
class PatchSpec:
    label: str
    x1: int
    y1: int
    side: int  # square patch; may extend outside the image (reflect-padded)


def square_around(box: Box, context: float = 1.1, min_side: int = 16) -> tuple[int, int, int]:
    """Square (x1, y1, side) centred on ``box`` with side = longest box side × context."""
    side = max(min_side, int(round(max(box.width, box.height) * context)))
    cx, cy = (box.xmin + box.xmax) / 2, (box.ymin + box.ymax) / 2
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


def overlaps(x1: float, y1: float, x2: float, y2: float, box: Box) -> bool:
    return x1 < box.xmax and box.xmin < x2 and y1 < box.ymax and box.ymin < y2


def positive_specs(boxes: list[Box], classes: list[str], context: float = 1.1) -> list[PatchSpec]:
    out = []
    for b in boxes:
        if b.label in classes and b.width > 0 and b.height > 0:
            x1, y1, side = square_around(b, context)
            out.append(PatchSpec(b.label, x1, y1, side))
    return out


def background_specs(
    boxes: list[Box],
    width: int,
    height: int,
    n: int,
    rng: random.Random,
    road_top: float = 0.5,
    side_range: tuple[float, float] = (0.08, 0.25),
    max_tries: int = 200,
) -> list[PatchSpec]:
    """Sample up to ``n`` background squares fully inside the road region.

    ``boxes`` must contain **all** annotated boxes (including excluded labels).
    """
    out: list[PatchSpec] = []
    top = int(road_top * height)
    for _ in range(max_tries):
        if len(out) >= n:
            break
        side = int(rng.uniform(*side_range) * width)
        if side < 16 or side > min(width, height - top):
            continue
        x1 = rng.randint(0, width - side)
        y1 = rng.randint(top, height - side)
        if any(overlaps(x1, y1, x1 + side, y1 + side, b) for b in boxes):
            continue  # ambiguous → discard
        if any(overlaps(x1, y1, x1 + side, y1 + side,
                        Box("", p.x1, p.y1, p.x1 + p.side, p.y1 + p.side)) for p in out):
            continue  # keep background patches distinct
        out.append(PatchSpec(BACKGROUND, x1, y1, side))
    return out


def extract(image: np.ndarray, spec: PatchSpec, size: int = 64) -> np.ndarray:
    """Crop ``spec`` from ``image`` (reflect-padding outside areas) and resize to size×size."""
    h, w = image.shape[:2]
    pad = max(0, -spec.x1, -spec.y1, spec.x1 + spec.side - w, spec.y1 + spec.side - h)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    x1, y1 = spec.x1 + pad, spec.y1 + pad
    crop = image[y1:y1 + spec.side, x1:x1 + spec.side]
    interp = cv2.INTER_AREA if spec.side > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)
