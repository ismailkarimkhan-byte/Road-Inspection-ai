"""Inference-time enhancements: image preprocessing (DIP) and tiled ("zoom-in") detection.

* ``preprocess``: optional CLAHE contrast enhancement before detection
  (re-uses the laboratory's operation, so the DIP module feeds the detector).
* ``tile_grid``: overlapping tiles so thin cracks keep more pixels when a large
  photo would otherwise be shrunk to the model's 512-px input.
* ``predict_enhanced``: full-image pass + tile passes, boxes mapped back to the
  full image and merged by per-class non-maximum suppression.

Whether any of this helps is decided by a controlled experiment on the
validation split (scripts/enhancement_experiment.py), not by appearance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.processing.operations import clahe

PREPROCESS_MODES = ("none", "clahe")


@dataclass(frozen=True)
class EnhanceSettings:
    preprocess: str = "none"     # "none" | "clahe"
    tiled: bool = False
    imgsz: int = 512
    overlap: float = 0.25        # fraction of tile size shared by neighbouring tiles
    merge_iou: float = 0.5       # per-class NMS IoU when merging full-image and tile boxes

    def validate(self) -> None:
        if self.preprocess not in PREPROCESS_MODES:
            raise ValueError(f"preprocess must be one of {PREPROCESS_MODES}")
        if not 0 <= self.overlap < 0.9:
            raise ValueError("overlap must be in [0, 0.9)")
        if self.imgsz % 32:
            raise ValueError("imgsz must be a multiple of 32")


def preprocess(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return image
    if mode == "clahe":
        return clahe(image, clip_limit=2.0, tile_grid=8)
    raise ValueError(f"Unknown preprocess mode {mode!r}")


def tile_size_for(width: int, height: int, imgsz: int) -> int:
    """Tile side: ~60 % of the short side, between 0.6× and 2× the model input size.

    Small dataset images (≈720 px) get ≈430-px tiles (a 1.2× zoom in); large phone
    photos (≈3,000 px) get 2×imgsz tiles (shrunk only 2×, instead of 6–8× for the whole photo).
    """
    return int(round(min(max(min(width, height) * 0.6, imgsz * 0.6), imgsz * 2)))


def tile_grid(width: int, height: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles (x1, y1, x2, y2) covering the whole image; edge tiles are shifted inwards."""
    if tile >= width and tile >= height:
        return [(0, 0, width, height)]
    step = max(1, int(tile * (1 - overlap)))

    def starts(length: int) -> list[int]:
        if tile >= length:
            return [0]
        s = list(range(0, length - tile + 1, step))
        if s[-1] != length - tile:
            s.append(length - tile)
        return s

    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in starts(height) for x in starts(width)]


def merge_boxes(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float,
                max_det: int = 300) -> np.ndarray:
    """Per-class NMS over boxes from several passes; returns kept indices (highest score first)."""
    import torch
    from torchvision.ops import batched_nms

    if len(boxes) == 0:
        return np.zeros(0, int)
    keep = batched_nms(torch.as_tensor(boxes, dtype=torch.float32), torch.as_tensor(scores, dtype=torch.float32),
                       torch.as_tensor(classes, dtype=torch.int64), iou)
    return keep[:max_det].cpu().numpy()


def _raw_predict(model, image: np.ndarray, imgsz: int, conf: float, iou: float, device: str):
    r = model.predict(image, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False, max_det=300)[0]
    b = r.boxes
    return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)


def predict_enhanced(model, image_bgr: np.ndarray, settings: EnhanceSettings, conf: float, iou: float,
                     device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (boxes xyxy, scores, classes) in full-image pixel coordinates."""
    settings.validate()
    img = preprocess(image_bgr, settings.preprocess)
    boxes, scores, classes = _raw_predict(model, img, settings.imgsz, conf, iou, device)
    if not settings.tiled:
        return boxes, scores, classes
    h, w = img.shape[:2]
    all_b, all_s, all_c = [boxes], [scores], [classes]
    tile = tile_size_for(w, h, settings.imgsz)
    for x1, y1, x2, y2 in tile_grid(w, h, tile, settings.overlap):
        if (x1, y1, x2, y2) == (0, 0, w, h):
            continue
        b, s, c = _raw_predict(model, img[y1:y2, x1:x2], settings.imgsz, conf, iou, device)
        if len(b):
            all_b.append(b + np.array([x1, y1, x1, y1], dtype=b.dtype))
            all_s.append(s)
            all_c.append(c)
    boxes, scores, classes = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c)
    keep = merge_boxes(boxes, scores, classes, settings.merge_iou)
    return boxes[keep], scores[keep], classes[keep]
