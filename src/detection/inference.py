"""Road-damage detection inference: model loading, output parsing, counting, drawing.

The YOLO model is loaded lazily and only when weights exist. Everything that
does not need the real model (parsing, filtering, counting, drawing) works on
plain ``Detection`` records so it can be unit-tested with fakes.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.detection.device import select_device

CLASS_COLORS_BGR = {"D00": (0, 200, 255), "D10": (255, 120, 0), "D20": (0, 0, 230), "D40": (200, 0, 200)}


@dataclass(frozen=True)
class Detection:
    class_code: str
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True)
class ModelInfo:
    path: str
    version: str          # "<file stem>-<first 12 hex of SHA-256>"
    sha256: str
    modified: str
    device: str
    device_reason: str


@dataclass
class InferenceResult:
    detections: list[Detection]
    model: ModelInfo
    confidence_threshold: float
    iou_threshold: float
    inference_ms: float
    image_size: tuple[int, int]  # (width, height)

    def counts(self) -> dict[str, int]:
        return count_by_class(self.detections)


class ModelNotAvailableError(RuntimeError):
    """Raised when detector weights are missing or cannot be loaded."""


class Detector(Protocol):
    info: ModelInfo

    def predict(self, image_bgr: np.ndarray, conf: float, iou: float) -> InferenceResult: ...


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_info(path: Path, device: str, reason: str) -> ModelInfo:
    digest = file_sha256(path)
    return ModelInfo(
        path=str(path), version=f"{path.stem}-{digest[:12]}", sha256=digest,
        modified=datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        device=device, device_reason=reason,
    )


def validate_threshold(value: float, name: str = "confidence threshold") -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


def parse_boxes(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray,
                names: dict[int, str], class_names: dict[str, str]) -> list[Detection]:
    """Convert raw arrays (n×4, n, n) into ``Detection`` records, highest confidence first."""
    xyxy, conf, cls = np.asarray(xyxy, float).reshape(-1, 4), np.asarray(conf, float).ravel(), \
        np.asarray(cls, int).ravel()
    if not (len(xyxy) == len(conf) == len(cls)):
        raise ValueError("Mismatched detection array lengths")
    dets = []
    for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
        if k not in names:
            raise ValueError(f"Model returned unknown class index {k}")
        code = names[k]
        dets.append(Detection(code, class_names.get(code, code), float(c),
                              float(x1), float(y1), float(x2), float(y2)))
    return sorted(dets, key=lambda d: d.confidence, reverse=True)


def filter_by_confidence(dets: list[Detection], threshold: float) -> list[Detection]:
    threshold = validate_threshold(threshold)
    return [d for d in dets if d.confidence >= threshold]


def count_by_class(dets: list[Detection], codes: list[str] | None = None) -> dict[str, int]:
    c = Counter(d.class_code for d in dets)
    keys = codes if codes is not None else sorted(c)
    return {k: c.get(k, 0) for k in keys}


def draw_detections(image_bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
    """Return a copy of the image with labelled boxes; the input is not modified."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    thickness = max(2, round(min(h, w) / 300))
    scale = max(0.5, min(h, w) / 1200)
    for d in dets:
        color = CLASS_COLORS_BGR.get(d.class_code, (0, 255, 0))
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, color, thickness)
        label = f"{d.class_code} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thickness - 1))
        y_top = max(0, p1[1] - th - base - 4)
        cv2.rectangle(out, (p1[0], y_top), (p1[0] + tw + 6, y_top + th + base + 4), color, -1)
        cv2.putText(out, label, (p1[0] + 3, y_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)
    return out


def shrink_large_image(image_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float]:
    """Area-average photos more than twice the model input size down to it; return (image, scale).

    Ultralytics resizes with bilinear interpolation, which samples only a few source pixels. Shrinking a 4,080-px
    phone photo 6× that way skips most pixels and can erase thin cracks. Dataset images (at most 720 px) are never
    changed by this, so validation and test results are unaffected.
    """
    h, w = image_bgr.shape[:2]
    if max(h, w) <= 2 * imgsz:
        return image_bgr, 1.0
    scale = imgsz / max(h, w)
    return cv2.resize(image_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA), scale


class YoloDetector:
    """Ultralytics YOLO wrapper with CPU fallback. Raises ``ModelNotAvailableError`` if weights are missing."""

    def __init__(self, weights: Path, class_names: dict[str, str], imgsz: int = 512,
                 device_preference: str = "auto"):
        weights = Path(weights)
        if not weights.is_file():
            raise ModelNotAvailableError(
                f"Detector weights not found at {weights}. Train the model "
                "(scripts/train_detector.py) or set detection.weights in config/default.yaml.")
        dev = select_device(device_preference)
        try:
            from ultralytics import YOLO
            self._model = YOLO(str(weights))
        except Exception as exc:  # corrupt or incompatible file
            raise ModelNotAvailableError(f"Could not load detector weights {weights}: {exc}") from exc
        self._device = dev.device
        self.imgsz = imgsz
        self.class_names = class_names
        self.info = model_info(weights, dev.device, dev.reason)

    def warmup(self) -> float:
        """Run one throw-away prediction so the first real image is not charged with start-up cost.

        Measured 2026-10-25: first call 1.5 s (GPU) / 10 s (CPU, busy) vs ~0.14–0.29 s afterwards.
        Returns the warm-up time in ms.
        """
        t0 = time.perf_counter()
        self._model.predict(np.zeros((self.imgsz, self.imgsz, 3), np.uint8), imgsz=self.imgsz,
                            device=self._device, verbose=False)
        return round((time.perf_counter() - t0) * 1000, 1)

    def predict(self, image_bgr: np.ndarray, conf: float, iou: float) -> InferenceResult:
        conf, iou = validate_threshold(conf), validate_threshold(iou, "IoU threshold")
        t0 = time.perf_counter()
        model_input, scale = shrink_large_image(image_bgr, self.imgsz)
        r = self._model.predict(model_input, conf=conf, iou=iou, imgsz=self.imgsz,
                                device=self._device, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        b = r.boxes
        dets = parse_boxes(b.xyxy.cpu().numpy() / scale, b.conf.cpu().numpy(), b.cls.cpu().numpy(),
                           r.names, self.class_names)  # boxes in original-image pixels
        h, w = image_bgr.shape[:2]
        return InferenceResult(filter_by_confidence(dets, conf), self.info, conf, iou, round(ms, 1), (w, h))


def detection_to_dict(d: Detection) -> dict:
    return asdict(d)
