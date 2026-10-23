"""Run a user-chosen sequence of processing operations and build comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.processing.operations import OPERATIONS


@dataclass(frozen=True)
class Step:
    op: str
    params: dict[str, Any]


@dataclass(frozen=True)
class StepResult:
    step: Step
    title: str
    image: np.ndarray


def run_pipeline(image: np.ndarray, steps: list[Step]) -> list[StepResult]:
    """Apply ``steps`` in order; return every intermediate result.

    The input image is never modified. An unknown operation or invalid
    parameter raises ``ValueError`` before any processing happens.
    """
    for s in steps:
        if s.op not in OPERATIONS:
            raise ValueError(f"Unknown operation {s.op!r}")
        OPERATIONS[s.op].validate(s.params)

    results: list[StepResult] = []
    current = image
    for s in steps:
        op = OPERATIONS[s.op]
        current = op.apply(current, **s.params)
        results.append(StepResult(s, op.title, current))
    return results


def to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def side_by_side(images: list[np.ndarray], titles: list[str], height: int = 360) -> np.ndarray:
    """Resize images to one height, label them, and join them horizontally."""
    if not images or len(images) != len(titles):
        raise ValueError("Need the same, non-zero number of images and titles")
    tiles = []
    for img, title in zip(images, titles):
        img = to_bgr(img)
        h, w = img.shape[:2]
        tile = cv2.resize(img, (max(1, round(w * height / h)), height), interpolation=cv2.INTER_AREA)
        bar = np.full((32, tile.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, title[:48], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, tile]))
    return np.hstack(tiles)


def edge_density(binary: np.ndarray) -> float:
    """Fraction of non-zero pixels — a simple, honest descriptive statistic."""
    return float(np.count_nonzero(binary)) / binary.size
