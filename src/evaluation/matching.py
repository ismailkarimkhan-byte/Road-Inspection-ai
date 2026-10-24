"""Match predicted boxes to ground-truth boxes at an operating threshold (error analysis).

mAP is computed by Ultralytics over all thresholds. This module answers a
different, practical question: at the confidence threshold the app uses, which
predictions are correct (TP), which are false alarms (FP), and which damage is
missed (FN)? A prediction with the right location but the wrong class is
recorded as a class confusion, and counted as both an FP and an FN.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Box:
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0


def iou(a: Box, b: Box) -> float:
    ix1, iy1, ix2, iy2 = max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def yolo_to_boxes(label_text: str, width: int, height: int) -> list[Box]:
    """Parse YOLO 'cls cx cy w h' (normalised) lines into pixel boxes."""
    out = []
    for line in label_text.splitlines():
        if not line.strip():
            continue
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        out.append(Box(int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


@dataclass
class ImageMatch:
    tp: list[tuple[Box, Box]] = field(default_factory=list)          # (pred, gt)
    fp: list[Box] = field(default_factory=list)                       # predictions with no same-class match
    fn: list[Box] = field(default_factory=list)                       # ground truth with no same-class match
    confusions: list[tuple[Box, Box]] = field(default_factory=list)   # (pred, gt) located but wrong class


def match_image(preds: list[Box], gts: list[Box], iou_thr: float = 0.5) -> ImageMatch:
    """Greedy matching: highest-confidence predictions first, each GT used at most once."""
    m = ImageMatch()
    used: set[int] = set()
    for p in sorted(preds, key=lambda b: b.conf, reverse=True):
        best, best_iou = None, iou_thr
        for j, g in enumerate(gts):
            if j in used or g.cls != p.cls:
                continue
            v = iou(p, g)
            if v >= best_iou:
                best, best_iou = j, v
        if best is None:
            m.fp.append(p)
        else:
            used.add(best)
            m.tp.append((p, gts[best]))
    m.fn = [g for j, g in enumerate(gts) if j not in used]
    # Among the leftovers, a well-placed box with the wrong class is a confusion.
    left_gt = list(m.fn)
    for p in m.fp:
        cand = [(iou(p, g), k) for k, g in enumerate(left_gt) if g is not None and g.cls != p.cls]
        if cand:
            v, k = max(cand)
            if v >= iou_thr:
                m.confusions.append((p, left_gt[k]))
                left_gt[k] = None  # type: ignore[call-overload]
    return m


@dataclass
class MatchSummary:
    tp: Counter = field(default_factory=Counter)
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    confusions: Counter = field(default_factory=Counter)  # (gt_cls, pred_cls)

    def add(self, m: ImageMatch) -> None:
        self.tp.update(p.cls for p, _ in m.tp)
        self.fp.update(p.cls for p in m.fp)
        self.fn.update(g.cls for g in m.fn)
        self.confusions.update((g.cls, p.cls) for p, g in m.confusions)

    def per_class(self, names: dict[int, str]) -> dict[str, dict]:
        out = {}
        for k, name in names.items():
            tp, fp, fn = self.tp[k], self.fp[k], self.fn[k]
            p = tp / (tp + fp) if tp + fp else float("nan")
            r = tp / (tp + fn) if tp + fn else float("nan")
            f1 = 2 * p * r / (p + r) if tp and (p + r) else (0.0 if tp + fp + fn else float("nan"))
            out[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": _r(p), "recall": _r(r), "f1": _r(f1)}
        return out


def _r(x: float) -> float | None:
    return None if np.isnan(x) else round(float(x), 4)
