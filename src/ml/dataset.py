"""Build HOG patch datasets from a prepared dataset's manifest (same splits as the detector)."""

from __future__ import annotations

import csv
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.data.voc import parse_voc
from src.ml.hog_svm import HogParams, hog_features
from src.ml.patches import BACKGROUND, background_specs, extract, positive_specs


@dataclass
class PatchSet:
    features: np.ndarray        # n × d float32
    labels: np.ndarray          # n, str
    splits: np.ndarray          # n, str
    keys: np.ndarray            # n, source image key
    boxes: np.ndarray           # n × 3 (x1, y1, side) for error analysis

    def subset(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        m = self.splits == split
        return self.features[m], self.labels[m]


def xml_for(image_path: Path) -> Path:
    """RDD2022 layout: <country>/train/images/X.jpg ↔ <country>/train/annotations/xmls/X.xml"""
    return image_path.parent.parent / "annotations" / "xmls" / (image_path.stem + ".xml")


def build_patch_set(
    manifest_csv: Path,
    classes: list[str],
    hog: HogParams = HogParams(),
    background_per_image: int = 1,
    road_top: float = 0.5,
    context: float = 1.1,
    seed: int = 42,
) -> tuple[PatchSet, dict]:
    """Extract positive and background patches for every image in the manifest."""
    rng = random.Random(seed)
    rows = list(csv.DictReader(open(manifest_csv, encoding="utf-8")))
    patches, labels, splits, keys, boxes = [], [], [], [], []
    counts: Counter = Counter()
    images_without_background = 0
    for row in rows:
        img_path = Path(row["source"])
        ann = parse_voc(xml_for(img_path))
        image = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        specs = positive_specs(ann.boxes, classes, context)
        bg = background_specs(ann.boxes, w, h, background_per_image, rng, road_top=road_top)
        images_without_background += len(bg) < background_per_image
        for s in specs + bg:
            patches.append(extract(image, s, hog.size))
            labels.append(s.label)
            splits.append(row["split"])
            keys.append(row["key"])
            boxes.append((s.x1, s.y1, s.side))
            counts[(row["split"], s.label)] += 1

    ps = PatchSet(hog_features(patches, hog), np.array(labels), np.array(splits),
                  np.array(keys), np.array(boxes, dtype=np.int32))
    summary = {
        "images": len(rows),
        "patches": len(labels),
        "per_split": {sp: {lb: counts[(sp, lb)] for lb in [BACKGROUND, *classes]}
                      for sp in ("train", "val", "test")},
        "images_where_background_could_not_be_sampled": images_without_background,
        "settings": {"background_per_image": background_per_image, "road_top": road_top,
                     "context": context, "seed": seed, "hog": hog.__dict__},
    }
    return ps, summary


def save_patch_set(ps: PatchSet, path: Path) -> None:
    np.savez_compressed(path, features=ps.features, labels=ps.labels, splits=ps.splits,
                        keys=ps.keys, boxes=ps.boxes)


def load_patch_set(path: Path) -> PatchSet:
    d = np.load(path, allow_pickle=False)
    return PatchSet(d["features"], d["labels"], d["splits"], d["keys"], d["boxes"])
