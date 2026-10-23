"""Describe the raw RDD2022 annotations of one or more countries (read-only).

Usage:
    .venv\\Scripts\\python.exe scripts\\inspect_annotations.py India
Writes outputs/dataset_inspection/<countries>.json and prints a summary.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.data.voc import VocParseError, parse_voc  # noqa: E402


def pct(values: list[float]) -> dict:
    if not values:
        return {}
    a = np.asarray(values)
    return {k: round(float(np.percentile(a, q)), 4) for k, q in
            (("min", 0), ("p5", 5), ("p25", 25), ("median", 50), ("p75", 75), ("p95", 95), ("max", 100))}


def main() -> int:
    countries = sys.argv[1:] or ["India"]
    cfg = load_config()
    root = cfg.path("data_raw") / "RDD2022" / "extracted"

    labels = Counter()
    images_with_label = Counter()
    boxes_per_image = []
    rel_area = defaultdict(list)
    rel_w, rel_h = defaultdict(list), defaultdict(list)
    image_sizes = Counter()
    xml_sizes = Counter()
    size_mismatch, out_of_bounds, degenerate, parse_errors, empty = 0, 0, 0, [], 0
    extra_tags = Counter()

    for country in countries:
        xml_dir = root / country / "train" / "annotations" / "xmls"
        img_dir = root / country / "train" / "images"
        for xml in sorted(xml_dir.glob("*.xml")):
            try:
                ann = parse_voc(xml)
            except VocParseError as exc:
                parse_errors.append(str(exc))
                continue
            img_path = img_dir / (xml.stem + ".jpg")
            with Image.open(img_path) as im:
                w, h = im.size
            image_sizes[f"{w}x{h}"] += 1
            xml_sizes[f"{ann.width}x{ann.height}"] += 1
            if (ann.width, ann.height) != (w, h):
                size_mismatch += 1
            boxes_per_image.append(len(ann.boxes))
            if not ann.boxes:
                empty += 1
            for name in {b.label for b in ann.boxes}:
                images_with_label[name] += 1
            for b in ann.boxes:
                labels[b.label] += 1
                if b.xmin < 0 or b.ymin < 0 or b.xmax > w or b.ymax > h:
                    out_of_bounds += 1
                if b.width <= 0 or b.height <= 0:
                    degenerate += 1
                    continue
                rel_area[b.label].append(b.width * b.height / (w * h))
                rel_w[b.label].append(b.width / w)
                rel_h[b.label].append(b.height / h)
            # Detect any non-standard per-object tags (e.g. attributes) worth knowing about.
            import xml.etree.ElementTree as ET
            for obj in ET.parse(xml).getroot().iter("object"):
                for child in obj:
                    if child.tag not in ("name", "bndbox", "pose", "truncated", "difficult", "occluded"):
                        extra_tags[child.tag] += 1

    report = {
        "countries": countries,
        "annotated_images": len(boxes_per_image),
        "images_without_any_box": empty,
        "boxes_total": sum(labels.values()),
        "boxes_per_label": dict(labels.most_common()),
        "images_containing_label": dict(images_with_label.most_common()),
        "boxes_per_image": pct(boxes_per_image) | {"mean": round(float(np.mean(boxes_per_image)), 3)},
        "relative_box_area_per_label": {k: pct(v) for k, v in rel_area.items()},
        "relative_box_width_per_label": {k: pct(v) for k, v in rel_w.items()},
        "relative_box_height_per_label": {k: pct(v) for k, v in rel_h.items()},
        "image_sizes": dict(image_sizes.most_common()),
        "xml_declared_sizes": dict(xml_sizes.most_common(5)),
        "xml_size_mismatches": size_mismatch,
        "boxes_out_of_bounds": out_of_bounds,
        "boxes_degenerate": degenerate,
        "unexpected_object_tags": dict(extra_tags),
        "parse_errors": {"count": len(parse_errors), "examples": parse_errors[:5]},
    }
    out = cfg.path("outputs") / "dataset_inspection" / f"{'_'.join(countries)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
