"""Turn extracted RDD2022 country folders into a YOLO dataset with leakage-aware splits.

Input layout (per country, as released):
    <extracted>/<Country>/train/images/*.jpg
    <extracted>/<Country>/train/annotations/xmls/*.xml

Output layout:
    <out>/images/{train,val,test}/*.jpg
    <out>/labels/{train,val,test}/*.txt
    <out>/data.yaml        (absolute paths, for Ultralytics)
    <out>/manifest.csv     (one row per image: split, group, size, per-class counts)
    <out>/summary.json     (counts per split/class, every exclusion and anomaly)

Raw files are only read, never modified.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image

import numpy as np

from src.data.splits import (
    assign_splits,
    dhash_file,
    group_near_duplicates,
    hash_to_hex,
    leakage_report,
)
from src.data.voc import ConversionStats, VocParseError, parse_voc, to_yolo_lines

SPLITS = ("train", "val", "test")


@dataclass
class ImageRecord:
    key: str            # unique id, e.g. "India_000123"
    country: str
    image_path: Path
    width: int
    height: int
    xml_size_matches: bool
    labels: list[str]
    stats: ConversionStats
    dhash: np.ndarray | None = None
    group: int = -1
    split: str = ""


def collect_records(
    extracted_root: Path, countries: list[str], class_codes: list[str]
) -> tuple[list[ImageRecord], dict]:
    """Parse every annotated image of the requested countries."""
    class_to_index = {c: i for i, c in enumerate(class_codes)}
    records: list[ImageRecord] = []
    problems: dict[str, list[str]] = {
        "xml_without_image": [], "image_without_xml": [], "unparseable": [], "unreadable_image": []
    }
    for country in countries:
        base = extracted_root / country / "train"
        img_dir, xml_dir = base / "images", base / "annotations" / "xmls"
        if not img_dir.is_dir() or not xml_dir.is_dir():
            raise FileNotFoundError(f"Expected {img_dir} and {xml_dir}")
        xmls = {p.stem: p for p in sorted(xml_dir.glob("*.xml"))}
        imgs = {p.stem: p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
        problems["image_without_xml"] += [str(imgs[s]) for s in sorted(imgs.keys() - xmls.keys())]
        problems["xml_without_image"] += [str(xmls[s]) for s in sorted(xmls.keys() - imgs.keys())]

        for stem in sorted(xmls.keys() & imgs.keys()):
            try:
                ann = parse_voc(xmls[stem])
            except VocParseError as exc:
                problems["unparseable"].append(str(exc))
                continue
            try:
                with Image.open(imgs[stem]) as im:
                    width, height = im.size  # real size, not the XML's claim
            except Exception as exc:  # corrupt or unsupported image
                problems["unreadable_image"].append(f"{imgs[stem]}: {exc}")
                continue
            lines, stats = to_yolo_lines(ann, class_to_index, image_size=(width, height))
            records.append(ImageRecord(
                key=stem if stem.startswith(f"{country}_") else f"{country}_{stem}",
                country=country, image_path=imgs[stem],
                width=width, height=height,
                xml_size_matches=(ann.width, ann.height) == (width, height),
                labels=lines, stats=stats,
            ))
    return records, problems


def split_records(records: list[ImageRecord], ratios=(0.7, 0.15, 0.15), seed=42,
                  max_distance=50) -> dict:
    """Hash images, group near-duplicates, assign splits in place; return the leakage report."""
    for r in records:
        r.dhash = dhash_file(r.image_path)
    hashes = np.stack([r.dhash for r in records])
    groups = group_near_duplicates(hashes, max_distance=max_distance)
    splits = assign_splits([r.key for r in records], groups, ratios=ratios, seed=seed)
    for r, g, s in zip(records, groups, splits):
        r.group, r.split = g, s
    return leakage_report(hashes, splits)


def write_dataset(records: list[ImageRecord], out: Path, class_codes: list[str], problems: dict,
                  settings: dict) -> dict:
    """Copy images, write YOLO labels, data.yaml, manifest.csv and summary.json."""
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new output folder or remove it deliberately")
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    for r in records:
        shutil.copy2(r.image_path, out / "images" / r.split / f"{r.key}{r.image_path.suffix.lower()}")
        (out / "labels" / r.split / f"{r.key}.txt").write_text(
            "\n".join(r.labels) + ("\n" if r.labels else ""), encoding="utf-8")

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {i: c for i, c in enumerate(class_codes)},
    }, sort_keys=False), encoding="utf-8")

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "country", "split", "group", "width", "height", "xml_size_matches",
                    "dhash", *class_codes, "source"])
        for r in records:
            w.writerow([r.key, r.country, r.split, r.group, r.width, r.height, r.xml_size_matches,
                        hash_to_hex(r.dhash), *[r.stats.kept[c] for c in class_codes], str(r.image_path)])

    summary = summarise(records, class_codes, problems, settings)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarise(records: list[ImageRecord], class_codes: list[str], problems: dict, settings: dict) -> dict:
    total = ConversionStats()
    per_split: dict[str, dict] = {}
    for s in SPLITS:
        subset = [r for r in records if r.split == s]
        st = ConversionStats()
        for r in subset:
            st.merge(r.stats)
        per_split[s] = {
            "images": len(subset),
            "images_without_boxes": st.images_without_boxes,
            "instances": {c: st.kept[c] for c in class_codes},
            "groups": len({r.group for r in subset}),
        }
        total.merge(st)
    group_sizes = Counter(r.group for r in records)
    return {
        "settings": settings,
        "images": len(records),
        "instances_kept": {c: total.kept[c] for c in class_codes},
        "excluded_by_class": dict(total.excluded_class),
        "boxes_clipped_to_image": total.clipped,
        "boxes_dropped_degenerate": total.degenerate,
        "images_without_boxes": total.images_without_boxes,
        "xml_size_mismatches": sum(not r.xml_size_matches for r in records),
        "near_duplicate_groups": {
            "groups": len(group_sizes),
            "images_in_multi_image_groups": sum(n for n in group_sizes.values() if n > 1),
            "largest_group": max(group_sizes.values(), default=0),
        },
        "splits": per_split,
        "problems": {k: {"count": len(v), "examples": v[:10]} for k, v in problems.items()},
    }
