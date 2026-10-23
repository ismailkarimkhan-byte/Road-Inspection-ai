"""End-to-end test of dataset preparation on a tiny synthetic RDD2022-style folder."""

import csv
import json

import cv2
import numpy as np
import pytest
import yaml

from src.data.prepare import collect_records, split_records, write_dataset

CODES = ["D00", "D10", "D20", "D40"]


def _make_country(root, country, n, objects_for):
    img_dir = root / country / "train" / "images"
    xml_dir = root / country / "train" / "annotations" / "xmls"
    img_dir.mkdir(parents=True)
    xml_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        img = (rng.random((60, 80, 3)) * 255).astype(np.uint8)  # distinct random images
        cv2.imwrite(str(img_dir / f"{country}_{i:03d}.jpg"), img)
        objs = "".join(
            f"<object><name>{c}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
            f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
            for c, x1, y1, x2, y2 in objects_for(i)
        )
        (xml_dir / f"{country}_{i:03d}.xml").write_text(
            f"<annotation><filename>{country}_{i:03d}.jpg</filename><size><width>80</width>"
            f"<height>60</height><depth>3</depth></size>{objs}</annotation>", encoding="utf-8")
    return img_dir, xml_dir


def _objects(i):
    if i % 10 == 0:
        return []                                     # background image
    if i % 10 == 1:
        return [("Repair", 0, 0, 20, 20)]             # class outside our four
    return [(CODES[i % 4], 5, 5, 40, 30)]


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "extracted"
    img_dir, xml_dir = _make_country(root, "Testland", 40, _objects)
    (img_dir / "orphan.jpg").write_bytes((img_dir / "Testland_002.jpg").read_bytes())
    (xml_dir / "lonely.xml").write_text("<annotation/>", encoding="utf-8")
    return root


def test_prepare_end_to_end(raw, tmp_path):
    records, problems = collect_records(raw, ["Testland"], CODES)
    assert len(records) == 40
    assert len(problems["image_without_xml"]) == 1
    assert len(problems["xml_without_image"]) == 1

    split_records(records, seed=1)
    out = tmp_path / "out"
    summary = write_dataset(records, out, CODES, problems, {"seed": 1})

    # Counts add up and nothing is lost silently.
    assert sum(s["images"] for s in summary["splits"].values()) == 40
    assert summary["excluded_by_class"] == {"Repair": 4}
    assert summary["images_without_boxes"] == 8   # 4 background + 4 Repair-only
    assert sum(summary["instances_kept"].values()) == 32

    # Files on disk match the manifest.
    rows = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))
    assert len(rows) == 40
    for row in rows:
        assert (out / "images" / row["split"] / f"{row['key']}.jpg").exists()
        assert (out / "labels" / row["split"] / f"{row['key']}.txt").exists()

    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["images"] == 40


def test_label_file_content(raw, tmp_path):
    records, problems = collect_records(raw, ["Testland"], CODES)
    split_records(records)
    write_dataset(records, tmp_path / "out", CODES, problems, {})
    rec = next(r for r in records if r.key == "Testland_002")
    text = (tmp_path / "out" / "labels" / rec.split / "Testland_002.txt").read_text(encoding="utf-8")
    cls, cx, cy, w, h = text.split()
    assert cls == "2"  # 2 % 4 -> D20
    assert float(cx) == pytest.approx(22.5 / 80) and float(w) == pytest.approx(35 / 80)


def test_near_duplicates_stay_in_one_split(tmp_path):
    root = tmp_path / "extracted"
    img_dir, _ = _make_country(root, "Dupes", 30, lambda i: [("D00", 5, 5, 40, 30)])
    base = cv2.imread(str(img_dir / "Dupes_000.jpg"))
    for i in range(1, 6):  # five slightly brightened copies of image 0
        cv2.imwrite(str(img_dir / f"Dupes_{i:03d}.jpg"), cv2.add(base, np.full_like(base, 3 * i)))
    records, _ = collect_records(root, ["Dupes"], CODES)
    report = split_records(records)
    assert "test" in report or "val" in report
    dup_splits = {r.split for r in records if r.key in {f"Dupes_{i:03d}" for i in range(6)}}
    assert len(dup_splits) == 1


def test_refuses_to_overwrite_output(raw, tmp_path):
    records, problems = collect_records(raw, ["Testland"], CODES)
    split_records(records)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        write_dataset(records, tmp_path / "out", CODES, problems, {})


def test_missing_country_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_records(tmp_path, ["Nowhere"], CODES)
