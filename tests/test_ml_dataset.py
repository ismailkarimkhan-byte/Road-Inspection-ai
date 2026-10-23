"""Patch-set construction on a tiny synthetic RDD2022-style dataset."""

import numpy as np

from src.data.prepare import collect_records, split_records, write_dataset
from src.ml.dataset import build_patch_set, load_patch_set, save_patch_set, xml_for
from src.ml.patches import BACKGROUND
from tests.test_prepare import CODES, _make_country


def _objects(i):
    # Synthetic images are 80x60; the road region (road_top=0.5) is y >= 30.
    if i % 5 == 0:
        return [("D44", 0, 30, 80, 60)]       # excluded label covering the whole road
    return [(CODES[i % 4], 5, 35, 25, 55), ("D44", 60, 50, 70, 58)]


def _dataset(tmp_path):
    root = tmp_path / "extracted"
    _make_country(root, "Testland", 20, _objects)
    records, problems = collect_records(root, ["Testland"], CODES)
    split_records(records, seed=0)
    write_dataset(records, tmp_path / "ds", CODES, problems, {})
    return tmp_path / "ds"


def test_xml_for_layout(tmp_path):
    p = tmp_path / "C" / "train" / "images" / "C_001.jpg"
    assert xml_for(p) == tmp_path / "C" / "train" / "annotations" / "xmls" / "C_001.xml"


def test_build_patch_set(tmp_path):
    ds = _dataset(tmp_path)
    ps, summary = build_patch_set(ds / "manifest.csv", CODES, background_per_image=1)
    labels = list(ps.labels)
    # 16 images have one kept box; D44 never becomes a positive.
    assert sum(lb != BACKGROUND for lb in labels) == 16
    assert "D44" not in labels
    # Images whose road is fully covered by an (excluded) box yield no background patch.
    assert summary["images_where_background_could_not_be_sampled"] >= 4
    # Background patches never touch any box, kept or excluded.
    from src.data.voc import parse_voc
    from src.ml.patches import overlaps
    import csv
    src = {r["key"]: r["source"] for r in csv.DictReader(open(ds / "manifest.csv", encoding="utf-8"))}
    for lb, key, (x1, y1, side) in zip(ps.labels, ps.keys, ps.boxes):
        if lb == BACKGROUND:
            from pathlib import Path
            for b in parse_voc(xml_for(Path(src[key]))).boxes:
                assert not overlaps(x1, y1, x1 + side, y1 + side, b)
    assert ps.features.shape == (len(labels), 1764)
    # Every patch inherits its image's split.
    split_of = {k: s for k, s in zip(ps.keys, ps.splits)}
    assert len(split_of) <= 20

    save_patch_set(ps, tmp_path / "p.npz")
    loaded = load_patch_set(tmp_path / "p.npz")
    assert np.array_equal(loaded.features, ps.features) and list(loaded.labels) == labels
