import random

import cv2
import numpy as np
import pytest

from src.data.voc import Box
from src.ml.hog_svm import HogParams, SavedClassifier, build_model, hog_features
from src.ml.patches import (
    BACKGROUND,
    PatchSpec,
    background_specs,
    extract,
    overlaps,
    positive_specs,
    square_around,
)

CLASSES = ["D00", "D10", "D20", "D40"]


def test_square_around_uses_longest_side_with_context():
    x1, y1, side = square_around(Box("D00", 100, 50, 120, 250), context=1.1)
    assert side == 220
    assert (x1 + side / 2, y1 + side / 2) == pytest.approx((110, 150), abs=1)


def test_positive_specs_skip_excluded_classes():
    boxes = [Box("D00", 0, 0, 10, 40), Box("D44", 0, 0, 30, 30), Box("D40", 5, 5, 25, 25)]
    labels = [s.label for s in positive_specs(boxes, CLASSES)]
    assert labels == ["D00", "D40"]


def test_background_never_overlaps_any_box_and_stays_on_road():
    rng = random.Random(0)
    boxes = [Box("D44", 0, 400, 300, 600), Box("D40", 400, 500, 500, 560)]
    specs = background_specs(boxes, 720, 720, n=20, rng=rng, road_top=0.5)
    assert specs and all(s.label == BACKGROUND for s in specs)
    for s in specs:
        assert s.y1 >= 360 and s.y1 + s.side <= 720 and s.x1 + s.side <= 720
        assert not any(overlaps(s.x1, s.y1, s.x1 + s.side, s.y1 + s.side, b) for b in boxes)


def test_background_returns_fewer_when_road_is_covered():
    boxes = [Box("D20", 0, 300, 720, 720)]
    assert background_specs(boxes, 720, 720, n=5, rng=random.Random(1)) == []


def test_extract_pads_outside_image():
    img = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    patch = extract(img, PatchSpec("D00", -20, 80, 50), size=32)
    assert patch.shape == (32, 32, 3)


def test_hog_feature_shape_and_validation():
    params = HogParams()
    patches = [np.zeros((64, 64, 3), np.uint8), np.full((64, 64), 128, np.uint8)]
    feats = hog_features(patches, params)
    assert feats.shape == (2, params.n_features) == (2, 1764)
    with pytest.raises(ValueError):
        hog_features([np.zeros((32, 32), np.uint8)])


def _synthetic(n, rng):
    """Vertical lines → D00, horizontal lines → D10, plain noise → background."""
    patches, labels = [], []
    for i in range(n):
        p = (rng.random((64, 64)) * 40 + 100).astype(np.uint8)
        kind = i % 3
        if kind == 0:
            cv2.line(p, (32 + rng.integers(-8, 8), 0), (32, 63), 20, 3)
            labels.append("D00")
        elif kind == 1:
            cv2.line(p, (0, 32 + rng.integers(-8, 8)), (63, 32), 20, 3)
            labels.append("D10")
        else:
            labels.append(BACKGROUND)
        patches.append(p)
    return patches, labels


def test_svm_learns_orientation_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    xtr, ytr = _synthetic(150, rng)
    xte, yte = _synthetic(60, rng)
    model = build_model(C=0.1).fit(hog_features(xtr), ytr)
    clf = SavedClassifier(model, [BACKGROUND, "D00", "D10"], HogParams(), {"note": "test"})
    acc = np.mean(np.array(clf.predict(xte)) == np.array(yte))
    assert acc > 0.9
    clf.save(tmp_path / "m")
    loaded = SavedClassifier.load(tmp_path / "m")
    assert loaded.predict(xte) == clf.predict(xte)
    assert loaded.meta == {"note": "test"}
    assert loaded.decision_scores(xte[:2]).shape == (2, 3)


def test_load_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        SavedClassifier.load(tmp_path / "nothing")
