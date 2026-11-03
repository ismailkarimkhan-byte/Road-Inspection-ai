import numpy as np
import pytest

from src.detection.enhance import (
    EnhanceSettings,
    merge_boxes,
    predict_enhanced,
    preprocess,
    tile_grid,
    tile_size_for,
)


def test_tile_size_rules():
    assert tile_size_for(720, 720, 512) == 432          # dataset image: zoom in
    assert tile_size_for(3072, 4080, 512) == 1024       # phone photo: capped at 2 × imgsz
    assert tile_size_for(200, 200, 512) == 307          # tiny image: floor 0.6 × imgsz


@pytest.mark.parametrize("w,h,tile", [(720, 720, 432), (3072, 4080, 1024), (500, 300, 432), (1000, 1000, 1000)])
def test_tiles_cover_the_whole_image_and_stay_inside(w, h, tile):
    covered = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in tile_grid(w, h, tile, 0.25):
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        covered[y1:y2, x1:x2] = True
    assert covered.all()


def test_single_tile_when_image_smaller_than_tile():
    assert tile_grid(400, 300, 512, 0.25) == [(0, 0, 400, 300)]


def test_merge_keeps_best_per_class_and_separate_classes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]], float)
    keep = merge_boxes(boxes, np.array([0.5, 0.9, 0.7]), np.array([0, 0, 1]), iou=0.5)
    assert sorted(keep.tolist()) == [1, 2]   # duplicate class-0 box dropped, class-1 box kept
    assert len(merge_boxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), 0.5)) == 0


def test_preprocess_modes():
    img = (np.random.default_rng(0).random((32, 32, 3)) * 60 + 90).astype(np.uint8)
    assert preprocess(img, "none") is img
    out = preprocess(img, "clahe")
    assert out.shape == img.shape and out.std() > img.std()
    with pytest.raises(ValueError):
        preprocess(img, "sharpen")


def test_invalid_settings():
    with pytest.raises(ValueError):
        EnhanceSettings(preprocess="x").validate()
    with pytest.raises(ValueError):
        EnhanceSettings(imgsz=500).validate()


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        import torch
        self.xyxy, self.conf, self.cls = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4), \
            torch.tensor(conf, dtype=torch.float32), torch.tensor(cls, dtype=torch.float32)


class _FakeModel:
    """Finds one fixed box in whatever image (or tile) it is given."""

    def __init__(self):
        self.calls = []

    def predict(self, image, **kw):
        self.calls.append(image.shape[:2])
        return [type("R", (), {"boxes": _FakeBoxes([[10, 10, 50, 50]], [0.6], [0])})()]


def test_tiled_prediction_maps_tile_boxes_to_full_image():
    model = _FakeModel()
    img = np.zeros((720, 720, 3), np.uint8)
    b, s, c = predict_enhanced(model, img, EnhanceSettings(tiled=True), conf=0.1, iou=0.7, device="cpu")
    assert len(model.calls) == 1 + len(tile_grid(720, 720, 432, 0.25))
    # Every box must lie inside the image, and tile offsets must have been added.
    assert (b[:, 0] >= 0).all() and (b[:, 2] <= 720).all()
    assert b[:, 0].max() > 10
    plain_b, _, _ = predict_enhanced(_FakeModel(), img, EnhanceSettings(), conf=0.1, iou=0.7, device="cpu")
    assert plain_b.tolist() == [[10, 10, 50, 50]]
