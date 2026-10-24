import numpy as np
import pytest

from src.detection.inference import (
    Detection,
    ModelNotAvailableError,
    YoloDetector,
    count_by_class,
    draw_detections,
    file_sha256,
    filter_by_confidence,
    model_info,
    parse_boxes,
    validate_threshold,
)

NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
CLASS_NAMES = {"D00": "Longitudinal crack", "D10": "Transverse crack", "D20": "Alligator crack", "D40": "Pothole"}


def _dets():
    return parse_boxes(
        np.array([[10, 10, 50, 80], [100, 100, 150, 120], [5, 5, 20, 20]]),
        np.array([0.30, 0.91, 0.55]), np.array([0, 3, 0]), NAMES, CLASS_NAMES)


def test_parse_sorts_by_confidence_and_names():
    d = _dets()
    assert [x.confidence for x in d] == [0.91, 0.55, 0.30]
    assert d[0].class_code == "D40" and d[0].class_name == "Pothole"
    assert d[2].width == 40 and d[2].height == 70


def test_parse_empty():
    assert parse_boxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0), NAMES, CLASS_NAMES) == []


def test_parse_rejects_unknown_class_and_mismatch():
    with pytest.raises(ValueError, match="unknown class"):
        parse_boxes(np.array([[0, 0, 1, 1]]), np.array([0.5]), np.array([9]), NAMES, CLASS_NAMES)
    with pytest.raises(ValueError, match="Mismatched"):
        parse_boxes(np.array([[0, 0, 1, 1]]), np.array([0.5, 0.6]), np.array([0]), NAMES, CLASS_NAMES)


@pytest.mark.parametrize("thr,expected", [(0.0, 3), (0.5, 2), (0.55, 2), (0.9, 1), (0.95, 0), (1.0, 0)])
def test_confidence_threshold(thr, expected):
    assert len(filter_by_confidence(_dets(), thr)) == expected


@pytest.mark.parametrize("bad", [-0.1, 1.01])
def test_invalid_threshold(bad):
    with pytest.raises(ValueError):
        validate_threshold(bad)


def test_counts_include_zero_classes():
    assert count_by_class(_dets(), ["D00", "D10", "D20", "D40"]) == {"D00": 2, "D10": 0, "D20": 0, "D40": 1}
    assert count_by_class([], ["D00"]) == {"D00": 0}


def test_draw_does_not_modify_input_and_handles_edges():
    img = np.zeros((200, 200, 3), np.uint8)
    before = img.copy()
    dets = _dets() + [Detection("D10", "Transverse crack", 0.4, -5, -5, 300, 300)]  # outside image
    out = draw_detections(img, dets)
    assert np.array_equal(img, before)
    assert out.shape == img.shape and out.any()
    assert np.array_equal(draw_detections(img, []), img)  # zero detections → unchanged copy


def test_model_info_version_from_hash(tmp_path):
    p = tmp_path / "best.pt"
    p.write_bytes(b"weights-v1")
    info = model_info(p, "cpu", "test")
    assert info.version == f"best-{file_sha256(p)[:12]}"
    p.write_bytes(b"weights-v2")
    assert model_info(p, "cpu", "test").version != info.version


def test_missing_weights_raise_clear_error(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="not found"):
        YoloDetector(tmp_path / "missing.pt", CLASS_NAMES)


def test_corrupt_weights_raise_clear_error(tmp_path):
    p = tmp_path / "corrupt.pt"
    p.write_bytes(b"this is not a model")
    with pytest.raises(ModelNotAvailableError, match="Could not load"):
        YoloDetector(p, CLASS_NAMES, device_preference="cpu")
