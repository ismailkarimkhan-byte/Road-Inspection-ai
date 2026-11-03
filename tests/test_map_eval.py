import numpy as np
import pytest

from src.evaluation.map_eval import MapAccumulator, box_iou, match_predictions

NAMES = {0: "D00", 1: "D10"}


def test_box_iou():
    a = np.array([[0, 0, 10, 10]])
    assert box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou(a, np.array([[5, 0, 15, 10]]))[0, 0] == pytest.approx(50 / 150, abs=1e-6)
    assert box_iou(a, np.zeros((0, 4))).shape == (1, 0)


def test_match_thresholds_and_class():
    gt = [[0, 0, 10, 10]]
    # IoU 0.88 (88/100) -> correct at thresholds 0.50..0.85, wrong at 0.90 and 0.95
    c = match_predictions([[0, 0, 10, 8.8]], [0], gt, [0])
    assert c[0, :8].all() and not c[0, 8:].any()
    assert not match_predictions([[0, 0, 10, 10]], [1], gt, [0]).any()  # wrong class


def test_one_prediction_per_target():
    c = match_predictions([[0, 0, 10, 10], [0, 0, 10, 10]], [0, 0], [[0, 0, 10, 10]], [0])
    assert c[:, 0].sum() == 1


def test_perfect_predictions_give_map_one():
    acc = MapAccumulator()
    for _ in range(3):
        acc.add([[0, 0, 10, 10], [20, 20, 40, 40]], [0.9, 0.8], [0, 1], [[0, 0, 10, 10], [20, 20, 40, 40]], [0, 1])
    m = acc.compute(NAMES)
    assert m["mAP50"] == pytest.approx(1.0, abs=0.01) and m["mAP50_95"] == pytest.approx(1.0, abs=0.01)


def test_missed_targets_lower_recall():
    acc = MapAccumulator()
    acc.add([[0, 0, 10, 10]], [0.9], [0], [[0, 0, 10, 10], [50, 50, 60, 60]], [0, 0])
    m = acc.compute(NAMES)
    assert m["per_class"]["D00"]["recall"] == pytest.approx(0.5, abs=0.01)


def test_no_targets_raises():
    acc = MapAccumulator()
    acc.add([[0, 0, 1, 1]], [0.5], [0], np.zeros((0, 4)), [])
    with pytest.raises(ValueError):
        acc.compute(NAMES)
