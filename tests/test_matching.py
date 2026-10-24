import pytest

from src.evaluation.matching import Box, MatchSummary, iou, match_image, yolo_to_boxes

NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def test_iou_basic_cases():
    a = Box(0, 0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, Box(0, 20, 20, 30, 30)) == 0.0
    assert iou(a, Box(0, 5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(Box(0, 0, 0, 0, 0), Box(0, 0, 0, 0, 0)) == 0.0


def test_yolo_to_boxes():
    boxes = yolo_to_boxes("3 0.5 0.5 0.2 0.4\n\n0 0.1 0.1 0.2 0.2\n", 100, 50)
    assert boxes[0] == Box(3, 40, 15, 60, 35)
    assert len(boxes) == 2 and yolo_to_boxes("", 10, 10) == []


def test_perfect_match():
    gt = [Box(0, 0, 0, 10, 10), Box(3, 50, 50, 60, 60)]
    m = match_image([Box(0, 0, 0, 10, 10, .9), Box(3, 51, 51, 60, 60, .8)], gt)
    assert len(m.tp) == 2 and not m.fp and not m.fn


def test_false_positive_and_miss():
    m = match_image([Box(1, 100, 100, 120, 120, .7)], [Box(0, 0, 0, 10, 10)])
    assert len(m.fp) == 1 and len(m.fn) == 1 and not m.confusions


def test_wrong_class_is_a_confusion():
    m = match_image([Box(2, 0, 0, 10, 10, .9)], [Box(0, 0, 0, 10, 10)])
    assert not m.tp and len(m.fp) == 1 and len(m.fn) == 1
    assert [(g.cls, p.cls) for p, g in m.confusions] == [(0, 2)]


def test_duplicate_prediction_counts_once():
    gt = [Box(0, 0, 0, 10, 10)]
    m = match_image([Box(0, 0, 0, 10, 10, .9), Box(0, 1, 1, 10, 10, .6)], gt)
    assert len(m.tp) == 1 and len(m.fp) == 1
    assert m.tp[0][0].conf == .9   # the higher-confidence box wins


def test_low_iou_does_not_match():
    m = match_image([Box(0, 8, 8, 18, 18, .9)], [Box(0, 0, 0, 10, 10)], iou_thr=0.5)
    assert len(m.fp) == 1 and len(m.fn) == 1


def test_empty_image():
    m = match_image([], [])
    assert not (m.tp or m.fp or m.fn)


def test_summary_metrics():
    s = MatchSummary()
    s.add(match_image([Box(0, 0, 0, 10, 10, .9)], [Box(0, 0, 0, 10, 10), Box(0, 50, 50, 60, 60)]))
    s.add(match_image([Box(3, 0, 0, 5, 5, .5)], []))
    pc = s.per_class(NAMES)
    assert pc["D00"] == {"tp": 1, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.5, "f1": pytest.approx(0.6667, abs=1e-4)}
    assert pc["D40"]["precision"] == 0.0 and pc["D40"]["recall"] is None
    assert pc["D10"]["precision"] is None and pc["D10"]["f1"] is None   # class never seen
