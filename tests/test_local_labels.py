from pathlib import Path

import pytest

from src.data.local_labels import box_to_yolo_line, load_labels, save_labels
from src.evaluation.matching import Box


def test_round_trip_keeps_boxes(tmp_path):
    boxes = [Box(2, 100, 200, 900, 1400), Box(3, 50.5, 60, 120, 100)]
    p = tmp_path / "labels" / "a.txt"
    assert save_labels(p, boxes, 3072, 4080) == 2
    back = load_labels(p, 3072, 4080)
    for a, b in zip(boxes, back):
        assert b.cls == a.cls and (b.x1, b.y1, b.x2, b.y2) == pytest.approx((a.x1, a.y1, a.x2, a.y2), abs=0.01)


def test_empty_file_means_reviewed_with_no_damage(tmp_path):
    p = tmp_path / "b.txt"
    assert save_labels(p, [], 100, 100) == 0
    assert p.is_file() and load_labels(p, 100, 100) == []
    assert load_labels(tmp_path / "missing.txt", 100, 100) is None   # not reviewed yet


def test_boxes_are_clipped_and_tiny_ones_dropped():
    assert box_to_yolo_line(Box(0, -50, -50, 50, 50), 100, 100) == "0 0.250000 0.250000 0.500000 0.500000"
    assert box_to_yolo_line(Box(0, 10, 10, 15, 60), 100, 100) is None          # 5 px wide
    assert box_to_yolo_line(Box(1, 90, 90, 40, 40), 100, 100).startswith("1 0.650000")   # reversed corners


def test_labelling_tool_draws_and_saves_with_real_events(tmp_path):
    tk = pytest.importorskip("tkinter")
    from PIL import Image
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    import scripts.label_photos as lp
    photo = tmp_path / "cracked" / "p1.jpg"
    photo.parent.mkdir()
    Image.new("RGB", (300, 400), "gray").save(photo)
    app = lp.Labeller(root, [photo], tmp_path / "labels", ["D00", "D10", "D20", "D40"], max_h=200)
    root.update()
    app.set_class(3)
    app.canvas.event_generate("<ButtonPress-1>", x=10, y=20)
    app.canvas.event_generate("<B1-Motion>", x=60, y=80)
    app.canvas.event_generate("<ButtonRelease-1>", x=60, y=80)
    root.update()
    assert len(app.boxes) == 1 and app.boxes[0].cls == 3
    assert (app.boxes[0].x1, app.boxes[0].y2) == pytest.approx((20, 160))   # display is half size
    app.quit()
    saved = load_labels(tmp_path / "labels" / "p1.txt", 300, 400)
    assert len(saved) == 1 and saved[0].cls == 3
