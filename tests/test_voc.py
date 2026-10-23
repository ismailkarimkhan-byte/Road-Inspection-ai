import pytest

from src.data.voc import VocParseError, parse_voc, to_yolo_lines

CLASSES = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}


def _xml(tmp_path, objects: str, size: str = "<width>200</width><height>100</height>", name="a.xml"):
    p = tmp_path / name
    p.write_text(
        f"<annotation><filename>a.jpg</filename><size>{size}<depth>3</depth></size>{objects}</annotation>",
        encoding="utf-8",
    )
    return p


def _obj(label, x1, y1, x2, y2):
    return (f"<object><name>{label}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
            f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>")


def test_parse_basic(tmp_path):
    ann = parse_voc(_xml(tmp_path, _obj("D00", 10, 20, 50, 60) + _obj("D40", 0, 0, 200, 100)))
    assert (ann.filename, ann.width, ann.height) == ("a.jpg", 200, 100)
    assert [b.label for b in ann.boxes] == ["D00", "D40"]
    assert ann.boxes[0].width == 40


def test_float_coordinates(tmp_path):
    ann = parse_voc(_xml(tmp_path, _obj("D10", "10.5", "20.0", "30.25", "40")))
    assert ann.boxes[0].xmin == 10.5


def test_yolo_conversion_values(tmp_path):
    ann = parse_voc(_xml(tmp_path, _obj("D20", 50, 25, 150, 75)))
    lines, stats = to_yolo_lines(ann, CLASSES)
    assert lines == ["2 0.500000 0.500000 0.500000 0.500000"]
    assert stats.kept["D20"] == 1


def test_unknown_class_excluded_and_counted(tmp_path):
    ann = parse_voc(_xml(tmp_path, _obj("Repair", 1, 1, 50, 50) + _obj("D00", 1, 1, 50, 50)))
    lines, stats = to_yolo_lines(ann, CLASSES)
    assert len(lines) == 1
    assert stats.excluded_class["Repair"] == 1


def test_box_outside_image_is_clipped(tmp_path):
    ann = parse_voc(_xml(tmp_path, _obj("D00", -10, 0, 250, 100)))
    lines, stats = to_yolo_lines(ann, CLASSES)
    assert stats.clipped == 1
    cls, cx, cy, w, h = lines[0].split()
    assert float(w) == pytest.approx(1.0) and float(cx) == pytest.approx(0.5)


def test_degenerate_box_dropped(tmp_path):
    ann = parse_voc(_xml(tmp_path, _obj("D00", 10, 10, 10, 50)))
    lines, stats = to_yolo_lines(ann, CLASSES)
    assert lines == [] and stats.degenerate == 1 and stats.images_without_boxes == 1


def test_image_with_no_objects(tmp_path):
    lines, stats = to_yolo_lines(parse_voc(_xml(tmp_path, "")), CLASSES)
    assert lines == [] and stats.images_without_boxes == 1


def test_real_image_size_overrides_xml(tmp_path):
    ann = parse_voc(_xml(tmp_path, _obj("D00", 0, 0, 100, 100), size="<width>0</width><height>0</height>"))
    assert ann.width is None
    with pytest.raises(VocParseError):
        to_yolo_lines(ann, CLASSES)
    lines, _ = to_yolo_lines(ann, CLASSES, image_size=(200, 200))
    assert lines == ["0 0.250000 0.250000 0.500000 0.500000"]


def test_malformed_xml(tmp_path):
    p = tmp_path / "bad.xml"
    p.write_text("<annotation><object>", encoding="utf-8")
    with pytest.raises(VocParseError, match="Malformed"):
        parse_voc(p)


def test_incomplete_bndbox(tmp_path):
    p = _xml(tmp_path, "<object><name>D00</name><bndbox><xmin>1</xmin></bndbox></object>")
    with pytest.raises(VocParseError):
        parse_voc(p)
