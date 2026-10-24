"""Inspection service and report generation, using a fake detector (no real model needed)."""

import csv
import io
from datetime import datetime

import cv2
import numpy as np
import pytest

from src.database.repository import InspectionRepository
from src.detection.inference import Detection, InferenceResult, ModelInfo
from src.inspection.limitations import DISCLAIMER, LIMITATIONS, limitations_markdown
from src.inspection.service import analyse, delete_inspection, save_inspection
from src.processing.image_io import ImageValidationError
from src.reports.report import detections_csv, html_report

CODES = ["D00", "D10", "D20", "D40"]
NAMES = {"D00": "Longitudinal crack", "D10": "Transverse crack", "D20": "Alligator crack", "D40": "Pothole"}
INFO = ModelInfo("models/detector/best.pt", "best-0123456789ab", "0" * 64, "2026-10-25T00:00:00", "cpu", "test")


class FakeDetector:
    info = INFO

    def __init__(self, dets):
        self.dets, self.calls = dets, 0

    def predict(self, image_bgr, conf, iou):
        self.calls += 1
        kept = [d for d in self.dets if d.confidence >= conf]
        h, w = image_bgr.shape[:2]
        return InferenceResult(kept, INFO, conf, iou, 12.3, (w, h))


def _jpeg(w=120, h=80):
    img = np.full((h, w, 3), 128, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


TWO = [Detection("D40", "Pothole", 0.9, 10, 10, 40, 40), Detection("D00", "Longitudinal crack", 0.3, 50, 5, 60, 70)]


@pytest.fixture
def repo(tmp_path):
    return InspectionRepository(tmp_path / "inspections.db")


def test_analyse_applies_threshold_and_draws(tmp_path):
    image, result, annotated = analyse(_jpeg(), FakeDetector(TWO), conf=0.5, iou=0.45,
                                       max_bytes=10_000_000, max_side_px=8000)
    assert [d.class_code for d in result.detections] == ["D40"]
    assert annotated.shape == image.shape and not np.array_equal(annotated, image)


def test_analyse_rejects_invalid_upload_before_model_runs():
    det = FakeDetector(TWO)
    with pytest.raises(ImageValidationError):
        analyse(b"not an image", det, 0.25, 0.45, 10_000_000, 8000)
    assert det.calls == 0


def test_save_and_delete_inspection(tmp_path, repo):
    data = _jpeg()
    image, result, annotated = analyse(data, FakeDetector(TWO), 0.25, 0.45, 10_000_000, 8000)
    storage = tmp_path / "store"
    iid = save_inspection(repo, storage, data, image, annotated, result,
                          original_filename="..\\..\\evil name.JPG", location="  Bahawalpur  ", notes="",
                          now=datetime(2026, 10, 25, 9, 30))
    rec = repo.get(iid)
    assert rec.location == "Bahawalpur" and rec.notes is None
    assert rec.original_filename == "evil name.JPG"           # recorded, never used as a path
    assert rec.model_version == "best-0123456789ab" and rec.detection_count == 2
    saved = list(storage.iterdir())
    assert len(saved) == 1 and saved[0].name.startswith("20261025_093000_")
    assert (saved[0] / "original.jpg").read_bytes() == data   # original preserved byte-for-byte
    assert (saved[0] / "annotated.jpg").is_file()
    assert delete_inspection(repo, iid, storage) and repo.get(iid) is None and not saved[0].exists()
    assert delete_inspection(repo, iid, storage) is False
    assert storage.exists()   # only the inspection's own folder is removed, never the storage root


def test_save_zero_detections(tmp_path, repo):
    data = _jpeg()
    image, result, annotated = analyse(data, FakeDetector([]), 0.25, 0.45, 10_000_000, 8000)
    iid = save_inspection(repo, tmp_path / "s", data, image, annotated, result)
    assert repo.get(iid).detection_count == 0


def test_html_report_contents(tmp_path, repo):
    data = _jpeg()
    image, result, annotated = analyse(data, FakeDetector(TWO), 0.25, 0.45, 10_000_000, 8000)
    iid = save_inspection(repo, tmp_path / "s", data, image, annotated, result,
                          location="<script>alert(1)</script>", notes="Check after rain")
    page = html_report(repo.get(iid), CODES, NAMES, generated=datetime(2026, 10, 25, 12, 0))
    assert page.startswith("<!doctype html>") and "data:image/jpeg;base64," in page
    assert DISCLAIMER in page and all(t in page for t, _ in LIMITATIONS)
    assert "best-0123456789ab" in page and "Road age" in page and "Unknown" in page
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page   # escaped
    assert "Check after rain" in page and "<td>D10</td><td>Transverse crack</td><td>0</td>" in page


def test_html_report_zero_detections_and_missing_images(tmp_path, repo):
    data = _jpeg()
    image, result, annotated = analyse(data, FakeDetector([]), 0.25, 0.45, 10_000_000, 8000)
    iid = save_inspection(repo, tmp_path / "s", data, image, annotated, result)
    rec = repo.get(iid)
    rec.image_path = str(tmp_path / "gone.jpg")
    page = html_report(rec, CODES, NAMES)
    assert "No damage was detected" in page and "does not prove" in page
    assert "image file not available" in page


def test_detections_csv(tmp_path, repo):
    data = _jpeg()
    for dets in (TWO, []):
        image, result, annotated = analyse(data, FakeDetector(dets), 0.25, 0.45, 10_000_000, 8000)
        save_inspection(repo, tmp_path / "s", data, image, annotated, result)
    rows = list(csv.DictReader(io.StringIO(detections_csv(repo.list()))))
    assert len(rows) == 3
    assert sum(1 for r in rows if r["class_code"] == "") == 1


def test_limitations_markdown_contains_every_item():
    md = limitations_markdown()
    assert DISCLAIMER in md and all(t in md for t, _ in LIMITATIONS)
