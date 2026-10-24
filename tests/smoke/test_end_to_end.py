"""Real model + real image → detection → saved inspection → report. Run with: pytest -m smoke

Uses any available trained weights (a trial run is enough to test the mechanics,
not the accuracy) and a real RDD2022 image from the prepared dataset.
"""

from pathlib import Path

import pytest

from src.config import load_config
from src.database.repository import InspectionRepository
from src.detection.inference import YoloDetector
from src.inspection.service import analyse, save_inspection
from src.reports.report import html_report

pytestmark = pytest.mark.smoke

cfg = load_config()
RUNS = cfg.path("models") / "detector" / "runs"
WEIGHTS = sorted(RUNS.glob("*/weights/best.pt")) if RUNS.is_dir() else []
IMAGES = sorted((cfg.path("data_processed") / "rdd_combined_v1" / "images" / "test").glob("*.jpg"))[:2]


@pytest.mark.skipif(not WEIGHTS or not IMAGES, reason="needs trained weights and the prepared dataset")
def test_real_model_end_to_end(tmp_path):
    names = {c.code: c.name for c in cfg.classes}
    det = YoloDetector(WEIGHTS[0], names, imgsz=512, device_preference="cpu")
    assert det.info.version.startswith("best-") and det.info.device == "cpu"
    assert det.warmup() > 0
    repo = InspectionRepository(tmp_path / "db.sqlite")
    for img_path in IMAGES:
        data = Path(img_path).read_bytes()
        image, result, annotated = analyse(data, det, conf=0.001, iou=0.45, max_bytes=20_000_000, max_side_px=8000)
        assert result.inference_ms > 0 and result.image_size == (image.shape[1], image.shape[0])
        assert all(d.class_code in names for d in result.detections)
        iid = save_inspection(repo, tmp_path / "store", data, image, annotated, result,
                              original_filename=img_path.name)
        page = html_report(repo.get(iid), list(names), names)
        assert det.info.version in page
    assert repo.count() == len(IMAGES)
