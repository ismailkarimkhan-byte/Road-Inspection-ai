"""Exploratory: does input resolution explain the missed cracks on the local photos?

Runs the SAME deployed model (trained at 640 px) at larger inference sizes and on the
lower (road-surface) half of each photo. Exploratory only: the model was not trained at
these sizes and the photos have no ground-truth boxes, so no accuracy is claimed.

Usage:  .venv\\Scripts\\python.exe scripts\\local_resolution_check.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.analyse_local_photos import load_upright_bgr  # noqa: E402
from src.config import load_config  # noqa: E402
from src.detection.inference import YoloDetector, draw_detections  # noqa: E402

CONF = 0.25  # the app's default threshold


def main() -> int:
    cfg = load_config()
    det_cfg = cfg.section("detection")
    names = {c.code: c.name for c in cfg.classes}
    rec = cfg.root / "data" / "local_pakistan" / "photo_records_filled.csv"
    photos = rec.parent / "photos"
    out = cfg.path("outputs") / "local_check"
    rows = list(csv.DictReader(open(rec, encoding="utf-8")))
    summary = {"conf": CONF, "runs": []}

    for imgsz in (det_cfg["imgsz"], 1024, 1280):
        det = YoloDetector(cfg.root / det_cfg["weights"], names, imgsz=imgsz, device_preference="auto")
        for r in rows:
            full = load_upright_bgr(photos / r["file_name"])
            h = full.shape[0]
            for view, img in (("full photo", full), ("lower half (road surface)", full[h // 2:, :])):
                res = det.predict(img, conf=CONF, iou=det_cfg["iou_threshold"])
                dets = [f"{d.class_code} {d.confidence:.2f}" for d in res.detections]
                summary["runs"].append({"file": r["file_name"], "imgsz": imgsz, "view": view, "detections": dets})
                print(f"{r['file_name']}  imgsz {imgsz:4d}  {view:26s} -> {len(dets)}: {dets}")
                if r["file_name"].endswith("115014825.jpg") and view.startswith("lower") and imgsz in (det_cfg["imgsz"], 1280):
                    vis = draw_detections(img, res.detections)
                    s = 900 / max(vis.shape[:2])
                    vis = cv2.resize(vis, (round(vis.shape[1] * s), round(vis.shape[0] * s)))
                    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (255, 255, 255), -1)
                    cv2.putText(vis, f"lower half, imgsz {imgsz}, conf>={CONF}: {len(dets)} boxes", (8, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                    cv2.imencode(".jpg", vis)[1].tofile(str(out / f"resolution_check_imgsz{imgsz}.jpg"))
    (out / "resolution_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
