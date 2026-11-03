"""Run the deployed detector on locally collected photos (qualitative check, not a test set).

Usage:
    .venv\\Scripts\\python.exe scripts\\analyse_local_photos.py [--records data\\local_pakistan\\photo_records_filled.csv]
Writes annotated images (without the original EXIF/GPS metadata) and results.json to outputs/local_check/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.detection.inference import YoloDetector, draw_detections  # noqa: E402


def load_upright_bgr(path: Path) -> np.ndarray:
    """Decode a phone photo, applying its EXIF orientation, as a BGR array (metadata is dropped)."""
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=r"data\local_pakistan\photo_records_filled.csv")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.10, 0.25, 0.50])
    args = ap.parse_args()

    cfg = load_config()
    det_cfg = cfg.section("detection")
    names = {c.code: c.name for c in cfg.classes}
    det = YoloDetector(cfg.root / det_cfg["weights"], names, imgsz=det_cfg["imgsz"], device_preference="auto")
    det.warmup()

    rec_path = cfg.root / args.records
    photos_dir = rec_path.parent / "photos"
    out = cfg.path("outputs") / "local_check"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(rec_path, encoding="utf-8")))
    results = {"model": det.info.version, "device": det.info.device, "note":
               "Qualitative check on student-collected photos; no ground-truth boxes, not a test set.", "photos": []}

    for r in rows:
        image = load_upright_bgr(photos_dir / r["file_name"])
        h, w = image.shape[:2]
        entry = {"file": r["file_name"], "size": [w, h], "observed": r["damage_you_can_see"], "by_threshold": {}}
        tiles = []
        for t in args.thresholds:
            res = det.predict(image, conf=t, iou=det_cfg["iou_threshold"])
            entry["by_threshold"][str(t)] = [
                {"class": d.class_code, "conf": round(d.confidence, 3),
                 "box": [round(d.x1), round(d.y1), round(d.x2), round(d.y2)]} for d in res.detections]
            tile = draw_detections(image, res.detections)
            scale = 900 / max(h, w)
            tile = cv2.resize(tile, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (tile.shape[1], 34), (255, 255, 255), -1)
            cv2.putText(tile, f"conf >= {t:.2f}: {len(res.detections)} boxes", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
            tiles.append(tile)
            print(f"{r['file_name']}  conf>={t:.2f}: {[f'{d.class_code} {d.confidence:.2f}' for d in res.detections]}")
        cv2.imencode(".jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
            str(out / f"{Path(r['file_name']).stem}_detections.jpg"))
        results["photos"].append(entry)

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
