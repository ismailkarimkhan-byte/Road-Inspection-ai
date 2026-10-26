"""Pick demonstration images from the TEST split using the deployed model.

Usage:  .venv\\Scripts\\python.exe scripts\\select_demo_images.py
Picks, deterministically:
  (a) a clear success: >= 2 correct boxes, no false alarms, no misses (India preferred)
  (b) a typical mistake: a confident false alarm on an image with road markings (China/US)
  (c) a no-damage image: no annotations and no predictions at the app threshold (India)
Copies them to outputs/demo/ with annotated versions and writes outputs/demo/demo_images.json.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.detection.inference import YoloDetector, draw_detections  # noqa: E402
from src.evaluation.matching import Box, match_image, yolo_to_boxes  # noqa: E402


def main() -> int:
    cfg = load_config()
    names = {c.code: c.name for c in cfg.classes}
    idx = {c.code: i for i, c in enumerate(cfg.classes)}
    det_cfg = cfg.section("detection")
    conf, iou = det_cfg["confidence_threshold"], det_cfg["iou_threshold"]
    ds = cfg.path("data_processed") / "rdd_combined_v1"
    det = YoloDetector(cfg.root / det_cfg["weights"], names, imgsz=det_cfg["imgsz"], device_preference="auto")
    det.warmup()

    rows = [r for r in csv.DictReader(open(ds / "manifest.csv", encoding="utf-8")) if r["split"] == "test"]
    scored = []
    for r in rows:
        img_path = next((ds / "images" / "test").glob(r["key"] + ".*"))
        image = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        gts = yolo_to_boxes((ds / "labels" / "test" / f"{r['key']}.txt").read_text(encoding="utf-8"), w, h)
        res = det.predict(image, conf=conf, iou=iou)
        preds = [Box(idx[d.class_code], d.x1, d.y1, d.x2, d.y2, d.confidence) for d in res.detections]
        m = match_image(preds, gts)
        scored.append({"key": r["key"], "country": r["country"], "path": img_path, "n_gt": len(gts),
                       "tp": len(m.tp), "fp": len(m.fp), "fn": len(m.fn),
                       "min_tp_conf": min((p.conf for p, _ in m.tp), default=0.0),
                       "max_fp_conf": max((p.conf for p in m.fp), default=0.0),
                       "classes": sorted({names_k for names_k in (d.class_code for d in res.detections)}),
                       "detections": res.detections, "image": image})

    def pick(cands, key):
        return max(cands, key=key) if cands else None

    success = [s for s in scored if s["tp"] >= 2 and s["fp"] == 0 and s["fn"] == 0]
    a = pick([s for s in success if s["country"] == "India"] or success, lambda s: (s["tp"], s["min_tp_conf"]))
    b = pick([s for s in scored if s["country"] != "India" and s["fp"] >= 1 and s["tp"] >= 1],
             lambda s: s["max_fp_conf"])
    c = pick([s for s in scored if s["country"] == "India" and s["n_gt"] == 0 and not s["detections"]],
             lambda s: s["key"])  # deterministic: last key alphabetically

    out = cfg.path("outputs") / "demo"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"threshold": conf, "model": det.info.version, "images": {}}
    for label, s, why in (("a_clear_success", a, "clear detection"), ("b_typical_mistake", b, "typical mistake"),
                          ("c_no_damage", c, "no annotated damage, no detections")):
        if s is None:
            print(f"{label}: no candidate found")
            continue
        dst = out / f"{label}_{s['key']}{s['path'].suffix}"
        shutil.copy2(s["path"], dst)
        cv2.imencode(".jpg", draw_detections(s["image"], s["detections"]))[1].tofile(str(out / f"{label}_{s['key']}_annotated.jpg"))
        summary["images"][label] = {"key": s["key"], "country": s["country"], "file": dst.name, "purpose": why,
                                    "annotated_boxes": s["n_gt"], "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
                                    "detections": [f"{d.class_code} {d.confidence:.2f}" for d in s["detections"]]}
        print(f"{label}: {s['key']} ({s['country']}) GT {s['n_gt']} TP {s['tp']} FP {s['fp']} FN {s['fn']} "
              f"-> {summary['images'][label]['detections']}")
    print(f"candidates: success {len(success)}")
    (out / "demo_images.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
