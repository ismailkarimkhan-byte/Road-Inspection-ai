"""Controlled experiment: do DIP preprocessing or tiled inference improve the detector?

Usage:
    .venv\\Scripts\\python.exe scripts\\enhancement_experiment.py --split val            # selection
    .venv\\Scripts\\python.exe scripts\\enhancement_experiment.py --split test --variants baseline <winner>

Pre-registered decision rule (written before any results were seen):
  * Variants are compared on the VALIDATION split only.
  * A variant replaces the baseline only if its validation mAP@50-95 is at least
    0.005 higher than the baseline's. Otherwise the baseline is kept.
  * The chosen variant (and the baseline, for reference) is then evaluated ONCE on the test split.
The model weights are never changed; only how images are prepared and inferred.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.detection.device import select_device  # noqa: E402
from src.detection.enhance import EnhanceSettings, predict_enhanced  # noqa: E402
from src.evaluation.map_eval import MapAccumulator  # noqa: E402
from src.evaluation.matching import yolo_to_boxes  # noqa: E402

VARIANTS = {
    "baseline": EnhanceSettings(),
    "clahe": EnhanceSettings(preprocess="clahe"),
    "imgsz640": EnhanceSettings(imgsz=640),
    "tiled": EnhanceSettings(tiled=True),
    "clahe_tiled": EnhanceSettings(preprocess="clahe", tiled=True),
}
MIN_GAIN = 0.005


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--dataset", default="rdd_combined_v1")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = load_config()
    names = {i: c.code for i, c in enumerate(cfg.classes)}
    ds = cfg.path("data_processed") / args.dataset
    dev = select_device(cfg.section("device")["preference"])
    device = "cpu" if dev.device == "cpu" else dev.device.split(":")[1]
    weights = cfg.root / cfg.section("detection")["weights"]
    model = YOLO(str(weights))

    rows = [r for r in csv.DictReader(open(ds / "manifest.csv", encoding="utf-8")) if r["split"] == args.split]
    images = []
    for r in rows:
        p = next((ds / "images" / args.split).glob(r["key"] + ".*"))
        images.append((r["key"], r["country"], p, ds / "labels" / args.split / f"{r['key']}.txt"))

    results = {"split": args.split, "images": len(images), "weights": str(weights), "device": dev.device,
               "started": datetime.now().isoformat(timespec="seconds"), "rule": f"adopt only if val mAP50-95 "
               f"gain >= {MIN_GAIN} over baseline", "variants": {}}
    for name in args.variants:
        s = VARIANTS[name]
        acc, per_country = MapAccumulator(), {}
        t0 = time.time()
        for key, country, img_path, lbl_path in images:
            image = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            gts = yolo_to_boxes(lbl_path.read_text(encoding="utf-8"), w, h)
            gb = np.array([[g.x1, g.y1, g.x2, g.y2] for g in gts]).reshape(-1, 4)
            gc = np.array([g.cls for g in gts], int)
            b, sc, c = predict_enhanced(model, image, s, conf=0.001, iou=0.7, device=device)
            acc.add(b, sc, c, gb, gc)
            per_country.setdefault(country, MapAccumulator()).add(b, sc, c, gb, gc)
        secs = time.time() - t0
        m = acc.compute(names)
        m["per_country"] = {k: {kk: v.compute(names)[kk] for kk in ("mAP50", "mAP50_95", "precision", "recall")}
                            for k, v in sorted(per_country.items())}
        m["seconds"], m["ms_per_image"] = round(secs), round(secs / len(images) * 1000, 1)
        m["settings"] = s.__dict__
        results["variants"][name] = m
        print(f"{args.split:4s} {name:12s} mAP50 {m['mAP50']:.4f}  mAP50-95 {m['mAP50_95']:.4f}  "
              f"P {m['precision']:.3f} R {m['recall']:.3f}  "
              + "  ".join(f"{k[:5]} {v['mAP50']:.3f}" for k, v in m["per_country"].items())
              + f"  ({m['ms_per_image']} ms/img)", flush=True)

    if args.split == "val" and "baseline" in results["variants"]:
        base = results["variants"]["baseline"]["mAP50_95"]
        best = max(results["variants"], key=lambda k: results["variants"][k]["mAP50_95"])
        gain = results["variants"][best]["mAP50_95"] - base
        results["decision"] = {"best_on_val": best, "gain_mAP50_95": round(gain, 4),
                               "adopted": best if best != "baseline" and gain >= MIN_GAIN else "baseline"}
        print("DECISION:", results["decision"])

    out = cfg.root / "docs" / "report" / "data" / f"enhancement_{args.split}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
