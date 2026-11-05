"""D-014 adoption check: fine-tuned model at 640 px vs the deployed model at 512 px.

Usage:
    .venv\\Scripts\\python.exe scripts\\compare_models.py --candidate models\\detector\\runs\\finetune_640_e10\\weights\\best.pt

Pre-registered decision rule (DECISIONS.md D-014, written before training finished):
  * Both models are compared on the VALIDATION split only, with src/evaluation/map_eval.py.
  * The candidate is adopted only if its validation mAP@50-95 is at least 0.005 higher.
This script never reads the test split.

With --out, it only saves the measurements under that name and applies no rule, e.g. the deployed model at
two input sizes (D-015):
    ... --candidate models\\detector\\best.pt --candidate-imgsz 1280 --current-imgsz 640 --out high_detail_val.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

MIN_GAIN = 0.005
APP_CONF = 0.25
SPLIT = "val"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--candidate-imgsz", type=int, default=640)
    ap.add_argument("--current-imgsz", type=int, default=512)
    ap.add_argument("--dataset", default="rdd_combined_v1")
    ap.add_argument("--out", help="file name in docs/report/data; measurements only, no adoption rule")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = load_config()
    names = {i: c.code for i, c in enumerate(cfg.classes)}
    ds = cfg.path("data_processed") / args.dataset
    dev = select_device(cfg.section("device")["preference"])
    device = "cpu" if dev.device == "cpu" else dev.device.split(":")[1]

    rows = [r for r in csv.DictReader(open(ds / "manifest.csv", encoding="utf-8")) if r["split"] == SPLIT]
    images = []
    for r in rows:
        p = next((ds / "images" / SPLIT).glob(r["key"] + ".*"))
        images.append((r["key"], r["country"], p, ds / "labels" / SPLIT / f"{r['key']}.txt"))

    models = {"current": (cfg.root / cfg.section("detection")["weights"], args.current_imgsz),
              "candidate": (args.candidate.resolve(), args.candidate_imgsz)}
    results = {"split": SPLIT, "images": len(images), "device": dev.device,
               "started": datetime.now().isoformat(timespec="seconds"), "models": {}}
    if not args.out:
        results["rule"] = f"adopt only if val mAP50-95 gain >= {MIN_GAIN} over the current model"
    for name, (weights, imgsz) in models.items():
        model = YOLO(str(weights))
        s = EnhanceSettings(imgsz=imgsz)
        acc, per_country = MapAccumulator(), {}
        empty_images = empty_with_box = 0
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
            if not gts:
                empty_images += 1
                empty_with_box += bool((np.asarray(sc) >= APP_CONF).any())
        secs = time.time() - t0
        m = acc.compute(names)
        m["per_country"] = {k: {kk: v.compute(names)[kk] for kk in ("mAP50", "mAP50_95", "precision", "recall")}
                            for k, v in sorted(per_country.items())}
        m["seconds"], m["ms_per_image"] = round(secs), round(secs / len(images) * 1000, 1)
        m["weights"] = str(weights.relative_to(cfg.root))
        m["sha256_12"] = hashlib.sha256(weights.read_bytes()).hexdigest()[:12]
        m["imgsz"] = imgsz
        m["images_without_damage"] = empty_images
        m["share_of_those_with_box_at_app_conf"] = round(empty_with_box / empty_images, 4)
        results["models"][name] = m
        print(f"{SPLIT} {name:10s} {imgsz} px  mAP50 {m['mAP50']:.4f}  mAP50-95 {m['mAP50_95']:.4f}  "
              f"P {m['precision']:.3f} R {m['recall']:.3f}  "
              f"empty images with a box {m['share_of_those_with_box_at_app_conf']:.1%}  "
              + "  ".join(f"{k[:5]} {v['mAP50']:.3f}" for k, v in m["per_country"].items())
              + f"  ({m['ms_per_image']} ms/img)", flush=True)

    if not args.out:
        gain = results["models"]["candidate"]["mAP50_95"] - results["models"]["current"]["mAP50_95"]
        results["decision"] = {"gain_mAP50_95": round(gain, 4), "adopted": "candidate" if gain >= MIN_GAIN else "current"}
        print("DECISION:", results["decision"])

    out = cfg.root / "docs" / "report" / "data" / (args.out or "finetune_val.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
