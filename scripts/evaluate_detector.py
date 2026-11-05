"""Evaluate a trained detector on the held-out TEST split (run once, after training).

Usage:
    .venv\\Scripts\\python.exe scripts\\evaluate_detector.py --run models\\detector\\runs\\<run> --dataset rdd_combined_v1
    # quick pipeline check on a few images (results NOT reportable):
    ... --max-images 40

Produces in <run>/test_eval/:
  * Ultralytics metrics, plots and confusion matrix for the whole test set and for each country
  * error analysis at the app's confidence threshold (TP/FP/FN per class, class confusions)
  * galleries of the most confident false alarms and of missed damage
and writes <run>/test_evaluation.json (read by the app's Model evaluation page).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.detection.device import select_device  # noqa: E402
from src.detection.inference import file_sha256  # noqa: E402
from src.evaluation.matching import Box, MatchSummary, match_image, yolo_to_boxes  # noqa: E402


def write_split_yaml(out: Path, name: str, images: list[Path], names: dict[int, str]) -> Path:
    lst = out / "lists" / f"{name}.txt"
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text("\n".join(str(p) for p in images) + "\n", encoding="utf-8")
    y = out / "lists" / f"{name}.yaml"
    y.write_text(yaml.safe_dump({"path": str(out), "train": str(lst), "val": str(lst), "test": str(lst),
                                 "names": names}, sort_keys=False), encoding="utf-8")
    return y


def val_metrics(model, data_yaml: Path, out: Path, name: str, imgsz: int, device: str, names: dict[int, str]) -> dict:
    m = model.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=8, device=device, conf=0.001,
                  iou=0.7, plots=True, project=str(out), name=name, exist_ok=True, verbose=False, workers=2)
    b = m.box
    per_class = {}
    for i, c in enumerate(b.ap_class_index):
        per_class[names[int(c)]] = {"precision": round(float(b.p[i]), 4), "recall": round(float(b.r[i]), 4),
                                    "mAP50": round(float(b.ap50[i]), 4), "mAP50_95": round(float(b.ap[i]), 4)}
    return {
        "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
        "mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4),
        "per_class": per_class,
        "speed_ms_per_image": {k: round(float(v), 2) for k, v in m.speed.items()},
        "plots_dir": str(m.save_dir),
    }


def draw(image: np.ndarray, gts: list[Box], preds: list[Box], names: dict[int, str]) -> np.ndarray:
    out = image.copy()
    for g in gts:
        cv2.rectangle(out, (int(g.x1), int(g.y1)), (int(g.x2), int(g.y2)), (0, 200, 0), 2)
        cv2.putText(out, f"GT {names[g.cls]}", (int(g.x1), max(14, int(g.y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 200, 0), 1)
    for p in preds:
        cv2.rectangle(out, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), (0, 0, 255), 2)
        cv2.putText(out, f"{names[p.cls]} {p.conf:.2f}", (int(p.x1), min(out.shape[0] - 4, int(p.y2) + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
    return out


def gallery(items: list[tuple[str, np.ndarray]], path: Path, cols: int = 4, size: int = 320) -> None:
    if not items:
        return
    tiles = []
    for title, img in items:
        t = cv2.resize(img, (size, size))
        cv2.rectangle(t, (0, 0), (size, 20), (255, 255, 255), -1)
        cv2.putText(t, title[:44], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imencode(".jpg", np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))[1].tofile(str(path))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run folder (uses weights/best.pt)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--device", default=None, help="cpu / cuda / auto (default from config)")
    ap.add_argument("--max-images", type=int, default=None, help="pipeline check only; results not reportable")
    ap.add_argument("--conf", type=float, default=None, help="operating threshold for error analysis")
    ap.add_argument("--imgsz", type=int, default=None, help="input size (default from config); use the run's size")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = load_config()
    run = Path(args.run).resolve()  # Ultralytics resolves YAML paths relative to the YAML, so use absolute paths
    weights = run / "weights" / "best.pt"
    if not weights.is_file():
        raise SystemExit(f"No weights at {weights}")
    ds = cfg.path("data_processed") / args.dataset
    names = {i: c.code for i, c in enumerate(cfg.classes)}
    imgsz = args.imgsz or cfg.section("detection")["imgsz"]
    op_conf = args.conf if args.conf is not None else cfg.section("detection")["confidence_threshold"]
    dev = select_device(args.device or cfg.section("device")["preference"])
    device = "cpu" if dev.device == "cpu" else dev.device.split(":")[1]
    partial = args.max_images is not None
    out = run / ("test_eval_partial" if partial else "test_eval")
    out.mkdir(parents=True, exist_ok=True)

    rows = [r for r in csv.DictReader(open(ds / "manifest.csv", encoding="utf-8")) if r["split"] == "test"]
    if partial:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), size=min(args.max_images, len(rows)), replace=False))]
    img_of = lambda r: next((ds / "images" / "test").glob(r["key"] + ".*"))  # noqa: E731
    by_country: dict[str, list[Path]] = {}
    for r in rows:
        by_country.setdefault(r["country"], []).append(img_of(r))

    model = YOLO(str(weights))
    result = {
        "reportable": not partial,
        "note": None if not partial else f"Pipeline check on {len(rows)} random test images; NOT a reportable result.",
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights), "weights_sha256": file_sha256(weights),
        "dataset": args.dataset, "split": "test", "images": len(rows), "imgsz": imgsz,
        "device": {"device": dev.device, "name": dev.name, "reason": dev.reason},
        "environment": {"python": platform.python_version(), "cpu": platform.processor()},
    }
    print(f"Evaluating {len(rows)} test images on {dev.device} ...", flush=True)
    all_images = [p for v in by_country.values() for p in v]
    result["overall"] = val_metrics(model, write_split_yaml(out, "all", all_images, names), out, "all",
                                    imgsz, device, names)
    result["per_country"] = {}
    for country, imgs in sorted(by_country.items()):
        print(f"  {country}: {len(imgs)} images", flush=True)
        result["per_country"][country] = {"images": len(imgs), **val_metrics(
            model, write_split_yaml(out, country, imgs, names), out, country, imgsz, device, names)}

    # Error analysis at the operating threshold.
    print(f"Error analysis at confidence >= {op_conf} ...", flush=True)
    summary, summary_country = MatchSummary(), {c: MatchSummary() for c in by_country}
    fps, fns = [], []
    for r in rows:
        p = img_of(r)
        image = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        gts = yolo_to_boxes((ds / "labels" / "test" / f"{r['key']}.txt").read_text(encoding="utf-8"), w, h)
        res = model.predict(image, conf=op_conf, iou=cfg.section("detection")["iou_threshold"], imgsz=imgsz,
                            device=device, verbose=False)[0]
        preds = [Box(int(c), *map(float, xy), conf=float(s)) for xy, s, c in
                 zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy())]
        m = match_image(preds, gts)
        summary.add(m)
        summary_country[r["country"]].add(m)
        for fp in m.fp:
            fps.append((fp.conf, r["key"], image, gts, preds))
        if m.fn:
            fns.append((len(m.fn), r["key"], image, gts, preds))

    err_dir = out / "errors"
    err_dir.mkdir(exist_ok=True)
    seen, top_fp = set(), []
    for conf, key, image, gts, preds in sorted(fps, key=lambda t: -t[0]):
        if key not in seen:
            seen.add(key)
            top_fp.append((f"{key}  top FP {conf:.2f}", draw(image, gts, preds, names)))
        if len(top_fp) == 12:
            break
    gallery(top_fp, err_dir / "most_confident_false_alarms.jpg")
    gallery([(f"{k}  missed {n}", draw(im, g, pr, names)) for n, k, im, g, pr in sorted(fns, key=lambda t: -t[0])[:12]],
            err_dir / "most_missed_damage.jpg")

    result["error_analysis"] = {
        "confidence_threshold": op_conf, "iou_match_threshold": 0.5,
        "per_class": summary.per_class(names),
        "class_confusions_gt_to_pred": {f"{names[g]}->{names[p]}": n for (g, p), n in summary.confusions.most_common()},
        "per_country": {c: s.per_class(names) for c, s in summary_country.items()},
        "galleries": [str(err_dir / "most_confident_false_alarms.jpg"), str(err_dir / "most_missed_damage.jpg")],
    }
    target = run / ("test_evaluation_partial.json" if partial else "test_evaluation.json")
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    o = result["overall"]
    print(f"\nTEST overall: P {o['precision']:.3f}  R {o['recall']:.3f}  mAP50 {o['mAP50']:.3f}  "
          f"mAP50-95 {o['mAP50_95']:.3f}  ({len(rows)} images)")
    for c, v in result["per_country"].items():
        print(f"  {c:16s} mAP50 {v['mAP50']:.3f}  mAP50-95 {v['mAP50_95']:.3f}  ({v['images']} images)")
    print(f"Saved {target}")
    if partial:
        print("NOTE: partial pipeline check; do not report these numbers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
