"""Measure detector inference time per image on each available device.

Usage:
    .venv\\Scripts\\python.exe scripts\\benchmark_inference.py --weights <best.pt> --images <folder> --n 10
The first call on each device is reported separately (it includes one-off start-up cost).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.detection.inference import YoloDetector  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", help="write results as JSON to this path")
    args = ap.parse_args()

    cfg = load_config()
    names = {c.code: c.name for c in cfg.classes}
    paths = sorted(Path(args.images).glob("*.jpg"))[: args.n]
    images = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in paths]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    print(f"{len(images)} images, imgsz {args.imgsz}, torch threads {torch.get_num_threads()}")
    battery = psutil.sensors_battery()
    on_mains = battery is None or bool(battery.power_plugged)
    if not on_mains:
        print("WARNING: running on battery; timings will be much slower than on mains power")
    results = {"weights": args.weights, "images": len(images), "imgsz": args.imgsz, "on_mains": on_mains,
               "measured": time.strftime("%Y-%m-%dT%H:%M:%S"), "devices": {}}
    for dev in devices:
        det = YoloDetector(Path(args.weights), names, imgsz=args.imgsz, device_preference=dev)
        t0 = time.perf_counter()
        det.predict(images[0], conf=0.25, iou=0.45)
        first = (time.perf_counter() - t0) * 1000
        times = []
        for img in images:
            t0 = time.perf_counter()
            det.predict(img, conf=0.25, iou=0.45)
            times.append((time.perf_counter() - t0) * 1000)
        print(f"{det.info.device:7s} first call {first:8.0f} ms | warm median {statistics.median(times):6.0f} ms "
              f"(min {min(times):.0f}, max {max(times):.0f})")
        results["devices"][det.info.device] = {"name": det.info.device_reason, "first_call_ms": round(first),
                                               "warm_median_ms": round(statistics.median(times)),
                                               "min_ms": round(min(times)), "max_ms": round(max(times))}
    if args.out:
        import json
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("Saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
